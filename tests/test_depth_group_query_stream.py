"""Unit tests for the depth-group 3D query stream (T3 acceptance, v1.1 shapes).

T3 contract (R-Q1):
- 480 slots on a 24x20 canvas grid, single view
- output shape / device / dtype are correct
- parameter count is ~2 * 480 * 3072 (~2.95M)
- slot ``k`` is canvas cell ``(k // 20, k % 20)`` (row-major, NOT view-major)
- the stream is deterministic given a fixed generator
"""

from __future__ import annotations

import pytest
import torch

from openwam.model.architectures.dual_system.depth_group import (
    DEFAULT_NUM_QUERY_TOKENS,
    DEFAULT_QUERY_GRID_HW,
    DepthGroupQueryStream,
    canvas_slot_coords,
)

DIM = 3072
GRID_H, GRID_W = DEFAULT_QUERY_GRID_HW  # (24, 20)
NUM_TOKENS = DEFAULT_NUM_QUERY_TOKENS  # 480


def _stream(**kwargs) -> DepthGroupQueryStream:
    defaults = dict(
        num_query_tokens=NUM_TOKENS,
        dim=DIM,
        num_views=1,
        grid_h=GRID_H,
        grid_w=GRID_W,
    )
    defaults.update(kwargs)
    return DepthGroupQueryStream(**defaults)


def test_defaults_are_canvas_aligned() -> None:
    """480 slots == the 24x20 video latent grid, one view (R-Q1)."""
    assert DEFAULT_QUERY_GRID_HW == (24, 20)
    assert DEFAULT_NUM_QUERY_TOKENS == 480
    stream = DepthGroupQueryStream(dim=DIM)
    assert stream.num_query_tokens == 480
    assert (stream.grid_h, stream.grid_w) == (24, 20)
    assert stream.num_views == 1


def test_output_shape_device_dtype() -> None:
    stream = _stream()
    tokens = stream(2, torch.device("cpu"), torch.float32)
    assert tokens.shape == (2, NUM_TOKENS, DIM)
    assert tokens.device.type == "cpu"
    assert tokens.dtype == torch.float32


def test_parameter_count() -> None:
    stream = _stream()
    # query (480, 3072) + slot_pe (480, 3072) = 2.95M
    assert stream.num_parameters == 2 * NUM_TOKENS * DIM
    assert 2.9e6 < stream.num_parameters < 3.0e6
    assert stream.query.requires_grad
    assert stream.slot_pe.requires_grad


def test_fixed_slot_pe_is_buffer_not_parameter() -> None:
    stream = _stream(slot_pe=False)
    names = {name for name, _ in stream.named_parameters()}
    assert names == {"query"}
    assert "slot_pe" in dict(stream.named_buffers())
    assert stream.slot_pe.shape == (NUM_TOKENS, DIM)
    assert stream.slot_pe.requires_grad is False


def test_fixed_slot_pe_is_2d_canvas_encoding() -> None:
    """Rows and columns get separate sinusoidal bands; slot k == (k//20, k%20)."""
    stream = _stream(slot_pe=False)
    pe = stream.slot_pe
    coords = canvas_slot_coords(GRID_H, GRID_W)

    # Slot 0 and slot 20 are vertically adjacent: same column, row + 1.
    assert torch.equal(coords[0], torch.tensor([0, 0]))
    assert torch.equal(coords[20], torch.tensor([1, 0]))
    assert torch.equal(coords[479], torch.tensor([23, 19]))

    # The row band (first half) is identical for all slots in the same canvas row.
    row_band = pe[:, : DIM // 2]
    for row in range(GRID_H):
        rows_in_band = row_band[row * GRID_W : (row + 1) * GRID_W]
        assert torch.equal(rows_in_band[0], rows_in_band[-1])
    # Different rows -> different row band.
    assert not torch.allclose(row_band[0], row_band[GRID_W])

    # The column band (second half) repeats with period GRID_W across slots.
    col_band = pe[:, DIM // 2 :]
    for slot in range(0, NUM_TOKENS - GRID_W):
        assert torch.allclose(col_band[slot], col_band[slot + GRID_W])


def test_noise_changes_output_but_seed_makes_it_reproducible() -> None:
    stream = _stream()
    gen_a = torch.Generator().manual_seed(0)
    gen_b = torch.Generator().manual_seed(0)
    a = stream(2, torch.device("cpu"), torch.float32, generator=gen_a)
    b = stream(2, torch.device("cpu"), torch.float32, generator=gen_b)
    assert torch.equal(a, b)

    gen_c = torch.Generator().manual_seed(1)
    c = stream(2, torch.device("cpu"), torch.float32, generator=gen_c)
    assert not torch.equal(a, c)


def test_no_noise_mode_is_pure_embedding() -> None:
    stream = _stream()
    tokens = stream(3, torch.device("cpu"), torch.float32, add_noise=False)
    expected = (stream.query.unsqueeze(0) + stream.slot_pe.unsqueeze(0)).expand(3, -1, -1)
    torch.testing.assert_close(tokens, expected)


def test_zero_noise_std_disables_noise() -> None:
    stream = _stream(noise_std=0.0)
    a = stream(2, torch.device("cpu"), torch.float32)
    b = stream(2, torch.device("cpu"), torch.float32)
    assert torch.equal(a, b)


def test_gradients_flow_to_query_and_slot_pe() -> None:
    stream = _stream()
    tokens = stream(2, torch.device("cpu"), torch.float32)
    tokens.sum().backward()
    assert stream.query.grad is not None
    assert stream.slot_pe.grad is not None
    assert stream.query.grad.abs().sum() > 0
    assert stream.slot_pe.grad.abs().sum() > 0


def test_rejects_inconsistent_grid() -> None:
    with pytest.raises(ValueError, match="divisible"):
        _stream(num_query_tokens=479, num_views=2)
    with pytest.raises(ValueError, match="tokens per view"):
        _stream(num_query_tokens=480, grid_h=12, grid_w=12)
    with pytest.raises(ValueError, match="non-negative"):
        _stream(noise_std=-1.0)


def test_bf16_dtype_preserved() -> None:
    stream = _stream()
    tokens = stream(2, torch.device("cpu"), torch.bfloat16)
    assert tokens.dtype == torch.bfloat16
