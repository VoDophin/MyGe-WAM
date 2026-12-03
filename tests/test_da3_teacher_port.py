"""Unit tests for the ported DA3 backbone teacher (assertion S1, v1.1 shapes).

S1 contract (R-Q1):
- dummy input ``(2, 1, 3, 504, 504)`` -> 4 teacher layers, each ``(2, 1296, 2048)``
- pooled output -> ``(2, 480, 2048)`` (36x36 -> 24x20 **canvas-aligned**, not square)
- ``requires_grad`` is False everywhere
- two forwards on the same input are bit-identical

The real DA3 weights are heavy, so the heavyweight shape/determinism test is
skipped unless ``DA3_TEST_MODEL`` points at a local checkpoint. The pooling
geometry is always exercised through the module-level pure function.
"""

from __future__ import annotations

import os

import pytest
import torch
from torch import nn

from openwam.model.video_backbone.da3_teacher_port import (
    DA3BackboneTeacher,
    DA3TeacherPort,
    adaptive_pool_windows,
    pooled_slot_windows,
    spatial_pool_to_queries,
)

TEACHER_GRID = 36
QUERY_GRID_HW = (24, 20)
NUM_QUERY_TOKENS = 480


def _fake_features(batch_size: int, num_views: int, grid: int, dim: int, num_layers: int) -> list[torch.Tensor]:
    """Deterministic stand-in for the teacher's per-layer patch-token outputs."""
    base = torch.arange(batch_size * num_views * grid * grid * dim, dtype=torch.float32).reshape(
        batch_size, num_views * grid * grid, dim
    )
    return [base + layer for layer in range(num_layers)]


def test_adaptive_pool_windows_matches_pytorch() -> None:
    """The documented windows must be the ones adaptive_avg_pool2d actually averages."""
    windows = adaptive_pool_windows(TEACHER_GRID, QUERY_GRID_HW[0])
    assert len(windows) == 24
    assert windows[0] == (0, 2)
    assert windows[-1] == (34, 36)
    for start, end in windows:
        assert 0 <= start < end <= TEACHER_GRID

    # Numerical cross-check against the real op on a one-hot-per-cell input.
    marker = torch.arange(TEACHER_GRID * TEACHER_GRID, dtype=torch.float32).reshape(
        1, 1, TEACHER_GRID, TEACHER_GRID
    )
    pooled = torch.nn.functional.adaptive_avg_pool2d(marker, (QUERY_GRID_HW[0], 1))
    for out_idx, (start, end) in enumerate(windows):
        expected = marker[:, :, start:end, :].mean()
        torch.testing.assert_close(pooled[:, :, out_idx, :], expected.reshape(1, 1, 1))


def test_adaptive_pool_windows_rejects_upsampling() -> None:
    with pytest.raises(ValueError, match="must not exceed"):
        adaptive_pool_windows(36, 64)


def test_pooled_slot_windows_are_row_major() -> None:
    windows = pooled_slot_windows(TEACHER_GRID, QUERY_GRID_HW)
    assert len(windows) == NUM_QUERY_TOKENS
    row_windows = adaptive_pool_windows(TEACHER_GRID, QUERY_GRID_HW[0])
    col_windows = adaptive_pool_windows(TEACHER_GRID, QUERY_GRID_HW[1])
    for slot in range(NUM_QUERY_TOKENS):
        row, col = divmod(slot, QUERY_GRID_HW[1])
        assert windows[slot] == (row_windows[row], col_windows[col])


def test_spatial_pool_geometry() -> None:
    """(B, 1296, D) -> (B, 480, D); slot 0 is the mean of the first pool window."""
    b, v, grid, dim = 2, 1, TEACHER_GRID, 8
    features = _fake_features(b, v, grid, dim, num_layers=1)

    pooled = spatial_pool_to_queries(features, num_views=v, grid_size=grid, query_grid_size=QUERY_GRID_HW)

    assert len(pooled) == 1
    assert pooled[0].shape == (b, NUM_QUERY_TOKENS, dim)

    (row_start, row_end), (col_start, col_end) = pooled_slot_windows(grid, QUERY_GRID_HW)[0]
    src = features[0].reshape(b, v, grid, grid, dim)
    expected = src[:, 0, row_start:row_end, col_start:col_end, :].mean(dim=(1, 2))
    got = pooled[0].reshape(b, NUM_QUERY_TOKENS, dim)[:, 0, :]
    torch.testing.assert_close(got, expected)


def test_spatial_pool_rejects_bad_shapes() -> None:
    features = _fake_features(2, 1, TEACHER_GRID, 8, num_layers=1)

    with pytest.raises(ValueError, match="expected"):
        spatial_pool_to_queries(features, num_views=2, grid_size=TEACHER_GRID, query_grid_size=QUERY_GRID_HW)
    with pytest.raises(ValueError, match="must not exceed"):
        spatial_pool_to_queries(features, num_views=1, grid_size=TEACHER_GRID, query_grid_size=64)


def test_pool_preserves_view_major_order() -> None:
    """View 1's tokens must follow view 0's, not interleave with them."""
    b, v, grid, dim = 1, 2, TEACHER_GRID, 4
    features = _fake_features(b, v, grid, dim, num_layers=1)

    pooled = spatial_pool_to_queries(features, num_views=v, grid_size=grid, query_grid_size=QUERY_GRID_HW)[0]
    assert pooled.shape == (b, v * NUM_QUERY_TOKENS, dim)
    src = features[0].reshape(b, v, grid, grid, dim)
    (row_start, row_end), (col_start, col_end) = pooled_slot_windows(grid, QUERY_GRID_HW)[0]
    for view_idx in range(v):
        expected = src[:, view_idx, row_start:row_end, col_start:col_end, :].mean(dim=(1, 2))
        got = pooled.reshape(b, v, NUM_QUERY_TOKENS, dim)[:, view_idx, 0, :]
        torch.testing.assert_close(got, expected)


def test_deterministic_pooling() -> None:
    features = _fake_features(2, 1, TEACHER_GRID, 8, num_layers=1)
    a = spatial_pool_to_queries(features, num_views=1, grid_size=TEACHER_GRID, query_grid_size=QUERY_GRID_HW)[0]
    b = spatial_pool_to_queries(features, num_views=1, grid_size=TEACHER_GRID, query_grid_size=QUERY_GRID_HW)[0]
    assert torch.equal(a, b)


def test_pooled_tokens_require_no_grad() -> None:
    features = _fake_features(2, 1, TEACHER_GRID, 8, num_layers=1)
    pooled = spatial_pool_to_queries(features, num_views=1, grid_size=TEACHER_GRID, query_grid_size=QUERY_GRID_HW)[0]
    assert pooled.requires_grad is False


def test_teacher_port_query_num_tokens() -> None:
    port = DA3TeacherPort.__new__(DA3TeacherPort)
    nn.Module.__init__(port)
    port.num_views = 1
    port.grid_h, port.grid_w = QUERY_GRID_HW
    assert port.query_grid_hw == QUERY_GRID_HW
    assert port.query_num_tokens == 480


def test_teacher_backbone_defaults_large() -> None:
    from openwam.model.video_backbone.da3_teacher_port import resolve_da3_backbone_defaults

    defaults = resolve_da3_backbone_defaults("depth-anything/DA3-LARGE-1.1")
    assert defaults["teacher_layers"] == (11, 15, 19, 23)
    assert defaults["query_dim"] == 2048


@pytest.mark.skipif(
    not os.environ.get("DA3_TEST_MODEL"),
    reason="set DA3_TEST_MODEL to a local DA3-LARGE-1.1 checkpoint directory to run the real-weight test",
)
def test_s1_real_weights() -> None:
    """Full S1 contract against the real DA3-LARGE-1.1 backbone (single canvas view)."""
    model_path = os.environ["DA3_TEST_MODEL"]
    code_root = os.environ.get("DA3_CODE_ROOT") or None
    port = DA3TeacherPort(
        model_path,
        teacher_layers=(11, 15, 19, 23),
        code_root=code_root,
        num_views=1,
        grid_size=TEACHER_GRID,
        query_grid_size=QUERY_GRID_HW,
    )
    assert port.feature_dim == 2048
    assert port.teacher_layers == (11, 15, 19, 23)
    assert port.query_num_tokens == 480

    for param in port.parameters():
        assert param.requires_grad is False

    # v1 feeds the single L-shaped composite canvas, so V == 1.
    images = torch.rand(2, 1, 3, 504, 504) * 255.0

    # The raw backbone produces (B, V * 1296, D) = (2, 1296, 2048) per layer.
    raw_a = port.teacher(images)
    raw_b = port.teacher(images)
    assert len(raw_a) == 4
    for layer_out in raw_a:
        assert layer_out.shape == (2, 1296, 2048)
    for layer_a, layer_b in zip(raw_a, raw_b, strict=True):
        assert torch.equal(layer_a, layer_b)

    # The port pools those down to the 24x20 canvas query grid: (2, 480, 2048).
    out_a = port(images)
    out_b = port(images)
    assert len(out_a) == 4
    for pooled_a, pooled_b in zip(out_a, out_b, strict=True):
        assert pooled_a.shape == (2, 480, 2048)
        assert torch.equal(pooled_a, pooled_b)
