"""Slot-order assertion across the teacher / student boundary (R-Q2 item 1).

R-Q2 hardening item ①: *"槽位序断言进 S2"*. If the teacher's pooled target
flattening and the student's query-slot ordering ever disagree, ``loss_3d``
would still go down (the model would just learn a permutation-invariant
average) while the 3D stream learns nothing spatial -- a silent failure. These
tests pin the two orderings together numerically.

Contract, for every slot ``k`` in ``[0, 480)``:

1. the student's slot ``k`` is canvas cell ``(k // 20, k % 20)`` (row-major over
   the 24x20 canvas),
2. the teacher's pooled slot ``k`` is the average of exactly the source patch
   window that :func:`pooled_slot_windows` reports for ``k``,
3. that source window's centre sits within **half a canvas cell** of the canvas
   cell centre from (1) -- i.e. the two sides really do look at the same region.
"""

from __future__ import annotations

import torch

from openwam.model.architectures.dual_system.depth_group import (
    DEFAULT_NUM_QUERY_TOKENS,
    DEFAULT_QUERY_GRID_HW,
    DepthGroupQueryStream,
    canvas_slot_coords,
)
from openwam.model.video_backbone.da3_teacher_port import pooled_slot_windows, spatial_pool_to_queries

TEACHER_GRID = 36
GRID_H, GRID_W = DEFAULT_QUERY_GRID_HW
NUM_SLOTS = DEFAULT_NUM_QUERY_TOKENS


def _marker_features(dim: int = 4) -> list[torch.Tensor]:
    """One teacher layer where patch cell ``(r, c)`` carries marker ``r * 36 + c``.

    Using a per-cell marker makes the pooling permutation observable: pooling
    the wrong window (or flattening in the wrong order) changes the value.
    """
    marker = torch.arange(TEACHER_GRID * TEACHER_GRID, dtype=torch.float32)
    features = marker.unsqueeze(-1).expand(TEACHER_GRID * TEACHER_GRID, dim).contiguous()
    return [features.unsqueeze(0).clone()]


def test_student_slot_order_is_canvas_row_major() -> None:
    """Slot k == canvas cell (k // 20, k % 20); the last slot is the bottom-right cell."""
    coords = canvas_slot_coords(GRID_H, GRID_W)
    assert coords.shape == (NUM_SLOTS, 2)
    expected = torch.stack(
        [
            torch.arange(NUM_SLOTS, dtype=torch.int64) // GRID_W,
            torch.arange(NUM_SLOTS, dtype=torch.int64) % GRID_W,
        ],
        dim=1,
    )
    assert torch.equal(coords, expected)

    stream = DepthGroupQueryStream(dim=64)
    assert torch.equal(stream.slot_coords, coords)
    assert stream.slot_coords[0].tolist() == [0, 0]
    assert stream.slot_coords[GRID_W].tolist() == [1, 0]  # wraps to the next canvas row
    assert stream.slot_coords[NUM_SLOTS - 1].tolist() == [GRID_H - 1, GRID_W - 1]


def test_teacher_pool_uses_the_declared_window_for_every_slot() -> None:
    """Pooled slot k equals the mean of pooled_slot_windows(36, 24x20)[k]."""
    features = _marker_features()
    pooled = spatial_pool_to_queries(
        features,
        num_views=1,
        grid_size=TEACHER_GRID,
        query_grid_size=(GRID_H, GRID_W),
    )[0]
    assert pooled.shape == (1, NUM_SLOTS, 4)

    marker_grid = torch.arange(TEACHER_GRID * TEACHER_GRID, dtype=torch.float32).reshape(
        TEACHER_GRID, TEACHER_GRID
    )
    windows = pooled_slot_windows(TEACHER_GRID, (GRID_H, GRID_W))
    assert len(windows) == NUM_SLOTS

    for slot in range(NUM_SLOTS):
        (row_start, row_end), (col_start, col_end) = windows[slot]
        expected = marker_grid[row_start:row_end, col_start:col_end].mean()
        # Every channel carries the same marker, so the pooled row is constant.
        torch.testing.assert_close(
            pooled[0, slot],
            expected.expand(4).clone(),
            msg=lambda m: f"slot {slot}: {m}",
        )


def test_pooled_window_centre_lands_in_its_canvas_cell() -> None:
    """The teacher's source window centre is within half a canvas cell of the slot's cell centre."""
    windows = pooled_slot_windows(TEACHER_GRID, (GRID_H, GRID_W))
    half_row, half_col = 0.5 / GRID_H, 0.5 / GRID_W

    for slot in range(NUM_SLOTS):
        row, col = divmod(slot, GRID_W)
        (row_start, row_end), (col_start, col_end) = windows[slot]

        # Normalised [0, 1] canvas coordinates of the averaged region's centre.
        centre_row = ((row_start + row_end) / 2.0) / TEACHER_GRID
        centre_col = ((col_start + col_end) / 2.0) / TEACHER_GRID
        ideal_row = (row + 0.5) / GRID_H
        ideal_col = (col + 0.5) / GRID_W

        assert abs(centre_row - ideal_row) < half_row, f"slot {slot} row drifted: {centre_row} vs {ideal_row}"
        assert abs(centre_col - ideal_col) < half_col, f"slot {slot} col drifted: {centre_col} vs {ideal_col}"


def test_slot_ordering_is_monotone_along_the_canvas() -> None:
    """Walking slots left-to-right then top-to-bottom sweeps the canvas in order."""
    windows = pooled_slot_windows(TEACHER_GRID, (GRID_H, GRID_W))

    # Row centres strictly increase down the canvas; column centres strictly
    # increase along a canvas row.
    row_centres = [((r0 + r1) / 2.0) for ((r0, r1), _) in windows]
    for row in range(GRID_H):
        row_slice = row_centres[row * GRID_W : (row + 1) * GRID_W]
        assert len(set(row_slice)) == 1  # same canvas row -> same source rows
    row_per_slot = [row_centres[row * GRID_W] for row in range(GRID_H)]
    assert row_per_slot == sorted(row_per_slot)
    assert len(set(row_per_slot)) == GRID_H

    col_centres = [((c0 + c1) / 2.0) for (_, (c0, c1)) in windows]
    first_row = col_centres[:GRID_W]
    assert first_row == sorted(first_row)
    assert len(set(first_row)) == GRID_W


def test_student_and_teacher_defaults_agree() -> None:
    """Guard against the two modules drifting apart on the slot count."""
    stream = DepthGroupQueryStream(dim=64)
    windows = pooled_slot_windows(TEACHER_GRID, (GRID_H, GRID_W))
    assert stream.num_query_tokens == NUM_SLOTS == len(windows) == GRID_H * GRID_W
    assert (stream.grid_h, stream.grid_w) == (GRID_H, GRID_W)
