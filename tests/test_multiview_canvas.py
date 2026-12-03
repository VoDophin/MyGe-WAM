"""Unit tests for Proposal P02 view-decoupled 3-camera L-canvas module."""

from __future__ import annotations

from openwam.model.video_backbone.multiview_canvas import (
    DEFAULT_LCANVAS_LAYOUT,
    LCanvasLayout,
    compute_per_view_motion_weights_pure,
    slot_index_map,
)


def test_lcanvas_layout_dimensions_and_bijection() -> None:
    layout = DEFAULT_LCANVAS_LAYOUT
    views = layout.views
    assert views["head"].pixel_hw == (256, 320)
    assert views["left"].pixel_hw == (128, 160)
    assert views["right"].pixel_hw == (128, 160)
    assert views["head"].grid_hw == (16, 20)
    assert views["left"].grid_hw == (8, 10)
    assert views["right"].grid_hw == (8, 10)

    idx_map = slot_index_map(layout)
    assert len(idx_map["head"]) == 320
    assert len(idx_map["left"]) == 80
    assert len(idx_map["right"]) == 80

    # Exact bijection over 0..479 with zero overlap and zero gaps.
    all_slots = idx_map["head"] + idx_map["left"] + idx_map["right"]
    assert sorted(all_slots) == list(range(480))
    # Verify exact row-major seam boundaries
    assert idx_map["head"][-1] == 15 * 20 + 19  # row 15, col 19
    assert idx_map["left"][0] == 16 * 20 + 0    # row 16, col 0
    assert idx_map["right"][0] == 16 * 20 + 10  # row 16, col 10


def test_per_view_motion_weight_prevents_wrist_egomotion_starvation() -> None:
    """When wrist cameras move 10x faster than head camera objects, global mean
    starves head object weights; per-view normalization keeps head objects high."""
    layout = DEFAULT_LCANVAS_LAYOUT
    idx_map = slot_index_map(layout)
    mags = [0.0] * 480
    # Head: 10 moving object slots with mag=1.0, rest static (0.0)
    for i in idx_map["head"][:10]:
        mags[i] = 1.0
    # Left & right wrists: all 160 slots have massive ego-motion mag=10.0
    for i in idx_map["left"] + idx_map["right"]:
        mags[i] = 10.0

    # Global mean would be ~3.35 -> head moving objects get weight 1.0 / 3.35 = 0.30!
    # Per-view normalization gives head moving objects weight capped at 5.0!
    weights = compute_per_view_motion_weights_pure(mags, layout=layout)
    head_moving_w = weights[idx_map["head"][0]]
    wrist_w = weights[idx_map["left"][0]]
    assert head_moving_w == 5.0
    assert abs(wrist_w - 1.0) < 1e-9  # uniform wrist ego-motion gets weight ~1.0, not 5.0!


def test_torch_split_and_reassemble_zero_cross_seam_leakage() -> None:
    try:
        import torch
    except ImportError:
        return

    from openwam.model.video_backbone.multiview_canvas import (
        compute_per_view_motion_weights,
        reassemble_lcanvas_tokens,
        split_lcanvas_pixels,
    )

    layout = LCanvasLayout()
    # Paint each camera view with a unique constant value (1.0, 2.0, 3.0)
    canvas = torch.zeros(2, 3, 384, 320)
    canvas[:, :, :256, :] = 1.0
    canvas[:, :, 256:, :160] = 2.0
    canvas[:, :, 256:, 160:] = 3.0

    crops = split_lcanvas_pixels(canvas, layout)
    assert crops["head"].shape == (2, 3, 256, 320)
    assert crops["left"].shape == (2, 3, 128, 160)
    assert crops["right"].shape == (2, 3, 128, 160)
    assert torch.all(crops["head"] == 1.0)
    assert torch.all(crops["left"] == 2.0)
    assert torch.all(crops["right"] == 3.0)

    # Simulate per-view token outputs carrying each view's unique constant
    toks = {
        "head": torch.full((2, 320, 8), 1.0),
        "left": torch.full((2, 80, 8), 2.0),
        "right": torch.full((2, 80, 8), 3.0),
    }
    assembled = reassemble_lcanvas_tokens(toks, layout, slot_dim=1)
    assert assembled.shape == (2, 480, 8)
    grid = assembled.view(2, 24, 20, 8)
    assert torch.all(grid[:, :16, :, :] == 1.0)
    assert torch.all(grid[:, 16:, :10, :] == 2.0)
    assert torch.all(grid[:, 16:, 10:, :] == 3.0)

    # Also test slot_dim=2 (CoTracker (B, T, N, 2) shape)
    tracks = {
        "head": torch.full((2, 9, 320, 2), 1.0),
        "left": torch.full((2, 9, 80, 2), 2.0),
        "right": torch.full((2, 9, 80, 2), 3.0),
    }
    assembled_t = reassemble_lcanvas_tokens(tracks, layout, slot_dim=2)
    assert assembled_t.shape == (2, 9, 480, 2)

    # Per-view motion weights torch check
    mag = torch.zeros(2, 480, 4)
    idx_map = slot_index_map(layout)
    mag[:, idx_map["head"][:10], :] = 1.0
    mag[:, idx_map["left"] + idx_map["right"], :] = 10.0
    w = compute_per_view_motion_weights(mag, layout=layout)
    assert float(w[0, idx_map["head"][0], 0]) == 5.0
    assert abs(float(w[0, idx_map["left"][0], 0]) - 1.0) < 1e-5
