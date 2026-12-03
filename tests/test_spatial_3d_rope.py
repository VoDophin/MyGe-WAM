"""Unit tests for Proposal P02 Wan-native 3D spatial-temporal query RoPE."""

from __future__ import annotations

from openwam.model.video_backbone.wan.spatial_query_rope import (
    compute_spatial_3d_query_coords,
    rope_inner_product_score,
    wan3d_complex_pair_splits,
)


def test_wan3d_pair_splits_match_wan22_dit() -> None:
    # Wan2.2-TI2V-5B: head_dim=128 -> f=44(22), h=42(21), w=42(21) -> total 64
    assert wan3d_complex_pair_splits(128) == (22, 21, 21)
    assert sum(wan3d_complex_pair_splits(128)) == 64
    # Small mock test dims must also sum cleanly to head_dim // 2
    for hd in (8, 16, 32, 64, 96, 128):
        splits = wan3d_complex_pair_splits(hd)
        assert sum(splits) == hd // 2
        assert all(s > 0 for s in splits)


def test_spatial_3d_query_coords_align_2x2_subblocks_to_video_patches() -> None:
    coords = compute_spatial_3d_query_coords((24, 20), (12, 10), temporal_index=1.0)
    assert len(coords) == 480
    # Top-left 2x2 query cells (0,0), (0,1), (1,0), (1,1) surround video patch (t=0, h=0, w=0)
    subblock = [coords[0], coords[1], coords[20], coords[21]]
    mean_h = sum(c[1] for c in subblock) / 4.0
    mean_w = sum(c[2] for c in subblock) / 4.0
    assert abs(mean_h - 0.0) < 1e-12
    assert abs(mean_w - 0.0) < 1e-12
    assert all(c[0] == 1.0 for c in subblock)

    # Bottom-right 2x2 query cells surround video patch (h=11, w=9)
    br = [coords[22 * 20 + 18], coords[22 * 20 + 19], coords[23 * 20 + 18], coords[23 * 20 + 19]]
    assert abs(sum(c[1] for c in br) / 4.0 - 11.0) < 1e-12
    assert abs(sum(c[2] for c in br) / 4.0 - 9.0) < 1e-12


def test_spatial_3d_rope_preserves_spatial_locality_with_video_frame() -> None:
    coords = compute_spatial_3d_query_coords((24, 20), (12, 10), temporal_index=1.0)
    # Video token at conditioning frame (t=0, h=0, w=0)
    v_origin = (0.0, 0.0, 0.0)
    q_near = coords[0]             # (1.0, -0.25, -0.25) -> directly over video patch (0, 0)
    q_far = coords[23 * 20 + 19]   # (1.0, 11.25, 9.25)  -> opposite corner of canvas

    s_near = rope_inner_product_score(v_origin, q_near, head_dim=128)
    s_far = rope_inner_product_score(v_origin, q_far, head_dim=128)
    assert s_near > s_far + 0.15


def test_torch_spatial_3d_rope_extension_if_available() -> None:
    try:
        import torch
    except ImportError:
        return

    from openwam.model.video_backbone.wan.action_tokens import extend_freqs_with_query_tokens

    video_freqs = torch.polar(torch.ones(120, 1, 64, dtype=torch.float64), torch.zeros(120, 1, 64, dtype=torch.float64)).to(
        torch.complex64
    )
    ext_3d = extend_freqs_with_query_tokens(
        video_freqs,
        480,
        rope_mode="spatial_3d",
        grid_hw=(24, 20),
        video_grid_hw=(12, 10),
        temporal_index=1.0,
    )
    assert ext_3d.shape == (120 + 480, 1, 64)
    assert ext_3d.dtype == video_freqs.dtype
    assert torch.allclose(ext_3d[:120], video_freqs)
    assert torch.allclose(ext_3d[120:].abs(), torch.ones_like(ext_3d[120:].abs()), atol=1e-5)
    # Distinct slots get distinct 3D rotations
    assert not torch.allclose(ext_3d[120], ext_3d[121])
    assert not torch.allclose(ext_3d[120], ext_3d[120 + 20])
