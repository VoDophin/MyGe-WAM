"""Cross-benchmark compatibility tests for Stage 4 LIBERO-Plus aux-stream deployment (W6-4)."""

from __future__ import annotations

from pathlib import Path

from openwam.model.video_backbone.multiview_canvas import LCanvasLayout, active_slot_mask_pure

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_libero_plus_two_camera_layout_masks_black_right_tile() -> None:
    cfg_text = (REPO_ROOT / "benchmarks/libero-plus/policy_config.yml").read_text(encoding="utf-8")
    # Verify LIBERO-Plus declares head + left_wrist and null right_wrist
    assert "head_camera_key: agentview_image" in cfg_text
    assert "left_wrist_camera_key: robot0_eye_in_hand_image" in cfg_text
    assert "right_wrist_camera_key: null" in cfg_text

    libero_layout = LCanvasLayout(active_views=("head", "left"))
    mask = active_slot_mask_pure(libero_layout)
    assert len(mask) == 480
    assert sum(mask) == 400       # 320 head + 80 left wrist active
    assert mask[0] is True        # head top-left
    assert mask[16 * 20 + 0] is True   # left wrist
    assert mask[16 * 20 + 10] is False  # right wrist black tile masked out!
