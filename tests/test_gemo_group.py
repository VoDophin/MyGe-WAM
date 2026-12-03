"""Unit tests for Proposal P03 MyGe-WAM (GeMo-WAM) unified geometry+motion stream."""

from __future__ import annotations

from openwam.model.architectures.dual_system.gemo_group import GeMoLossBalancer


def test_gemo_loss_balancer_equalizes_mismatched_scales() -> None:
    bal = GeMoLossBalancer(depth_weight=1.0, flow_weight=1.0, decay=0.9, enabled=True)
    # Suppose depth loss is ~2.0 while flow loss is ~0.2 (10x difference)
    s_d, s_f = bal.update_and_get_scales(2.0, 0.2)
    # Effective weighted contributions s_d * 2.0 and s_f * 0.2 must be equal!
    assert abs((s_d * 2.0) - (s_f * 0.2)) < 1e-9
    # Weighted 3:1 preference
    bal2 = GeMoLossBalancer(depth_weight=3.0, flow_weight=1.0, decay=0.9, enabled=True)
    sd2, sf2 = bal2.update_and_get_scales(2.0, 0.2)
    assert abs((sd2 * 2.0) / (sf2 * 0.2) - 3.0) < 1e-9


def test_gemo_loss_balancer_disabled_passthrough() -> None:
    bal = GeMoLossBalancer(depth_weight=0.7, flow_weight=0.3, enabled=False)
    assert bal.update_and_get_scales(10.0, 0.01) == (0.7, 0.3)


def test_torch_gemo_stream_and_lv1_fast_inference_if_available() -> None:
    try:
        import pytest
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.flow_group import build_flow_targets
    from openwam.model.architectures.dual_system.gemo_group import (
        GeMoGroupSpec,
        GeMoGroupStream,
        gemo_group_combined_loss,
    )
    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from openwam.model.video_backbone.flow_teacher_port import build_grid_queries
    from tests.test_depth_group_first_frame import _RecordingBackbone, _inputs

    spec = GeMoGroupSpec(dim=64, teacher_dim=16, readout_layers=(1, 3), timestep_mode="inherit")
    stream = GeMoGroupStream(spec)
    tokens = stream.build_tokens(2, torch.device("cpu"), torch.float32, add_noise=False)
    assert tokens.shape == (2, 480, 64)
    preds = stream.predict({1: tokens, 3: tokens})
    assert len(preds["depth"]) == 2 and preds["depth"][0].shape == (2, 480, 16)
    assert len(preds["flow"]) == 2 and preds["flow"][0].shape == (2, 480, 8)

    # Combined loss backprop reaches shared query stream + BOTH readout heads
    depth_targets = [torch.randn(2, 480, 16) for _ in range(2)]
    base = build_grid_queries((24, 20), (384, 320), torch.device("cpu"), torch.float32)
    xy = base[0, :, 1:]
    tracks = torch.stack([xy + float(k) * torch.tensor((4.0, 2.0)) for k in range(9)], dim=0)
    tracks = tracks.unsqueeze(0).expand(2, -1, -1, -1).contiguous()
    vis = torch.ones(2, 9, 480, dtype=torch.bool)
    flow_targets = build_flow_targets(tracks, vis, horizons=(2, 4, 6, 8), grid_hw=(24, 20), canvas_hw=(384, 320))

    bal = GeMoLossBalancer(depth_weight=1.0, flow_weight=1.0, enabled=True)
    loss, metrics = gemo_group_combined_loss(
        preds["depth"], depth_targets, preds["flow"], flow_targets, spec=spec, balancer=bal
    )
    assert torch.isfinite(loss)
    assert "depth_raw" in metrics and "flow_epe" in metrics
    loss.backward()
    assert stream.query_stream.query.grad.abs().sum() > 0
    assert stream.depth_readout.heads[0].weight.grad.abs().sum() > 0
    assert stream.flow_readout.heads[0].weight.grad.abs().sum() > 0

    # End-to-end architecture test: lv1 train keeps 3 frames; eval() fast-inference contracts to 1 frame!
    class _ArchWithBackbone(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _RecordingBackbone(dim=64, num_layers=4, num_heads=4)

    cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": 7,
        "bridge_interval": 1,
        "dim": 64,
        "ffn_dim": 256,
        "num_heads": 4,
        "text_dim": 64,
        "gemo_group": {
            "enable": True,
            "grid_hw": [24, 20],
            "dim": 64,
            "teacher_dim": 16,
            "readout_layers": [1, 3],
            "timestep_mode": "inherit",
            "fast_inference_first_frame_only": True,
        },
    }
    arch = _ArchWithBackbone(cfg=cfg)
    arch._device = torch.device("cpu")
    arch._dtype = torch.float32
    arch.init_training_schedulers(1000)

    # Training mode -> preserves all 3 video frames (lv1 video-prior preservation)
    arch.train()
    arch(
        torch.randn(1, 5, 7),
        torch.zeros(1),
        latents=torch.randn(1, 16, 3, 8, 8),
        timestep=torch.full((1,), 0.4),
        context=torch.randn(1, 4, 64),
    )
    assert arch.video_backbone.last_latents_shape[2] == 3

    # Eval mode -> fast 1-frame inference contraction (zero mismatch for ActionDiT!)
    arch.eval()
    with torch.no_grad():
        arch(
            torch.randn(1, 5, 7),
            torch.zeros(1),
            latents=torch.randn(1, 16, 3, 8, 8),
            timestep=torch.full((1,), 0.4),
            context=torch.randn(1, 4, 64),
        )
    assert arch.video_backbone.last_latents_shape[2] == 1
    assert torch.all(arch.video_backbone.last_timestep == 0)

    # E3.3 opt-in pseudo-3D scene flow (3K channels) inside GeMoGroupStream & combined loss
    from openwam.model.architectures.dual_system.scene_flow_3d import build_pseudo_3d_scene_flow_targets

    spec_3d = GeMoGroupSpec(dim=64, teacher_dim=16, readout_layers=(1, 3), use_pseudo_3d_flow=True)
    assert spec_3d.flow_channels == 12  # 3 * 4 horizons
    stream_3d = GeMoGroupStream(spec_3d)
    tok3 = stream_3d.build_tokens(2, torch.device("cpu"), torch.float32, add_noise=False)
    preds_3d = stream_3d.predict({1: tok3, 3: tok3})
    assert preds_3d["flow"][0].shape == (2, 480, 12)
    depth_maps = torch.full((2, 9, 384, 320), 1.5)
    depth_maps[:, 4:] = 2.0
    sf3d_targets = build_pseudo_3d_scene_flow_targets(
        tracks, vis, depth_maps, horizons=(2, 4, 6, 8), grid_hw=(24, 20), canvas_hw=(384, 320)
    )
    loss_3d, metrics_3d = gemo_group_combined_loss(
        preds_3d["depth"], depth_targets, preds_3d["flow"], sf3d_targets, spec=spec_3d
    )
    assert torch.isfinite(loss_3d) and "flow_sf3d_epe_xy" in metrics_3d and "flow_sf3d_mae_logz" in metrics_3d

    # Mutual exclusivity check
    with pytest.raises(ValueError, match="mutually exclusive"):
        bad_cfg = dict(cfg)
        bad_cfg["depth_group"] = {"enable": True, "grid_hw": [24, 20], "dim": 64, "teacher_dim": 16}
        _ArchWithBackbone(cfg=bad_cfg)
