"""Unit tests for W10-3 (P06 Temporal Geometry) and W11-1 (Inference Latency Benchmarker)."""

from __future__ import annotations

from scripts.benchmark_inference_latency import compute_mot_token_budgets, summarize_latencies_ms


def test_mot_token_budget_confirms_3x_attention_speedup_for_fast_1frame() -> None:
    budgets = compute_mot_token_budgets(tokens_per_frame=120, num_video_frames=9, aux_tokens=480, action_tokens=32)
    assert budgets["B0_9frame"]["total_tokens"] == 1112
    assert budgets["GeMo_FastInfer_1frame"]["total_tokens"] == 632
    assert budgets["LV1_9frame_plus_aux"]["total_tokens"] == 1592
    # 1112^2 / 632^2 ~= 3.095x attention reduction over B0!
    assert budgets["GeMo_FastInfer_1frame"]["theoretical_attn_speedup_vs_b0"] > 3.0


def test_summarize_latencies_ms_statistics() -> None:
    stats = summarize_latencies_ms([100.0, 120.0, 110.0, 130.0, 140.0])
    assert abs(stats["mean_ms"] - 120.0) < 1e-9
    assert abs(stats["p50_ms"] - 120.0) < 1e-9
    assert stats["min_ms"] == 100.0 and stats["max_ms"] == 140.0
    assert abs(stats["chunk_hz"] - (1000.0 / 120.0)) < 1e-9


def test_torch_temporal_geometry_loss_if_available() -> None:
    try:
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.temporal_geometry import (
        TemporalGeometrySpec,
        temporal_geometry_distill_loss,
    )

    spec = TemporalGeometrySpec(keyframe_indices=(4, 8), delta_loss_weight=0.5)
    assert spec.keyframe_indices == (4, 8)
    # Two keyframes (t=4, t=8), each with 2 readout layers of shape (B=2, N=480, D=16)
    p_mid = [torch.randn(2, 480, 16, requires_grad=True) for _ in range(2)]
    p_end = [torch.randn(2, 480, 16, requires_grad=True) for _ in range(2)]
    t_mid = [torch.randn(2, 480, 16) for _ in range(2)]
    t_end = [torch.randn(2, 480, 16) for _ in range(2)]

    loss, metrics = temporal_geometry_distill_loss(
        [p_mid, p_end], [t_mid, t_end], layer_weights=(1.0, 1.5), delta_loss_weight=0.5
    )
    assert torch.isfinite(loss)
    assert metrics["tgeom_static"] > 0.0 and metrics["tgeom_delta"] > 0.0
    loss.backward()
    assert p_mid[0].grad.abs().sum() > 0 and p_end[0].grad.abs().sum() > 0


def test_torch_gemo_stream_with_p06_temporal_keyframes_if_available() -> None:
    try:
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.flow_group import build_flow_targets
    from openwam.model.video_backbone.flow_teacher_port import build_grid_queries
    from openwam.model.architectures.dual_system.gemo_group import (
        GeMoGroupSpec,
        GeMoGroupStream,
        GeMoLossBalancer,
        gemo_group_combined_loss,
    )

    # 1. R1 check: default temporal_keyframe_indices=() allocates no extra temporal readout heads
    spec_default = GeMoGroupSpec(
        num_query_tokens=480, grid_h=24, grid_w=20, dim=32, teacher_dim=16, readout_layers=(1, 3)
    )
    stream_default = GeMoGroupStream(spec_default)
    assert stream_default.temporal_depth_readouts is None

    # 2. P06 opt-in: temporal_keyframe_indices=(4, 8) adds 1 earlier-keyframe head and flows grad through both keyframes + delta
    spec_p06 = GeMoGroupSpec(
        num_query_tokens=480,
        grid_h=24,
        grid_w=20,
        dim=32,
        teacher_dim=16,
        readout_layers=(1, 3),
        temporal_keyframe_indices=(4, 8),
        temporal_delta_weight=0.5,
    )
    stream_p06 = GeMoGroupStream(spec_p06)
    assert stream_p06.temporal_depth_readouts is not None
    assert len(stream_p06.temporal_depth_readouts) == 1

    hidden = {1: torch.randn(2, 480, 32, requires_grad=True), 3: torch.randn(2, 480, 32, requires_grad=True)}
    preds = stream_p06.predict(hidden)
    assert "depth_keyframes" in preds and len(preds["depth_keyframes"]) == 2

    depth_tgts_by_kf = [
        [torch.randn(2, 480, 16) for _ in range(2)],
        [torch.randn(2, 480, 16) for _ in range(2)],
    ]
    base = build_grid_queries((24, 20), (384, 320), torch.device("cpu"), torch.float32)
    xy = base[0, :, 1:]
    tracks = torch.stack([xy + float(k) * torch.tensor((3.0, 2.0)) for k in range(9)], dim=0)
    tracks = tracks.unsqueeze(0).expand(2, -1, -1, -1).contiguous()
    vis = torch.ones(2, 9, 480, dtype=torch.bool)
    flow_tgts = build_flow_targets(tracks, vis, horizons=(2, 4, 6, 8), grid_hw=(24, 20), canvas_hw=(384, 320))
    bal = GeMoLossBalancer(depth_weight=1.0, flow_weight=1.0, enabled=True)
    loss, metrics = gemo_group_combined_loss(
        preds["depth"],
        depth_tgts_by_kf[-1],
        preds["flow"],
        flow_tgts,
        spec=spec_p06,
        balancer=bal,
        depth_predictions_by_keyframe=preds["depth_keyframes"],
        depth_targets_by_keyframe=depth_tgts_by_kf,
    )
    assert torch.isfinite(loss)
    assert "tgeom_static" in metrics and "tgeom_delta" in metrics
    loss.backward()
    assert hidden[1].grad is not None and hidden[1].grad.abs().sum() > 0
    assert stream_p06.temporal_depth_readouts[0].heads[0].weight.grad.abs().sum() > 0
