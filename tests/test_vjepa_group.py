"""Unit tests for Proposal P05 V-JEPA 2.1 auxiliary-stream distillation plugin (W6-1)."""

from __future__ import annotations

from openwam.model.architectures.dual_system.vjepa_group import verify_vjepa_grid_alignment


def test_vjepa_grid_alignment_exact_for_robotwin_canvas() -> None:
    assert verify_vjepa_grid_alignment((384, 320), spatial_compression=16, query_grid_hw=(24, 20)) == (24, 20)
    try:
        verify_vjepa_grid_alignment((384, 384), spatial_compression=16, query_grid_hw=(24, 20))
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched canvas_hw must raise ValueError.")


def test_torch_vjepa_pooling_and_loss_if_available() -> None:
    try:
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.vjepa_group import (
        VjepaGroupSpec,
        VjepaGroupStream,
        pool_vjepa_latents_to_query_grid,
        vjepa_group_distill_loss,
    )

    spec = VjepaGroupSpec(dim=64, teacher_dim=16, readout_layers=(1, 2, 3))
    stream = VjepaGroupStream(spec)
    tokens = stream.build_tokens(2, torch.device("cpu"), torch.float32, add_noise=False)
    preds = stream.predict({1: tokens, 2: tokens, 3: tokens})

    # Simulate O(30)-scale V-JEPA latents (B=2, C=16, T_lat=3, H=24, W=20)
    raw_latents = torch.randn(2, 16, 3, 24, 20) * 30.0
    targets_last = pool_vjepa_latents_to_query_grid(
        raw_latents, num_readout_layers=3, temporal_target_mode="last_latent", normalize_targets=True
    )
    targets_mean = pool_vjepa_latents_to_query_grid(
        raw_latents, num_readout_layers=3, temporal_target_mode="mean_future", normalize_targets=True
    )
    assert len(targets_last) == 3 and targets_last[0].shape == (2, 480, 16)
    assert abs(float(targets_last[0].std()) - 1.0) < 0.15
    assert not torch.allclose(targets_last[0], targets_mean[0])

    loss, per_layer, metrics = vjepa_group_distill_loss(preds, targets_last)
    assert torch.isfinite(loss) and len(per_layer) == 3
    assert "pred_std_min" in metrics and "ln_collapse_ratio" in metrics
    loss.backward()
    assert stream.query_stream.query.grad.abs().sum() > 0
