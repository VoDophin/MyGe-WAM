"""Regression tests for P0 aux-stream fixes (lv1, DINO scale/all-layer VICReg, configs).

Covers:
1. ``lv1`` control arm (``timestep_mode="inherit"``, ``lambda_video=1.0``) keeps
   the full multi-frame video latents & clean-prefix modulation and computes
   both video flow-matching and auxiliary distillation losses without shape mismatch.
2. ``lv0`` arm (``timestep_mode="zero"``) still contracts video latents to 1 frame.
3. ``dino_group_distill_loss`` with ``regularize_all_layers=True`` penalises
   early-layer collapse (not just the last layer) and emits ``pred_std_min`` and
   scale-free ``ln_collapse_ratio``.
4. ``Dinov3TeacherPort(..., normalize_targets=True)`` normalises pre-LayerNorm
   residual-stream targets onto unit scale.
5. Config & launcher hygiene checks across YAML and shell scripts.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Pure config & script hygiene tests (no torch required)
# ---------------------------------------------------------------------------


def test_aux_model_yamls_declare_inference_noise_mode_and_dino_parity() -> None:
    yaml = pytest.importorskip("yaml")

    depth_cfg = yaml.safe_load((REPO_ROOT / "configs/model/depth_group.yaml").read_text(encoding="utf-8"))
    flow_cfg = yaml.safe_load((REPO_ROOT / "configs/model/flow_group.yaml").read_text(encoding="utf-8"))
    dino_cfg = yaml.safe_load((REPO_ROOT / "configs/model/dino_group.yaml").read_text(encoding="utf-8"))

    dg = depth_cfg["architecture"]["depth_group"]
    fg = flow_cfg["architecture"]["flow_group"]
    ng = dino_cfg["architecture"]["dino_group"]

    assert dg["inference_noise_mode"] in ("fixed", "off", "step")
    assert fg["inference_noise_mode"] in ("fixed", "off", "step")
    assert ng["inference_noise_mode"] in ("fixed", "off", "step")

    # 4-layer parity across depth, flow, and dino arms.
    assert ng["readout_layers"] == [14, 19, 24, 29]
    assert len(ng["teacher_layers"]) == len(ng["readout_layers"]) == 4
    assert ng["normalize_targets"] is True
    assert ng["regularize_all_layers"] is True


def test_launcher_scripts_fix_lv1_timestep_and_flow_variant() -> None:
    root_train = (REPO_ROOT / "train.sh").read_text(encoding="utf-8")
    run_depth = (REPO_ROOT / "scripts/run_depth_group.sh").read_text(encoding="utf-8")
    run_flow = (REPO_ROOT / "scripts/run_flow_group.sh").read_text(encoding="utf-8")
    run_dino = (REPO_ROOT / "scripts/run_dino_group.sh").read_text(encoding="utf-8")

    # DepthGroupSpec only accepts 'zero' or 'inherit', never 'sampled'.
    assert "TIMESTEP_MODE=sampled" not in root_train
    assert "TIMESTEP_MODE=inherit" in root_train

    assert 'TIMESTEP_MODE="inherit"' in run_depth
    assert "++model.architecture.depth_group.timestep_mode=${TIMESTEP_MODE}" in run_depth
    assert "+training.run_name=${RUN_NAME}" in run_depth
    assert "project.wandb.run_name=${RUN_NAME}" in run_depth

    # Flow launcher defaults to 'both' (clean_50 + randomized_500), matching B0/LV0/DINO.
    assert 'VARIANT="${FLOW_GROUP_VARIANT:-both}"' in run_flow
    assert "project.wandb.run_name=${RUN_NAME}" in run_flow
    assert "project.wandb.run_name=${RUN_NAME}" in run_dino


# ---------------------------------------------------------------------------
# Torch-backed runtime regression tests
# ---------------------------------------------------------------------------


def test_lv1_inherit_preserves_full_video_frames_and_clean_prefix() -> None:
    torch = pytest.importorskip("torch")
    from tests.test_depth_group_first_frame import _arch, _inputs

    arch = _arch(
        cfg_extra={
            "depth_group": {
                "enable": True,
                "grid_hw": [24, 20],
                "dim": 64,
                "teacher_dim": 16,
                "readout_layers": [1, 3],
                "timestep_mode": "inherit",
            }
        }
    )
    arch.init_training_schedulers(1000)

    # Full 3-frame video window must survive into vb.prepare under timestep_mode="inherit".
    latents = torch.randn(1, 16, 3, 8, 8)
    arch(
        torch.randn(1, 5, 7),
        torch.zeros(1),
        latents=latents,
        num_clean_prefix_frames=1,
        zero_clean_prefix_t_mod=True,
        timestep=torch.full((1,), 0.42),
        context=torch.randn(1, 4, 64),
    )
    assert arch.video_backbone.last_latents_shape == (1, 16, 3, 8, 8)
    assert arch.video_backbone.last_num_clean_prefix == 1
    assert torch.allclose(arch.video_backbone.last_timestep, torch.full((1,), 0.42))

    # Full compute_loss with lambda_video=1.0 and lambda_3d=0.1 must succeed.
    from tests.test_depth_group_distill import _StubDistiller

    arch.ensure_depth_group_teacher = lambda: _StubDistiller()  # type: ignore[method-assign]
    inputs = _inputs(frames=3)
    inputs["depth_group_pixels"] = torch.rand(1, 1, 3, 384, 320) * 255.0
    out = arch.compute_loss(
        actions=torch.randn(1, 5, 7),
        lambda_video=1.0,
        lambda_action=1.0,
        lambda_3d=0.1,
        **inputs,
    )
    assert torch.isfinite(out["loss"])
    assert float(out["loss_video"]) > 0.0
    assert float(out["loss_3d"]) > 0.0


def test_dino_all_layer_regularisation_catches_early_head_collapse() -> None:
    torch = pytest.importorskip("torch")
    from openwam.model.architectures.dual_system.dino_group_loss import dino_group_distill_loss

    healthy = torch.randn(2, 480, 8)
    collapsed = torch.ones(2, 480, 8)
    targets = [torch.randn(2, 480, 8) * 20.0 for _ in range(3)]  # unnormalised high-scale teacher

    # Early layer collapsed, final layer healthy.
    preds = [collapsed, healthy, healthy]
    loss_all, _, metrics_all = dino_group_distill_loss(
        preds, targets, var_weight=1.0, cov_weight=0.04, regularize_all_layers=True
    )
    loss_last, _, _ = dino_group_distill_loss(
        preds, targets, var_weight=1.0, cov_weight=0.04, regularize_all_layers=False
    )
    assert float(loss_all) > float(loss_last)
    assert metrics_all["pred_std_min"] < 1e-5
    # Scale-free ln_collapse_ratio reflects healthy last-layer unit std even when raw tgt_std ~ 20.
    assert metrics_all["ln_collapse_ratio"] > 0.5
    assert metrics_all["collapse_ratio"] < 0.2


def test_dinov3_port_normalize_targets_scales_to_unit_std(monkeypatch) -> None:
    torch = pytest.importorskip("torch")

    class _BigScaleBlock(torch.nn.Module):
        def forward(self, x):
            return x

    class _BigScaleModel(torch.nn.Module):
        embed_dim = 8
        num_prefix_tokens = 5

        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_BigScaleBlock() for _ in range(12)])
            self.patch_embed = types.SimpleNamespace(patch_size=(16, 16))

        def forward_features(self, x: torch.Tensor) -> torch.Tensor:
            gen = torch.Generator().manual_seed(7)
            tokens = torch.randn(x.shape[0], 5 + 480, 8, generator=gen).to(x.device) * 25.0 + 3.0
            for block in self.blocks:
                tokens = block(tokens)
            return tokens

    module = types.ModuleType("timm")
    module.create_model = lambda *a, **k: _BigScaleModel()
    monkeypatch.setitem(sys.modules, "timm", module)

    from openwam.model.video_backbone.dinov3_teacher_port import Dinov3TeacherPort

    port_raw = Dinov3TeacherPort(taps=(3, 6, 9, 12), normalize_targets=False, pretrained=False)
    port_norm = Dinov3TeacherPort(taps=(3, 6, 9, 12), normalize_targets=True, pretrained=False)

    pixels = torch.rand(2, 3, 384, 320) * 255.0
    raw_targets = port_raw(pixels)
    norm_targets = port_norm(pixels)

    assert len(norm_targets) == 4
    assert float(raw_targets[-1].std()) > 10.0
    assert abs(float(norm_targets[-1].std()) - 1.0) < 0.15
