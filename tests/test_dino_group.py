"""Semantic-group arm (DINOv3) tests: config, loss, teacher port, wiring.

The teacher is stubbed in every test. What is pinned down here is the *wiring*
(targets -> forward -> readout -> loss -> result dict) and the loss maths, not
DINOv3's feature quality - that is ``scripts/dino_smoke_gate.py``'s job.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from tests.test_depth_group_runtime import _DepthGroupMockBackbone
from tests.test_openwam_trainer import _make_fake_loss_inputs

DIM = 64
FEAT = 8
ACTION_DIM = 7
T_ACTION = 5
H, W = 384, 320
TOKENS = 480


# ---------------------------------------------------------------------------
# Spec / config
# ---------------------------------------------------------------------------


def test_spec_derives_from_block() -> None:
    from openwam.model.architectures.dual_system.dino_group import (
        DinoGroupSpec,
        dino_group_spec_from_config,
    )

    spec = dino_group_spec_from_config(
        {
            "dino_group": {
                "enable": True,
                "grid_hw": [24, 20],
                "teacher_dim": 768,
                "teacher_layers": [4, 8, 12],
                "readout_layers": [19, 24, 29],
            }
        },
        trunk_dim=3072,
    )
    assert isinstance(spec, DinoGroupSpec)
    assert spec.num_query_tokens == TOKENS
    assert spec.dim == 3072
    assert spec.teacher_dim == 768
    assert spec.teacher_layers == (4, 8, 12)
    assert spec.canvas_hw == (384, 320)


def test_disabled_block_returns_none() -> None:
    from openwam.model.architectures.dual_system.dino_group import dino_group_spec_from_config

    assert dino_group_spec_from_config({}) is None
    assert dino_group_spec_from_config({"dino_group": {"enable": False}}) is None
    assert dino_group_spec_from_config(None) is None


def test_tap_readout_length_mismatch_is_rejected() -> None:
    """One readout head per teacher tap is a hard requirement (1:1 pairing)."""
    from openwam.model.architectures.dual_system.dino_group import dino_group_spec_from_config

    with pytest.raises(ValueError, match="readout_layers"):
        dino_group_spec_from_config(
            {
                "dino_group": {
                    "enable": True,
                    "teacher_layers": [4, 8, 12],
                    "readout_layers": [19, 24],
                }
            }
        )


def test_grid_must_match_token_count() -> None:
    from openwam.model.architectures.dual_system.dino_group import DinoGroupSpec

    with pytest.raises(ValueError, match="num_query_tokens"):
        DinoGroupSpec(num_query_tokens=500, grid_h=24, grid_w=20, readout_layers=(1, 2, 3))


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def _preds(batch: int = 2, layers: int = 3, feat: int = FEAT, scale: float = 1.0) -> list:
    return [torch.randn(batch, TOKENS, feat) * scale for _ in range(layers)]


def test_loss_returns_per_layer_and_metrics() -> None:
    from openwam.model.architectures.dual_system.dino_group_loss import dino_group_distill_loss

    preds = _preds()
    targets = [torch.randn(2, TOKENS, FEAT) for _ in range(3)]
    loss, per_layer, metrics = dino_group_distill_loss(preds, targets, var_weight=0.0, cov_weight=0.0)
    assert torch.isfinite(loss)
    assert len(per_layer) == 3
    for key in ("feat_std", "pred_std", "collapse_ratio", "cos", "var_term"):
        assert key in metrics, f"missing metric {key}"


def test_constant_prediction_is_flagged_as_collapse() -> None:
    """The whole point of the VICReg terms: a constant head must be visible."""
    from openwam.model.architectures.dual_system.dino_group_loss import dino_group_distill_loss

    const = [torch.ones(2, TOKENS, FEAT) for _ in range(3)]
    targets = [torch.randn(2, TOKENS, FEAT) for _ in range(3)]
    _, _, metrics = dino_group_distill_loss(const, targets, var_weight=0.0, cov_weight=0.0)
    assert metrics["collapse_ratio"] < 0.05
    assert metrics["pred_std"] < 1e-5

    healthy = _preds()
    _, _, healthy_metrics = dino_group_distill_loss(healthy, targets, var_weight=0.0, cov_weight=0.0)
    assert healthy_metrics["collapse_ratio"] > 10 * metrics["collapse_ratio"]


def test_variance_term_pushes_a_constant_batch() -> None:
    from openwam.model.architectures.dual_system.dino_group_loss import variance_term

    const = torch.ones(1, TOKENS, FEAT)
    varied = torch.randn(1, TOKENS, FEAT)
    assert float(variance_term(const)) > float(variance_term(varied))


def test_covariance_term_penalises_redundant_dims() -> None:
    from openwam.model.architectures.dual_system.dino_group_loss import covariance_term

    base = torch.randn(1, TOKENS, 1)
    redundant = base.expand(-1, -1, FEAT).contiguous()  # all dims identical
    independent = torch.randn(1, TOKENS, FEAT)
    assert float(covariance_term(redundant)) > float(covariance_term(independent))


def test_loss_rejects_shape_mismatch() -> None:
    from openwam.model.architectures.dual_system.dino_group_loss import dino_group_distill_loss

    with pytest.raises(ValueError, match="shapes differ"):
        dino_group_distill_loss(
            [torch.randn(1, TOKENS, FEAT)],
            [torch.randn(1, TOKENS, FEAT + 1)],
        )


def test_loss_rejects_prediction_target_count_mismatch() -> None:
    from openwam.model.architectures.dual_system.dino_group_loss import dino_group_distill_loss

    with pytest.raises(ValueError, match="teacher targets"):
        dino_group_distill_loss(_preds(layers=3), [torch.randn(2, TOKENS, FEAT)])


# ---------------------------------------------------------------------------
# Teacher port (fake timm - no 340 MB download)
# ---------------------------------------------------------------------------


class _FakeBlock(torch.nn.Module):
    def forward(self, x):  # noqa: D401 - trivial identity block
        return x


class _FakeTimmModel(torch.nn.Module):
    embed_dim = FEAT
    num_prefix_tokens = 5  # CLS + 4 registers, as DINOv3 really is

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_FakeBlock() for _ in range(12)])
        self.patch_embed = types.SimpleNamespace(patch_size=(16, 16))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        n_prefix = self.num_prefix_tokens
        tokens = torch.zeros(x.shape[0], n_prefix + TOKENS, self.embed_dim, device=x.device)
        for block in self.blocks:
            tokens = block(tokens)
        return tokens


def _fake_timm(monkeypatch) -> None:
    module = types.ModuleType("timm")
    module.create_model = lambda *a, **k: _FakeTimmModel()
    monkeypatch.setitem(sys.modules, "timm", module)


def test_port_strips_prefix_and_returns_one_target_per_tap(monkeypatch) -> None:
    _fake_timm(monkeypatch)
    from openwam.model.video_backbone.dinov3_teacher_port import Dinov3TeacherPort

    port = Dinov3TeacherPort(taps=(4, 8, 12), grid_hw=(24, 20), canvas_hw=(384, 320), pretrained=False)
    assert port.num_query_tokens == TOKENS
    assert port.feature_dim == FEAT
    targets = port(torch.rand(2, 3, H, W) * 255.0)
    assert len(targets) == 3
    for target in targets:
        # 485 tokens in, 480 out: the CLS + 4 registers must be stripped.
        assert tuple(target.shape) == (2, TOKENS, FEAT)


def test_port_rejects_canvas_grid_mismatch(monkeypatch) -> None:
    _fake_timm(monkeypatch)
    from openwam.model.video_backbone.dinov3_teacher_port import Dinov3TeacherPort

    with pytest.raises(ValueError, match="canvas_hw"):
        Dinov3TeacherPort(grid_hw=(24, 20), canvas_hw=(384, 384), pretrained=False)


def test_port_rejects_bad_tap_depth(monkeypatch) -> None:
    _fake_timm(monkeypatch)
    from openwam.model.video_backbone.dinov3_teacher_port import Dinov3TeacherPort

    with pytest.raises(ValueError, match="exceed the model depth"):
        Dinov3TeacherPort(taps=(13,), pretrained=False)


# ---------------------------------------------------------------------------
# Architecture wiring
# ---------------------------------------------------------------------------


class _RecordingBackbone(_DepthGroupMockBackbone):
    def prepare(self, **inputs):
        self.last_latents_shape = tuple(inputs["latents"].shape)
        return super().prepare(**inputs)


def _arch(*, dino_enable: bool = True, flow_enable: bool = False, extra=None):
    from openwam.model.architectures.dual_system.joint_self_attn import (
        DualSystemSelfAttnArchitecture,
    )

    class _ArchWithBackbone(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _RecordingBackbone(dim=DIM, num_layers=4, num_heads=4)

    cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": ACTION_DIM,
        "bridge_interval": 1,
        "dim": DIM,
        "ffn_dim": 4 * DIM,
        "num_heads": 4,
        "text_dim": DIM,
        # Keep the taps inside the 4-layer mock trunk.
        "dino_group": {
            "enable": dino_enable,
            "grid_hw": [24, 20],
            "dim": DIM,
            "teacher_dim": FEAT,
            "teacher_layers": [1, 2, 3],
            "readout_layers": [1, 2, 3],
        },
    }
    if flow_enable:
        cfg["flow_group"] = {
            "enable": True,
            "grid_hw": [24, 20],
            "dim": DIM,
            "horizons": [2, 4, 6, 8],
            "readout_layers": [1, 2, 3],
        }
    cfg.update(extra or {})
    arch = _ArchWithBackbone(cfg=cfg)
    arch._device = torch.device("cpu")
    arch._dtype = torch.float32
    arch.init_training_schedulers(1000)
    return arch


class _StubDinoTeacher:
    """Teacher stub: deterministic features, one tensor per tap."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self.calls = 0

    def __call__(self, pixels: torch.Tensor):
        self.calls += 1
        batch = pixels.shape[0]
        base = torch.arange(TOKENS).float().view(1, TOKENS, 1) / TOKENS
        feats = base.expand(batch, TOKENS, FEAT) * self.scale
        return [feats.clone() for _ in range(3)]


def _inputs() -> dict:
    inputs = _make_fake_loss_inputs(B=1, action_dim=ACTION_DIM, T_action=T_ACTION, video_dim=DIM)
    inputs["context"] = torch.randn(1, 4, DIM)
    inputs["input_latents"] = torch.randn(1, 16, 3, 8, 8)
    inputs["first_frame_latents"] = torch.randn(1, 16, 1, 8, 8)
    inputs["dino_group_pixels"] = torch.rand(1, 3, H, W) * 255.0
    return inputs


def _install_stub(arch, teacher=None) -> _StubDinoTeacher:
    teacher = teacher or _StubDinoTeacher()
    arch.ensure_dino_group_teacher = lambda: teacher  # type: ignore[method-assign]
    return teacher


def test_arm_is_built_from_config() -> None:
    arch = _arch()
    assert arch.dino_group_spec is not None
    assert arch.dino_group_stream is not None
    assert sum(p.numel() for p in arch.dino_group_stream.parameters()) > 0


def test_disabled_arm_adds_no_parameters() -> None:
    arch = _arch(dino_enable=False)
    assert arch.dino_group_spec is None
    assert arch.dino_group_stream is None


def test_dino_and_flow_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        _arch(dino_enable=True, flow_enable=True)


def test_compute_loss_produces_dino_terms() -> None:
    arch = _arch()
    _install_stub(arch)
    result = arch.compute_loss(
        actions=torch.randn(1, T_ACTION, ACTION_DIM),
        lambda_video=0.0,
        lambda_action=1.0,
        lambda_3d=0.0,
        lambda_flow=0.0,
        lambda_dino=0.1,
        **_inputs(),
    )
    assert "loss_dino" in result
    assert torch.isfinite(result["loss"])
    assert torch.isfinite(result["loss_dino"])
    assert float(result["loss_video"]) == 0.0
    for key in ("dino_feat_std", "dino_pred_std", "dino_collapse_ratio", "dino_cos"):
        assert key in result, f"missing diagnostic {key}"


def test_video_stream_is_contracted_in_dino_mode() -> None:
    arch = _arch()
    _install_stub(arch)
    arch.compute_loss(
        actions=torch.randn(1, T_ACTION, ACTION_DIM),
        lambda_video=0.0,
        lambda_action=1.0,
        lambda_dino=0.1,
        **_inputs(),
    )
    assert arch.video_backbone.last_latents_shape[2] == 1


def test_zero_lambda_never_touches_the_teacher() -> None:
    arch = _arch()
    teacher = _install_stub(arch)
    arch.compute_loss(
        actions=torch.randn(1, T_ACTION, ACTION_DIM),
        lambda_video=1.0,
        lambda_action=1.0,
        lambda_dino=0.0,
        **_inputs(),
    )
    assert teacher.calls == 0


def test_missing_pixels_key_fails_loudly() -> None:
    arch = _arch()
    _install_stub(arch)
    inputs = _inputs()
    inputs.pop("dino_group_pixels")
    with pytest.raises(KeyError, match="dino_group_pixels"):
        arch.compute_loss(
            actions=torch.randn(1, T_ACTION, ACTION_DIM),
            lambda_video=0.0,
            lambda_action=1.0,
            lambda_dino=0.1,
            **inputs,
        )


def test_predictions_are_not_left_over_between_forwards() -> None:
    """Each forward must clear the readout slot, else a failed step silently
    reuses the previous step's graph."""
    arch = _arch()
    _install_stub(arch)
    kwargs = dict(
        latents=torch.randn(1, 16, 3, 8, 8),
        first_frame_latents=torch.randn(1, 16, 1, 8, 8),
        timestep=torch.full((1,), 0.4),
        context=torch.randn(1, 4, DIM),
    )
    arch(torch.randn(1, T_ACTION, ACTION_DIM), torch.zeros(1), **kwargs)
    assert arch.dino_group_predictions is not None
    # A video-only forward (no actions) returns early and must still clear it.
    arch(None, None, **kwargs)
    assert arch.dino_group_predictions is None
