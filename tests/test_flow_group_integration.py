"""Integration tests for the flow-group arm, end to end through ``compute_loss``.

Uses the same mock trunk as the depth-group tests so no Wan weights are needed.
The tracker is replaced by a stub teacher, which is exactly the right level:
what these tests pin down is the *wiring* (targets -> forward -> readout ->
loss -> result dict), not CoTracker's accuracy — that is
``scripts/flow_smoke_gate.py``'s job.
"""

from __future__ import annotations

import torch

from tests.test_depth_group_runtime import _DepthGroupMockBackbone
from tests.test_openwam_trainer import _make_fake_loss_inputs

DIM = 64
ACTION_DIM = 7
T_ACTION = 5
FRAMES = 9
H, W = 384, 320


class _RecordingBackbone(_DepthGroupMockBackbone):
    def prepare(self, **inputs):
        self.last_latents_shape = tuple(inputs["latents"].shape)
        return super().prepare(**inputs)


def _arch(*, flow_enable: bool = True, depth_enable: bool = False, extra=None):
    from openwam.model.architectures.dual_system.joint_self_attn import (
        DualSystemSelfAttnArchitecture,
    )

    class _ArchWithBackbone(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _RecordingBackbone(dim=DIM, num_layers=4, num_heads=4)

    flow_block = {"enable": flow_enable, "grid_hw": [24, 20], "dim": DIM, "horizons": [2, 4, 6, 8]}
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
        "flow_group": {**flow_block, "readout_layers": [1, 2, 3]},
    }
    if depth_enable:
        cfg["depth_group"] = {"enable": True, "grid_hw": [24, 20], "dim": DIM, "teacher_dim": 16}
    cfg.update(extra or {})
    arch = _ArchWithBackbone(cfg=cfg)
    arch._device = torch.device("cpu")
    arch._dtype = torch.float32
    arch.init_training_schedulers(1000)
    return arch


class _StubTeacher:
    """Constant-velocity tracks on the 24x20 grid; no model, no checkpoint."""

    def __init__(self, step_px: float = 8.0, num_frames: int = FRAMES):
        self.step_px = step_px
        self.num_frames = num_frames
        self.calls = 0

    def __call__(self, video: torch.Tensor):
        self.calls += 1
        batch = video.shape[0]
        tokens = 480
        base = torch.zeros(tokens, 2)
        base[:, 0] = torch.arange(tokens).float() % 20 * 16.0 + 8.0
        base[:, 1] = torch.arange(tokens).float() // 20 * 16.0 + 8.0
        tracks = torch.stack(
            [base + k * torch.tensor([self.step_px, self.step_px / 2]) for k in range(self.num_frames)]
        )  # (T, N, 2)
        tracks = tracks.unsqueeze(0).expand(batch, -1, -1, -1).contiguous()
        vis = torch.ones(batch, self.num_frames, tokens, dtype=torch.bool)
        vis[:, 5:, :] = False  # simulate occlusion at the far horizons
        return tracks.to(video.device), vis.to(video.device)


def _inputs(*, frames: int = 3) -> dict:
    inputs = _make_fake_loss_inputs(B=1, action_dim=ACTION_DIM, T_action=T_ACTION, video_dim=DIM)
    inputs["context"] = torch.randn(1, 4, DIM)
    inputs["input_latents"] = torch.randn(1, 16, frames, 8, 8)
    inputs["first_frame_latents"] = torch.randn(1, 16, 1, 8, 8)
    inputs["flow_group_frames"] = torch.rand(1, FRAMES, 3, H, W) * 255.0
    return inputs


def _install_stub(arch, teacher=None):
    teacher = teacher or _StubTeacher()
    arch.ensure_flow_group_teacher = lambda: teacher  # type: ignore[method-assign]
    return teacher


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def test_flow_arm_is_built_from_config() -> None:
    arch = _arch()
    assert arch.flow_group_spec is not None
    assert arch.flow_group_stream is not None
    assert arch.flow_group_spec.teacher_dim == 8
    assert arch.flow_group_spec.num_query_tokens == 480


def test_disabled_flow_arm_adds_no_parameters() -> None:
    enabled = _arch()
    disabled = _arch(flow_enable=False)
    assert disabled.flow_group_spec is None
    assert disabled.flow_group_stream is None
    assert sum(p.numel() for p in disabled.parameters()) < sum(p.numel() for p in enabled.parameters())


def test_both_arms_at_once_is_rejected() -> None:
    try:
        _arch(flow_enable=True, depth_enable=True)
    except ValueError:
        return
    raise AssertionError("enabling depth_group and flow_group together must raise")


def test_compute_loss_produces_flow_terms() -> None:
    arch = _arch()
    _install_stub(arch)
    inputs = _inputs()
    result = arch.compute_loss(
        actions=torch.randn(1, T_ACTION, ACTION_DIM),
        lambda_video=0.0,
        lambda_action=1.0,
        lambda_3d=0.0,
        lambda_flow=0.1,
        **inputs,
    )
    assert "loss_flow" in result
    assert torch.isfinite(result["loss"])
    assert torch.isfinite(result["loss_flow"])
    # The video term is skipped, not computed-and-zeroed.
    assert float(result["loss_video"]) == 0.0
    for key in ("flow_epe", "flow_zero_baseline", "flow_ratio", "flow_visible_ratio"):
        assert key in result, f"missing diagnostic {key}"


def test_video_stream_is_contracted_in_flow_mode() -> None:
    arch = _arch()
    _install_stub(arch)
    arch(
        torch.randn(1, T_ACTION, ACTION_DIM),
        torch.zeros(1),
        latents=torch.randn(1, 16, 3, 8, 8),
        first_frame_latents=torch.randn(1, 16, 1, 8, 8),
        timestep=torch.full((1,), 0.4),
        context=torch.randn(1, 4, DIM),
    )
    assert arch.video_backbone.last_latents_shape[2] == 1


def test_zero_lambda_flow_never_touches_the_teacher() -> None:
    arch = _arch()
    teacher = _install_stub(arch)
    arch.compute_loss(
        actions=torch.randn(1, T_ACTION, ACTION_DIM),
        lambda_video=0.0,
        lambda_action=1.0,
        lambda_3d=0.0,
        lambda_flow=0.0,
        **_inputs(),
    )
    assert teacher.calls == 0


def test_missing_frames_key_fails_loudly() -> None:
    arch = _arch()
    _install_stub(arch)
    inputs = _inputs()
    inputs.pop("flow_group_frames")
    try:
        arch.compute_loss(
            actions=torch.randn(1, T_ACTION, ACTION_DIM),
            lambda_video=0.0,
            lambda_action=1.0,
            lambda_3d=0.0,
            lambda_flow=0.1,
            **inputs,
        )
    except KeyError:
        return
    raise AssertionError("lambda_flow != 0 without flow_group_frames must raise KeyError")


def test_flow_predictions_are_not_left_over_between_forwards() -> None:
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
    assert arch.flow_group_predictions is not None
    # A video-only forward (no actions) returns early and must still clear it.
    arch(None, None, **kwargs)
    assert arch.flow_group_predictions is None
