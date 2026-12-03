"""T6: depth-group first-frame conditioning + inference-path plumbing (R2).

R2 says the official ``lambda_video=0`` switch must never be used as an
"off the video stream" signal. The depth-group arm instead *contracts* the
video stream itself, before the trunk:

* training: ``latents[:, :, 0:1]`` only -> 120 video tokens instead of 1080,
  and the weight-zero video loss term is skipped rather than computed against
  a 9-frame target that no longer exists;
* inference: the video branch carries only the clean first frame at
  timestep 0, while the 3D block rides the same schedule as the actions.

Everything here is gated on ``depth_group.enable``, so the disabled path
keeps the official behaviour bit-for-bit (R1 / V1).
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from openwam.model.architectures.dual_system.depth_group import DepthGroupSpec
from tests.test_depth_group_runtime import (
    _DepthGroupMockBackbone,
    _build_depth_group_arch,
)
from tests.test_openwam_trainer import _make_fake_loss_inputs

DIM = 64
NUM_QUERY = 480
ACTION_DIM = 7
T_ACTION = 5


class _RecordingBackbone(_DepthGroupMockBackbone):
    """Mock trunk that records the latents / timestep it was prepared with."""

    def prepare(self, **inputs):
        self.last_latents_shape = tuple(inputs["latents"].shape)
        self.last_num_clean_prefix = inputs.get("num_clean_prefix_frames")
        return super().prepare(**inputs)


def _arch(cfg_extra=None, *, backbone_cls=_RecordingBackbone):
    from openwam.model.architectures.dual_system.joint_self_attn import (
        DualSystemSelfAttnArchitecture,
    )

    class _ArchWithBackbone(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = backbone_cls(dim=DIM, num_layers=4, num_heads=4)

    cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": ACTION_DIM,
        "bridge_interval": 1,
        "dim": DIM,
        "ffn_dim": 4 * DIM,
        "num_heads": 4,
        "text_dim": DIM,
        "depth_group": {"enable": True, "grid_hw": [24, 20], "dim": DIM, "teacher_dim": 16},
    }
    cfg.update(cfg_extra or {})
    arch = _ArchWithBackbone(cfg=cfg)
    arch._device = torch.device("cpu")
    arch._dtype = torch.float32
    return arch


def _inputs(*, frames: int = 3, with_first_frame: bool = True) -> dict:
    inputs = _make_fake_loss_inputs(B=1, action_dim=ACTION_DIM, T_action=T_ACTION, video_dim=DIM)
    inputs["context"] = torch.randn(1, 4, DIM)
    inputs["input_latents"] = torch.randn(1, 16, frames, 8, 8)
    if with_first_frame:
        inputs["first_frame_latents"] = torch.randn(1, 16, 1, 8, 8)
    return inputs


# ---------------------------------------------------------------------------
# Training-side contraction
# ---------------------------------------------------------------------------


def test_video_stream_is_contracted_to_the_first_frame() -> None:
    """The trunk must see 1 latent frame (120 tokens), not the full window."""
    arch = _arch()
    latents = torch.randn(1, 16, 3, 8, 8)
    first_frame = torch.randn(1, 16, 1, 8, 8)
    arch(
        torch.randn(1, T_ACTION, ACTION_DIM),
        torch.zeros(1),
        latents=latents,
        first_frame_latents=first_frame,
        timestep=torch.full((1,), 0.4),
        context=torch.randn(1, 4, DIM),
    )
    assert arch.video_backbone.last_latents_shape[2] == 1  # F == 1
    # The clean reference survived the cut.
    torch.testing.assert_close(
        arch.video_backbone.last_latents_shape, (1, 16, 1, 8, 8), msg=lambda m: m
    )


def test_clean_prefix_machinery_is_dropped_in_depth_group_mode() -> None:
    """A 1-frame stream makes clean-prefix zeroing meaningless — it would zero
    out every token's modulation."""
    arch = _arch()
    arch(
        torch.randn(1, T_ACTION, ACTION_DIM),
        torch.zeros(1),
        latents=torch.randn(1, 16, 3, 8, 8),
        num_clean_prefix_frames=2,
        zero_clean_prefix_t_mod=True,
        timestep=torch.full((1,), 0.4),
        context=torch.randn(1, 4, DIM),
    )
    assert arch.video_backbone.last_num_clean_prefix is None


def test_disabled_path_does_not_contract_the_video_stream() -> None:
    """R1: with the arm disabled the full window still reaches the trunk."""
    arch = _arch(cfg_extra={"depth_group": {"enable": False}})
    arch(
        torch.randn(1, T_ACTION, ACTION_DIM),
        torch.zeros(1),
        latents=torch.randn(1, 16, 3, 8, 8),
        timestep=torch.full((1,), 0.4),
        context=torch.randn(1, 4, DIM),
    )
    assert arch.video_backbone.last_latents_shape[2] == 3  # untouched


def test_contraction_rejects_non_5d_latents() -> None:
    arch = _arch()
    with pytest.raises(ValueError, match="5D latents"):
        arch(
            torch.randn(1, T_ACTION, ACTION_DIM),
            torch.zeros(1),
            latents=torch.randn(1, 16),
            timestep=torch.zeros(1),
            context=torch.randn(1, 4, DIM),
        )


# ---------------------------------------------------------------------------
# compute_loss: the weight-zero video term is skipped, not computed
# ---------------------------------------------------------------------------


def test_lambda_video_zero_skips_the_video_loss_computation() -> None:
    """With the stream contracted there is no 9-frame target to match."""
    arch = _arch()
    arch.init_training_schedulers(1000)
    inputs = _inputs()
    inputs["depth_group_pixels"] = torch.rand(1, 1, 3, 384, 320) * 255.0

    calls = {"n": 0}
    original = arch._compute_video_loss

    def _counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    arch._compute_video_loss = _counting
    out = arch.compute_loss(
        actions=torch.randn(1, T_ACTION, ACTION_DIM),
        lambda_video=0.0,
        lambda_action=1.0,
        lambda_3d=0.0,
        **inputs,
    )
    assert calls["n"] == 0, "contracted video stream must not compute a video loss"
    assert out["loss_video"].item() == 0.0
    assert out["loss_action"].item() > 0


def test_lambda_video_nonzero_still_computes_the_video_loss() -> None:
    """λv>0 (the control arm) must keep the official behaviour untouched."""
    arch = _arch()
    arch.init_training_schedulers(1000)
    inputs = _inputs()
    inputs["depth_group_pixels"] = torch.rand(1, 1, 3, 384, 320) * 255.0

    calls = {"n": 0}
    original = arch._compute_video_loss

    def _counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    arch._compute_video_loss = _counting
    arch.compute_loss(
        actions=torch.randn(1, T_ACTION, ACTION_DIM),
        lambda_video=1.0,
        lambda_action=1.0,
        lambda_3d=0.0,
        **inputs,
    )
    assert calls["n"] == 1


def test_lambda_video_zero_with_arm_disabled_keeps_official_arithmetic() -> None:
    """R1: disabled + λv=0 still goes through the official ``0 * loss`` path."""
    arch = _arch(cfg_extra={"depth_group": {"enable": False}})
    arch.init_training_schedulers(1000)
    calls = {"n": 0}
    original = arch._compute_video_loss

    def _counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    arch._compute_video_loss = _counting
    out = arch.compute_loss(
        actions=torch.randn(1, T_ACTION, ACTION_DIM),
        lambda_video=0.0,
        lambda_action=1.0,
        **_inputs(),
    )
    assert calls["n"] == 1
    assert out["loss_video"].item() == 0.0


# ---------------------------------------------------------------------------
# Inference-path plumbing
# ---------------------------------------------------------------------------


def test_inference_forward_contracts_to_the_clean_first_frame() -> None:
    """The inference path must also see a 1-frame video stream at t=0."""
    arch = _arch()
    arch.eval()
    with torch.no_grad():
        arch(
            torch.randn(1, T_ACTION, ACTION_DIM),
            torch.zeros(1),
            latents=torch.randn(1, 16, 3, 8, 8),
            timestep=torch.zeros(1),
            context=torch.randn(1, 4, DIM),
        )
    assert arch.video_backbone.last_latents_shape[2] == 1
    assert arch.video_backbone.last_timestep is not None
    assert torch.all(arch.video_backbone.last_timestep == 0)


def test_depth_group_forward_reports_video_and_3d_token_counts() -> None:
    """Sanity: the joint layout is [video first | 3D | action] (R-P1)."""
    arch = _arch()
    # 1 latent frame at patch (1,2,2) on a 3x2 mock grid -> 6 tokens.
    # The mock's grid comes from the latent shape (f, h, w).
    vstate = arch.video_backbone.prepare(
        latents=torch.randn(1, 16, 1, 3, 2), timestep=torch.zeros(1), context=torch.randn(1, 4, DIM)
    )
    assert vstate.hidden_states.shape[1] == 6

    tokens = torch.randn(1, NUM_QUERY, DIM)
    from openwam.model.architectures.dual_system.depth_group import inject_depth_group_tokens

    vstate = inject_depth_group_tokens(vstate, tokens, timestep=torch.zeros(1))
    assert vstate.hidden_states.shape[1] == 6 + NUM_QUERY
    assert vstate.rope_freqs.shape[0] == 6 + NUM_QUERY
