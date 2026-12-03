"""T5: depth-group distillation loss + ``compute_loss`` integration (S3).

Covers:

* the ``cos + LN-MSE`` loss itself (weights, averaging, scale invariance),
* ``depth_group_pixels`` extraction from the dataloader's L-shaped frames,
* ``lambda_3d == 0`` leaving the official loss dict byte-for-byte untouched
  (R1) and ``lambda_3d > 0`` adding ``loss_3d`` / ``loss_3d_q{layer}``,
* the fail-fast contract when ``depth_group_pixels`` is missing,
* S3 gradient routing: readout heads ✓, query embedding ✓, slot PE ✓,
  frozen VAE ✗.

The real DA3-LARGE checkpoint is never loaded here — a stub distiller stands
in for the frozen teacher so the test stays a CPU unit test.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from openwam.model.architectures.base import BaseWAMArchitecture
from openwam.model.architectures.dual_system.depth_group_loss import (
    cosine_distance,
    depth_group_distill_loss,
    layer_norm_mse,
)
from tests.test_depth_group_runtime import _build_depth_group_arch
from tests.test_openwam_trainer import _make_fake_loss_inputs

NUM_QUERY = 480
DIM = 64
TEACHER_DIM = 16
ACTION_DIM = 7
T_ACTION = 5


# ---------------------------------------------------------------------------
# Stub teacher
# ---------------------------------------------------------------------------


class _StubDistiller(nn.Module):
    """Stand-in for the frozen DA3 teacher (no 1.6 GB checkpoint needed)."""

    def __init__(self, num_layers: int = 2, num_query: int = NUM_QUERY, dim: int = TEACHER_DIM) -> None:
        super().__init__()
        self._num_layers = num_layers
        self._num_query = num_query
        self._dim = dim

    @property
    def num_query_tokens(self) -> int:
        return self._num_query

    @property
    def feature_dim(self) -> int:
        return self._dim

    @torch.inference_mode()
    def forward(self, pixels: Tensor) -> list[Tensor]:
        generator = torch.Generator().manual_seed(20261022)
        return [
            torch.randn(pixels.shape[0], self._num_query, self._dim, generator=generator)
            for _ in range(self._num_layers)
        ]


def _arch_with_stub_teacher(cfg_extra=None):
    arch = _build_depth_group_arch(dim=DIM, cfg_extra=cfg_extra)
    arch.init_training_schedulers(1000)
    arch.ensure_depth_group_teacher = lambda: _StubDistiller()
    return arch


def _loss_inputs(*, with_pixels: bool = True) -> dict:
    inputs = _make_fake_loss_inputs(B=1, action_dim=ACTION_DIM, T_action=T_ACTION, video_dim=DIM)
    # ActionDiT's joint_self_attn variant requires a raw text context.
    inputs["context"] = torch.randn(1, 4, DIM)
    if with_pixels:
        inputs["depth_group_pixels"] = torch.rand(1, 1, 3, 384, 320) * 255.0
    return inputs


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------


def test_loss_is_zero_for_identical_features() -> None:
    feature = torch.randn(2, NUM_QUERY, TEACHER_DIM)
    total, per_layer = depth_group_distill_loss([feature], [feature])
    assert torch.allclose(total, torch.zeros(()), atol=1e-6)
    assert len(per_layer) == 1


def test_cosine_distance_ignores_positive_scale() -> None:
    feature = torch.randn(2, NUM_QUERY, TEACHER_DIM)
    assert torch.allclose(cosine_distance(feature, 7.0 * feature), torch.zeros(()), atol=1e-6)
    assert cosine_distance(feature, -feature).item() > 1.9  # 1 - (-1) == 2


def test_ln_mse_ignores_scale_and_bias() -> None:
    feature = torch.randn(2, NUM_QUERY, TEACHER_DIM)
    assert torch.allclose(layer_norm_mse(feature, 7.0 * feature + 3.0), torch.zeros(()), atol=1e-5)


def test_layer_weights_scale_the_term() -> None:
    pred, target = torch.randn(2, NUM_QUERY, TEACHER_DIM), torch.randn(2, NUM_QUERY, TEACHER_DIM)
    plain, _ = depth_group_distill_loss([pred], [target])
    weighted16, _ = depth_group_distill_loss([pred], [target], layer_weights=(1.6,))
    assert torch.allclose(weighted16, 1.6 * plain, atol=1e-6)


def test_loss_averages_over_readout_layers() -> None:
    pred = torch.randn(2, NUM_QUERY, TEACHER_DIM)
    target = torch.randn(2, NUM_QUERY, TEACHER_DIM)
    single, _ = depth_group_distill_loss([pred], [target])
    # Two identical layer pairs must average back to the single-layer value.
    doubled, per_layer = depth_group_distill_loss([pred, pred], [target, target])
    assert len(per_layer) == 2
    assert torch.allclose(doubled, single, atol=1e-6)


def test_loss_rejects_mismatched_pairs() -> None:
    pred = torch.randn(2, NUM_QUERY, TEACHER_DIM)
    with pytest.raises(ValueError, match="1 predictions but 2 targets"):
        depth_group_distill_loss([pred], [pred, pred])
    with pytest.raises(ValueError, match="does not match target shape"):
        depth_group_distill_loss([pred], [torch.randn(2, 8, TEACHER_DIM)])
    with pytest.raises(ValueError, match="layer_weights has 3 entries"):
        depth_group_distill_loss([pred], [pred], layer_weights=(1.0, 1.2, 1.4))
    with pytest.raises(ValueError, match="at least one readout layer"):
        depth_group_distill_loss([], [])


# ---------------------------------------------------------------------------
# Pixel extraction (dataloader's L-shaped last frame)
# ---------------------------------------------------------------------------


def _pil_frames(*, batch: int = 2, window: int = 4, size=(320, 384)) -> list[list]:
    """``(B, T)`` PIL frames; every non-last frame is green, the last is red."""
    green = Image.new("RGB", size, (0, 255, 0))
    red = Image.new("RGB", size, (255, 0, 0))
    return [[green] * (window - 1) + [red] for _ in range(batch)]


def test_extract_depth_group_pixels_takes_the_last_frame() -> None:
    pixels = BaseWAMArchitecture._extract_depth_group_pixels(_pil_frames())
    assert pixels.shape == (2, 1, 3, 384, 320)
    assert pixels.dtype == torch.float32
    # The last frame is the red one: R == 255, G == 0.
    torch.testing.assert_close(pixels[:, 0, 0], torch.full((2, 384, 320), 255.0))
    torch.testing.assert_close(pixels[:, 0, 1], torch.zeros(2, 384, 320))


def test_extract_depth_group_pixels_accepts_ndarray_and_tensor() -> None:
    array_frames = [[np.zeros((384, 320, 3), dtype=np.uint8)] for _ in range(2)]
    assert BaseWAMArchitecture._extract_depth_group_pixels(array_frames).shape == (2, 1, 3, 384, 320)

    tensor_frames = [[torch.zeros(3, 384, 320)] for _ in range(2)]
    assert BaseWAMArchitecture._extract_depth_group_pixels(tensor_frames).shape == (2, 1, 3, 384, 320)

    # A whole clip (T, C, H, W) collapses to its last frame too.
    clip_frames = [torch.zeros(4, 3, 384, 320)]
    assert BaseWAMArchitecture._extract_depth_group_pixels(clip_frames).shape == (1, 1, 3, 384, 320)


def test_extract_depth_group_pixels_rejects_bad_frames() -> None:
    with pytest.raises(ValueError, match="carries no video frames"):
        BaseWAMArchitecture._extract_depth_group_pixels([None])
    with pytest.raises(TypeError, match="unsupported frame type"):
        BaseWAMArchitecture._extract_depth_group_pixels([["not-a-frame"]])
    with pytest.raises(ValueError, match="3 channels"):
        BaseWAMArchitecture._extract_depth_group_pixels([[torch.zeros(1, 384, 320)]])


# ---------------------------------------------------------------------------
# compute_loss integration
# ---------------------------------------------------------------------------


def test_lambda_3d_zero_leaves_the_loss_dict_untouched() -> None:
    """R1/V1: no lambda_3d -> no teacher forward, no extra keys."""
    arch = _arch_with_stub_teacher()
    actions = torch.randn(1, T_ACTION, ACTION_DIM)
    out = arch.compute_loss(
        actions=actions, lambda_video=1.0, lambda_action=1.0, lambda_3d=0.0, **_loss_inputs()
    )
    assert set(out) == {"loss", "loss_video", "loss_action"}
    assert arch.depth_group_predictions is not None  # the 3D stream still runs


def test_lambda_3d_adds_loss_terms() -> None:
    arch = _arch_with_stub_teacher()
    actions = torch.randn(1, T_ACTION, ACTION_DIM)
    out = arch.compute_loss(
        actions=actions, lambda_video=0.0, lambda_action=1.0, lambda_3d=0.1, **_loss_inputs()
    )
    assert "loss_3d" in out
    # readout_layers = (1, 3) in the test architecture.
    assert "loss_3d_q1" in out
    assert "loss_3d_q3" in out
    assert out["loss_3d"].item() > 0
    assert torch.isfinite(out["loss"]).all()


def test_lambda_3d_requires_depth_group_pixels() -> None:
    arch = _arch_with_stub_teacher()
    actions = torch.randn(1, T_ACTION, ACTION_DIM)
    with pytest.raises(KeyError, match="depth_group_pixels"):
        arch.compute_loss(
            actions=actions, lambda_video=0.0, lambda_action=1.0, lambda_3d=0.1, **_loss_inputs(with_pixels=False)
        )


def test_3d_gradients_reach_readout_and_query_but_not_the_vae() -> None:
    """S3: readouts / query / slot-PE get gradient; the frozen VAE must not."""
    arch = _arch_with_stub_teacher()
    actions = torch.randn(1, T_ACTION, ACTION_DIM)
    out = arch.compute_loss(
        actions=actions, lambda_video=0.0, lambda_action=1.0, lambda_3d=0.1, **_loss_inputs()
    )
    out["loss"].backward()

    stream = arch.depth_group_stream
    assert stream is not None
    assert stream.query_stream.query.grad is not None
    assert stream.query_stream.query.grad.abs().sum() > 0
    assert stream.query_stream.slot_pe.grad is not None
    assert stream.query_stream.slot_pe.grad.abs().sum() > 0
    assert stream.readout.heads[0].weight.grad.abs().sum() > 0
    assert stream.readout.heads[-1].weight.grad.abs().sum() > 0

    # The VAE is frozen and sits outside the 3D path.
    vae_weight = arch.video_backbone._vae.weight
    assert vae_weight.grad is None or vae_weight.grad.abs().sum() == 0


def test_loss_terms_report_the_readout_layer_ids() -> None:
    """The per-layer ``loss_3d_q{L}`` keys come from ``spec.readout_layers``."""
    arch = _arch_with_stub_teacher()
    assert arch.depth_group_spec is not None
    # A forward is what fills the prediction slot the hook reads.
    arch.compute_loss(
        actions=torch.randn(1, T_ACTION, ACTION_DIM),
        lambda_video=0.0,
        lambda_action=1.0,
        lambda_3d=0.0,
        **_loss_inputs(),
    )
    layers = arch.depth_group_spec.readout_layers
    targets = [torch.randn(1, NUM_QUERY, TEACHER_DIM) for _ in layers]

    loss_3d, per_layer, layer_ids = arch._depth_group_loss_terms(targets, torch.device("cpu"))
    assert layer_ids == list(layers) == [1, 3]
    assert len(per_layer) == len(layers)
    assert loss_3d.item() > 0


def test_hooks_are_noops_when_the_arm_is_disabled() -> None:
    """R1: a disabled architecture contributes nothing to compute_loss."""
    arch = _build_depth_group_arch(cfg_extra={"depth_group": {"enable": False}})
    assert arch.depth_group_spec is None
    assert arch._depth_group_targets({}) is None
    assert arch._depth_group_loss_terms(None, torch.device("cpu")) is None
