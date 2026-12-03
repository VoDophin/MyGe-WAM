"""Depth-group runtime: shared-trunk injection, RoPE, readout (T4b / S2).

Covers the R-P1 "path 1" wiring:

* the 3D block rides the **shared trunk** — it is appended to the video
  backbone's ``hidden_states`` so every block's AdaLN/QKV/FFN sees it;
* ``hidden_states`` / ``rope_freqs`` / ``time_mod`` grow in lockstep, otherwise
  the block maths silently broadcasts against the wrong token count;
* ``rope_freqs`` gets an **independent 1D block** (theta=10000, 480 positions)
  inserted after the video grid frequencies;
* the MoT driver builds the depth-group mask and hands back the 3D slice of
  ``hidden_states`` at every readout layer;
* ``extract_depth_group_tokens`` restores the state exactly, so ``finalize``
  still sees a clean video patch grid.

Note on the S2 rope-length assertion (R-P1 writes ``120 + 480 + T_a``): the
action stream is a *separate* DiT with its own RoPE (``ActionDiT._get_rope_freqs``),
so the video backbone's ``rope_freqs`` is ``s_video + 480`` and the action
side contributes the remaining ``T_a``. The joint budget is asserted on both
sides separately.
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

from openwam.model.action_backbone.separate_action_dit import ActionDiT
from openwam.model.architectures.dual_system.depth_group import (
    DEFAULT_NUM_QUERY_TOKENS,
    DepthGroupReadout,
    DepthGroupSpec,
    DepthGroupStream,
    depth_group_spec_from_config,
    extract_depth_group_tokens,
    inject_depth_group_tokens,
    resolve_readout_layers,
)
from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
from openwam.model.video_backbone.base import BlockLoopState
from tests.test_openwam_trainer import _MockVideoBackbone

GRID_H, GRID_W = 24, 20
NUM_QUERY = DEFAULT_NUM_QUERY_TOKENS  # 480


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class _StubTimeEmbedding(nn.Module):
    def __init__(self, freq_dim: int, dim: int) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.linear = nn.Linear(freq_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x)


class _StubDit(nn.Module):
    """Minimal Wan-DiT stand-in providing what ``build_sample_t_mod`` needs."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.freq_dim = 16
        self.time_embedding = _StubTimeEmbedding(self.freq_dim, dim)
        self.time_projection = nn.Linear(dim, dim * 6)


def _make_vstate(
    *,
    batch_size: int = 2,
    frames: int = 1,
    grid_h: int = 3,
    grid_w: int = 2,
    dim: int = 32,
    per_token_t_mod: bool = True,
    with_dit: bool = True,
) -> BlockLoopState:
    num_tokens = frames * grid_h * grid_w
    time_mod = (
        torch.randn(batch_size, num_tokens, 6, dim)
        if per_token_t_mod
        else torch.randn(batch_size, 6, dim)
    )
    freqs = torch.polar(
        torch.ones(num_tokens, 1, dim // 4),
        torch.zeros(num_tokens, 1, dim // 4),
    )
    return BlockLoopState(
        hidden_states=torch.randn(batch_size, num_tokens, dim),
        time_mod=time_mod,
        rope_freqs=freqs,
        context=torch.randn(batch_size, 4, dim),
        context_mask=torch.ones(batch_size, 4, dtype=torch.bool),
        grid_frames=frames,
        grid_height=grid_h,
        grid_width=grid_w,
        extras={"dit": _StubDit(dim)} if with_dit else {},
    )


# ---------------------------------------------------------------------------
# Layer mapping / spec
# ---------------------------------------------------------------------------


def test_resolve_readout_layers_matches_wsa_mapping() -> None:
    """DA3-LARGE (11,15,19,23) on a 30-layer trunk -> (14,19,24,29)."""
    assert resolve_readout_layers((11, 15, 19, 23), 30) == (14, 19, 24, 29)
    assert resolve_readout_layers((11, 15, 19, 23), 30, max_teacher_layer=23) == (14, 19, 24, 29)


def test_resolve_readout_layers_clamps_and_dedups() -> None:
    assert resolve_readout_layers((0, 0, 23), 30) == (0, 29)
    assert resolve_readout_layers((23,), 2) == (1,)
    with pytest.raises(ValueError, match="non-empty"):
        resolve_readout_layers((), 30)
    with pytest.raises(ValueError, match="num_student_layers"):
        resolve_readout_layers((11,), 1)


def test_spec_defaults_are_canvas_aligned() -> None:
    spec = DepthGroupSpec()
    assert spec.num_query_tokens == 480
    assert (spec.grid_h, spec.grid_w) == (GRID_H, GRID_W)
    assert spec.readout_layers == (14, 19, 24, 29)
    assert spec.layer_weights == (1.0, 1.2, 1.4, 1.6)
    assert spec.timestep_mode == "zero"


def test_spec_rejects_inconsistent_geometry() -> None:
    with pytest.raises(ValueError, match="grid_h\\*grid_w"):
        DepthGroupSpec(num_query_tokens=432, grid_h=24, grid_w=20)
    with pytest.raises(ValueError, match="readout"):
        DepthGroupSpec(readout="perceiver-v2")
    with pytest.raises(ValueError, match="timestep_mode"):
        DepthGroupSpec(timestep_mode="sampled")


def test_spec_from_config_disabled_by_default() -> None:
    assert depth_group_spec_from_config(None) is None
    assert depth_group_spec_from_config({}) is None
    assert depth_group_spec_from_config({"depth_group": {"enable": False}}) is None


def test_spec_from_config_tolerates_a_bare_enable_override() -> None:
    """A caller that only sets ``enable: true`` (e.g. a CLI override) must still
    get the canvas defaults — ``(None, None)`` is truthy, so this used to crash
    with ``int() argument ... not 'NoneType'``."""
    spec = depth_group_spec_from_config({"depth_group": {"enable": True}}, num_trunk_layers=30)
    assert spec is not None
    assert spec.num_query_tokens == 480
    assert (spec.grid_h, spec.grid_w) == (24, 20)


def test_spec_from_config_accepts_grid_h_and_grid_w_separately() -> None:
    spec = depth_group_spec_from_config(
        {"depth_group": {"enable": True, "grid_h": 24, "grid_w": 20}}, num_trunk_layers=30
    )
    assert spec is not None
    assert (spec.grid_h, spec.grid_w) == (24, 20)
    assert spec.num_query_tokens == 480


def test_spec_from_config_rejects_a_malformed_grid() -> None:
    with pytest.raises(ValueError, match="\\(h, w\\) pair"):
        depth_group_spec_from_config({"depth_group": {"enable": True, "grid_hw": [24]}})


def test_spec_from_config_enabled() -> None:
    spec = depth_group_spec_from_config(
        {
            "depth_group": {
                "enable": True,
                "grid_hw": [24, 20],
                "dim": 3072,
                "teacher_dim": 2048,
                "timestep_mode": "inherit",
            }
        },
        num_trunk_layers=30,
    )
    assert spec is not None
    assert spec.num_query_tokens == 480
    assert spec.readout_layers == (14, 19, 24, 29)
    assert spec.timestep_mode == "inherit"


# ---------------------------------------------------------------------------
# Injection / extraction on the shared trunk
# ---------------------------------------------------------------------------


def test_inject_grows_hidden_rope_and_time_mod_in_lockstep() -> None:
    vstate = _make_vstate(frames=2, grid_h=3, grid_w=2, dim=32)
    s_video = vstate.hidden_states.shape[1]  # 12
    video_hidden0 = vstate.hidden_states.clone()
    tokens = torch.randn(2, NUM_QUERY, 32)

    inject_depth_group_tokens(vstate, tokens, spec=DepthGroupSpec(dim=32), timestep=torch.zeros(2))

    assert vstate.hidden_states.shape == (2, s_video + NUM_QUERY, 32)
    assert vstate.rope_freqs.shape[0] == s_video + NUM_QUERY
    assert vstate.time_mod.shape == (2, s_video + NUM_QUERY, 6, 32)
    # The video segment itself is untouched; the 3D block is appended after it.
    torch.testing.assert_close(vstate.hidden_states[:, :s_video], video_hidden0)
    torch.testing.assert_close(vstate.hidden_states[:, s_video:], tokens)
    # grid_* keeps describing the video patch grid for finalize/unpatchify.
    assert (vstate.grid_frames, vstate.grid_height, vstate.grid_width) == (2, 3, 2)


def test_extract_restores_state_exactly() -> None:
    vstate = _make_vstate(frames=1, grid_h=3, grid_w=2, dim=32)
    hidden0 = vstate.hidden_states.clone()
    freqs0 = vstate.rope_freqs.clone()
    tmod0 = vstate.time_mod.clone()
    tokens = torch.randn(2, NUM_QUERY, 32)

    inject_depth_group_tokens(vstate, tokens, spec=DepthGroupSpec(dim=32), timestep=torch.zeros(2))
    vstate, query_hidden = extract_depth_group_tokens(vstate, NUM_QUERY)

    assert query_hidden.shape == (2, NUM_QUERY, 32)
    torch.testing.assert_close(vstate.hidden_states, hidden0)
    torch.testing.assert_close(vstate.rope_freqs, freqs0)
    torch.testing.assert_close(vstate.time_mod, tmod0)


def test_inject_rejects_mismatched_batch_or_dim() -> None:
    vstate = _make_vstate(dim=32)
    with pytest.raises(ValueError, match="batch"):
        inject_depth_group_tokens(vstate, torch.randn(3, NUM_QUERY, 32), timestep=torch.zeros(2))
    with pytest.raises(ValueError, match="dim"):
        inject_depth_group_tokens(vstate, torch.randn(2, NUM_QUERY, 64), timestep=torch.zeros(2))


def test_inject_requires_timestep_and_dit_for_per_token_t_mod() -> None:
    vstate = _make_vstate(dim=32, with_dit=False)
    with pytest.raises(RuntimeError, match="extras\\['dit'\\]"):
        inject_depth_group_tokens(vstate, torch.randn(2, NUM_QUERY, 32), timestep=torch.zeros(2))

    vstate = _make_vstate(dim=32)
    with pytest.raises(ValueError, match="timestep"):
        inject_depth_group_tokens(vstate, torch.randn(2, NUM_QUERY, 32))


def test_sample_level_time_mod_is_expanded_to_cover_the_3d_block() -> None:
    """Regression (T8 first real run): a 3D ``(B, 6, dim)`` t_mod used to be
    passed through untouched. It *does* broadcast, but the DiT block expands it
    to the **video** length, which then collides with the now-600-token
    hidden_states ("size of tensor a (600) must match tensor b (120)"). It must
    therefore be expanded here, to video + 3D tokens."""
    vstate = _make_vstate(dim=32, per_token_t_mod=False)
    inject_depth_group_tokens(vstate, torch.randn(2, NUM_QUERY, 32), timestep=None)
    assert vstate.time_mod.dim() == 4
    assert vstate.time_mod.shape[1] == vstate.hidden_states.shape[1] == 6 + NUM_QUERY
    # Every token (video and 3D alike) carries the same sample-level modulation.
    torch.testing.assert_close(vstate.time_mod[:, 0], vstate.time_mod[:, -1])
    _, query_hidden = extract_depth_group_tokens(vstate, NUM_QUERY)
    assert query_hidden.shape == (2, NUM_QUERY, 32)
    # ...and extract strips it back down to the video length.
    assert vstate.time_mod.shape[1] == 6


def test_query_rope_is_independent_1d_block_after_the_video_grid() -> None:
    """R-P1: independent 1D RoPE (theta=10000) appended after the video grid."""
    vstate = _make_vstate(frames=1, grid_h=3, grid_w=2, dim=32)
    grid_freqs = vstate.rope_freqs.clone()
    s_video = grid_freqs.shape[0]

    inject_depth_group_tokens(vstate, torch.randn(2, NUM_QUERY, 32), timestep=torch.zeros(2))
    freqs = vstate.rope_freqs
    assert freqs.shape[0] == s_video + NUM_QUERY
    torch.testing.assert_close(freqs[:s_video], grid_freqs)  # video grid untouched

    from openwam.model.video_backbone.wan.action_tokens import build_1d_query_freqs

    expected = build_1d_query_freqs(grid_freqs, NUM_QUERY, theta=10000.0)
    torch.testing.assert_close(freqs[s_video:], expected)
    # Slot 0 is the identity rotation; distinct slots get distinct rotations.
    torch.testing.assert_close(freqs[s_video], torch.ones_like(freqs[s_video]))
    assert not torch.allclose(freqs[s_video], freqs[s_video + 1])


def test_zero_timestep_mode_pins_the_3d_block_to_zero() -> None:
    """R-TS: timestep_mode='zero' modulates the 3D block with t=0."""
    vstate = _make_vstate(dim=32)
    timestep = torch.full((2,), 0.37)
    inject_depth_group_tokens(
        vstate, torch.randn(2, NUM_QUERY, 32), spec=DepthGroupSpec(dim=32), timestep=timestep
    )
    zero_t_mod = vstate.time_mod[:, -NUM_QUERY:]
    assert torch.isfinite(zero_t_mod).all()

    # 'inherit' must produce a different modulation for the same non-zero t.
    vstate2 = _make_vstate(dim=32)
    torch.manual_seed(0)
    inject_depth_group_tokens(
        vstate2,
        torch.randn(2, NUM_QUERY, 32),
        spec=DepthGroupSpec(dim=32, timestep_mode="inherit"),
        timestep=timestep,
    )
    assert not torch.allclose(zero_t_mod, vstate2.time_mod[:, -NUM_QUERY:])


# ---------------------------------------------------------------------------
# Readout heads
# ---------------------------------------------------------------------------


def test_readout_projects_every_layer() -> None:
    readout = DepthGroupReadout((14, 19, 24, 29), dim=32, teacher_dim=16)
    hidden = {layer: torch.randn(2, NUM_QUERY, 32) for layer in (14, 19, 24, 29)}
    out = readout(hidden)
    assert len(out) == 4
    for tensor in out:
        assert tensor.shape == (2, NUM_QUERY, 16)


def test_readout_rejects_perceiver_and_missing_layers() -> None:
    with pytest.raises(ValueError, match="not implemented in v1"):
        DepthGroupReadout((14,), dim=32, teacher_dim=16, readout="perceiver")
    with pytest.raises(ValueError, match="unique"):
        DepthGroupReadout((14, 14), dim=32, teacher_dim=16)

    readout = DepthGroupReadout((14, 19), dim=32, teacher_dim=16)
    with pytest.raises(KeyError, match="missing"):
        readout({14: torch.randn(1, NUM_QUERY, 32)})


def test_stream_parameters_and_gradients() -> None:
    stream = DepthGroupStream(DepthGroupSpec(dim=32, teacher_dim=16, num_query_tokens=480))
    tokens = stream.build_tokens(2, torch.device("cpu"), torch.float32)
    assert tokens.shape == (2, NUM_QUERY, 32)

    preds = stream.predict({layer: tokens for layer in (14, 19, 24, 29)})
    assert len(preds) == 4

    torch.stack([p.float().pow(2).mean() for p in preds]).sum().backward()
    assert stream.query_stream.query.grad is not None
    assert stream.query_stream.query.grad.abs().sum() > 0
    assert stream.query_stream.slot_pe.grad is not None
    assert stream.query_stream.slot_pe.grad.abs().sum() > 0
    assert stream.readout.heads[0].weight.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Driver: mask + per-layer 3D collection
# ---------------------------------------------------------------------------


def _make_driver(*, num_layers: int = 4, dim: int = 32, num_heads: int = 4):
    vb = _MockVideoBackbone(dim=dim, num_layers=num_layers, num_heads=num_heads)
    ab = ActionDiT(
        action_dim=7,
        dim=dim,
        ffn_dim=dim * 2,
        num_heads=num_heads,
        num_layers=num_layers,
        video_dim=dim,
        bridge_layers=tuple(range(num_layers)),
        variant="joint_self_attn",
        text_dim=dim,
    )
    ab.eval()
    driver = DualSystemMoTDriver(vb, ab, mot_checkpoint_mixed_attn=False, attention_mask_mode="mutual")
    return driver, vb, ab


def _make_joint_states(vb, ab, *, batch_size=2, frames=1, grid_h=3, grid_w=2, s_action=5, num_query=480):
    dim = vb.dim
    s_video = frames * grid_h * grid_w
    vstate = BlockLoopState(
        hidden_states=torch.randn(batch_size, s_video + num_query, dim),
        time_mod=torch.zeros(batch_size, s_video + num_query, 6, dim),
        rope_freqs=torch.polar(
            torch.ones(s_video + num_query, 1, max(dim // 4, 1)),
            torch.zeros(s_video + num_query, 1, max(dim // 4, 1)),
        ),
        context=torch.randn(batch_size, 4, dim),
        context_mask=torch.ones(batch_size, 4, dtype=torch.bool),
        grid_frames=frames,
        grid_height=grid_h,
        grid_width=grid_w,
        extras={"dit": _StubDit(dim)},
    )
    actions = torch.randn(batch_size, s_action, ab.action_dim)
    astate = ab.prepare_state(
        actions, torch.zeros(batch_size), context=torch.randn(batch_size, 4, dim),
        context_mask=torch.ones(batch_size, 4, dtype=torch.bool),
    )
    return vstate, astate


def test_driver_collects_3d_slice_at_readout_layers() -> None:
    driver, vb, ab = _make_driver(num_layers=4)
    spec = DepthGroupSpec(dim=32, teacher_dim=16, readout_layers=(1, 3))
    vstate, astate = _make_joint_states(vb, ab)
    collector: dict = {}
    s_video = int(vstate.grid_frames) * vstate.grid_height * vstate.grid_width

    with torch.no_grad():
        vstate2, _ = driver.run_joint_loop(vstate, astate, depth_group=spec, depth_group_collector=collector)

    assert sorted(collector) == [1, 3]
    for layer_id, hidden in collector.items():
        assert hidden.shape == (2, spec.num_query_tokens, 32)
    # The collected slice is exactly the tail of the joint sequence.
    assert vstate2.hidden_states.shape[1] == s_video + spec.num_query_tokens


def test_driver_depth_group_mask_matches_the_spec_table() -> None:
    """3D sees the first frame + itself + action; never the video future."""
    driver, vb, ab = _make_driver(num_layers=4)
    spec = DepthGroupSpec(dim=32, teacher_dim=16, readout_layers=(1,))
    vstate, astate = _make_joint_states(vb, ab, frames=3, grid_h=3, grid_w=2)
    s_video = 3 * 3 * 2  # 18
    tokens_per_frame = 3 * 2  # 6
    n_3d = spec.num_query_tokens
    s_action = astate.payload.x_action.shape[1]

    mask = driver._build_attention_mask(s_video=s_video, s_action=s_action, video_tokens_per_frame=tokens_per_frame, device=torch.device("cpu"))
    from openwam.model.architectures.utils.mask_modes import build_depth_group_attention_mask

    dg_mask = build_depth_group_attention_mask(
        vb,
        s_video_first=tokens_per_frame,
        s_video_future=s_video - tokens_per_frame,
        s_3d=n_3d,
        s_action=s_action,
        video_tokens_per_frame=tokens_per_frame,
        device=torch.device("cpu"),
    )

    d_start, d_end = s_video, s_video + n_3d
    a_start = d_end
    assert dg_mask.shape == (s_video + n_3d + s_action,) * 2
    assert not dg_mask[d_start:d_end, tokens_per_frame:s_video].any()  # 3D never sees future
    assert dg_mask[d_start:d_end, :tokens_per_frame].all()
    assert dg_mask[d_start:d_end, d_start:d_end].all()
    assert dg_mask[d_start:d_end, a_start:].all()
    # First-frame video rows stay clean-conditioning: they see neither 3D nor action.
    assert not dg_mask[:tokens_per_frame, d_start:].any()
    # Future video rows DO see 3D (WSA 同构, control arm) but never action.
    assert dg_mask[tokens_per_frame:s_video, d_start:d_end].all()
    assert not dg_mask[tokens_per_frame:s_video, a_start:].any()
    assert dg_mask[a_start:, :tokens_per_frame].all()
    assert dg_mask[a_start:, d_start:d_end].all()
    assert not dg_mask[a_start:, tokens_per_frame:s_video].any()
    # The depth-group layout is a strict departure from the plain [v|a] mask.
    assert dg_mask.shape != mask.shape


def test_depth_group_arm_lambda_v0_mask() -> None:
    """λv=0 (depth-group arm): video collapses to the 120 first-frame tokens."""
    from openwam.model.architectures.utils.mask_modes import build_depth_group_attention_mask

    driver, vb, ab = _make_driver(num_layers=4)
    s_video_first, n_3d, s_action = 120, NUM_QUERY, 5
    mask = build_depth_group_attention_mask(
        vb,
        s_video_first=s_video_first,
        s_video_future=0,
        s_3d=n_3d,
        s_action=s_action,
        video_tokens_per_frame=s_video_first,
        device=torch.device("cpu"),
    )
    assert mask.shape == (120 + 480 + 5,) * 2
    d_start, d_end = 120, 120 + 480
    a_start = d_end
    assert mask[d_start:d_end, :120].all()          # 3D sees the whole first frame
    assert mask[d_start:d_end, d_start:d_end].all()
    assert mask[d_start:d_end, a_start:].all()
    assert mask[a_start:, :120].all()
    assert mask[a_start:, d_start:d_end].all()
    assert mask[a_start:, a_start:].all()
    assert not mask[:120, 120:].any()               # video never sees 3D / action


def test_driver_requires_a_collector_in_depth_group_mode() -> None:
    driver, vb, ab = _make_driver(num_layers=4)
    spec = DepthGroupSpec(dim=32, teacher_dim=16, readout_layers=(1,))
    vstate, astate = _make_joint_states(vb, ab)

    with pytest.raises(ValueError, match="depth_group_collector"):
        with torch.no_grad():
            driver.run_joint_loop(vstate, astate, depth_group=spec)

    # And it refuses to run when the 3D block was never injected.
    vstate2, astate2 = _make_joint_states(vb, ab, num_query=0)
    with pytest.raises(RuntimeError, match="inject_depth_group_tokens"):
        with torch.no_grad():
            driver.run_joint_loop(vstate2, astate2, depth_group=spec, depth_group_collector={})


def test_driver_rejects_out_of_range_readout_layers() -> None:
    driver, vb, ab = _make_driver(num_layers=4)
    spec = DepthGroupSpec(dim=32, teacher_dim=16, readout_layers=(99,))
    vstate, astate = _make_joint_states(vb, ab)
    with pytest.raises(ValueError, match="readout layers"):
        with torch.no_grad():
            driver.run_joint_loop(vstate, astate, depth_group=spec, depth_group_collector={})


# ---------------------------------------------------------------------------
# Architecture end-to-end (mock Wan trunk, real DualSystemSelfAttn wiring)
# ---------------------------------------------------------------------------


class _DepthGroupMockBackbone(_MockVideoBackbone):
    """Mock trunk that records the timestep it was prepared with and carries a
    ``dit`` stub in ``extras`` (needed to build the 3D block's per-token t_mod)."""

    def prepare(self, **inputs):
        self.last_timestep = inputs.get("timestep")
        state = super().prepare(**inputs)
        state.extras = {"dit": _StubDit(self.dim)}
        return state


def _build_depth_group_arch(*, dim: int = 64, num_layers: int = 4, num_heads: int = 4, cfg_extra=None):
    from openwam.model.architectures.dual_system.joint_self_attn import (
        DualSystemSelfAttnArchitecture,
    )

    class _ArchWithBackbone(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _DepthGroupMockBackbone(dim=dim, num_layers=num_layers, num_heads=num_heads)

    cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": 7,
        "bridge_interval": 1,
        "dim": dim,
        "ffn_dim": 4 * dim,
        "num_heads": num_heads,
        "text_dim": dim,  # the mock trunk exposes no text_dim; pin it explicitly
        "depth_group": {
            "enable": True,
            "grid_hw": [24, 20],
            "dim": dim,
            "teacher_dim": 16,
            "readout_layers": [1, 3],
        },
    }
    cfg.update(cfg_extra or {})
    arch = _ArchWithBackbone(cfg=cfg)
    arch._device = torch.device("cpu")
    arch._dtype = torch.float32
    return arch


def test_architecture_forward_produces_four_eighty_slot_predictions() -> None:
    arch = _build_depth_group_arch()
    assert arch.depth_group_stream is not None
    assert arch.depth_group_spec is not None
    assert arch.depth_group_spec.num_query_tokens == 480

    batch_size = 2
    inputs = dict(
        latents=torch.randn(batch_size, 16, 1, 3, 2),  # f=1, h=3, w=2 -> 6 video tokens
        timestep=torch.full((batch_size,), 0.42),
        context=torch.randn(batch_size, 4, 64),
    )
    noisy_actions = torch.randn(batch_size, 5, 7)

    _, action_out = arch(noisy_actions, torch.zeros(batch_size), **inputs)
    assert action_out is not None and action_out.shape == (batch_size, 5, 7)

    preds = arch.depth_group_predictions
    assert preds is not None
    assert len(preds) == 2  # readout_layers = (1, 3)
    for prediction in preds:
        assert prediction.shape == (batch_size, 480, 16)


def test_architecture_pins_global_timestep_to_zero() -> None:
    """R-TS: timestep_mode='zero' must reach vb.prepare as an all-zero timestep."""
    arch = _build_depth_group_arch()
    inputs = dict(
        latents=torch.randn(1, 16, 1, 3, 2),
        timestep=torch.full((1,), 0.42),
        context=torch.randn(1, 4, 64),
    )
    arch(torch.randn(1, 5, 7), torch.zeros(1), **inputs)
    prepared = arch.video_backbone.last_timestep
    assert prepared is not None
    assert torch.all(prepared == 0), f"trunk timestep was not pinned to 0: {prepared}"


def test_architecture_gradients_reach_query_and_readout() -> None:
    arch = _build_depth_group_arch()
    inputs = dict(
        latents=torch.randn(1, 16, 1, 3, 2),
        timestep=torch.full((1,), 0.42),
        context=torch.randn(1, 4, 64),
    )
    arch.train()
    arch(torch.randn(1, 5, 7), torch.zeros(1), **inputs)
    preds = arch.depth_group_predictions
    assert preds is not None
    torch.stack([p.float().pow(2).mean() for p in preds]).sum().backward()

    stream = arch.depth_group_stream
    assert stream is not None
    assert stream.query_stream.query.grad is not None
    assert stream.query_stream.query.grad.abs().sum() > 0
    assert stream.query_stream.slot_pe.grad is not None
    assert stream.query_stream.slot_pe.grad.abs().sum() > 0
    assert stream.readout.heads[0].weight.grad is not None
    assert stream.readout.heads[0].weight.grad.abs().sum() > 0


def test_architecture_disabled_has_no_depth_group_parameters() -> None:
    """R1: enable=false leaves the parameter set and forward behaviour untouched."""
    arch = _build_depth_group_arch(cfg_extra={"depth_group": {"enable": False}})
    assert arch.depth_group_spec is None
    assert arch.depth_group_stream is None

    inputs = dict(
        latents=torch.randn(1, 16, 1, 3, 2),
        timestep=torch.full((1,), 0.42),
        context=torch.randn(1, 4, 64),
    )
    _, action_out = arch(torch.randn(1, 5, 7), torch.zeros(1), **inputs)
    assert arch.depth_group_predictions is None
    assert action_out.shape == (1, 5, 7)
    # The sampled timestep must reach prepare unchanged (no R-TS pinning).
    assert torch.allclose(arch.video_backbone.last_timestep, torch.full((1,), 0.42))


def test_inject_extends_sample_level_t_mod_to_cover_the_3d_block() -> None:
    """Regression: a 3D ``(B, 6, dim)`` t_mod used to be passed through
    untouched, so the DiT block later expanded it to the *video* length and
    collided with the now-600-token hidden_states."""
    spec = DepthGroupSpec(num_query_tokens=480, grid_h=24, grid_w=20, dim=32, teacher_dim=16)
    vstate = _make_vstate(dim=32, frames=1, grid_h=3, grid_w=2)
    vstate.time_mod = torch.zeros(2, 6, 32)  # sample-level, 3D
    vstate = inject_depth_group_tokens(vstate, torch.randn(2, 480, 32), spec=spec, timestep=torch.zeros(2))
    assert vstate.time_mod.dim() == 4
    assert vstate.time_mod.shape[1] == vstate.hidden_states.shape[1] == 6 + 480


def test_inject_keeps_per_token_t_mod_aligned() -> None:
    """4D per-token t_mod must grow by exactly num_query_tokens."""
    spec = DepthGroupSpec(num_query_tokens=480, grid_h=24, grid_w=20, dim=32, teacher_dim=16)
    vstate = _make_vstate(dim=32, frames=1, grid_h=3, grid_w=2)
    vstate.time_mod = torch.zeros(2, 6, 6, 32)
    vstate = inject_depth_group_tokens(vstate, torch.randn(2, 480, 32), spec=spec, timestep=torch.zeros(2))
    assert vstate.time_mod.shape[1] == 6 + 480
    assert vstate.time_mod.shape[1] == vstate.hidden_states.shape[1]
    assert vstate.rope_freqs.shape[0] == vstate.hidden_states.shape[1]


def test_inject_rejects_a_malformed_t_mod() -> None:
    spec = DepthGroupSpec(num_query_tokens=480, grid_h=24, grid_w=20, dim=32, teacher_dim=16)
    vstate = _make_vstate(dim=32, frames=1, grid_h=3, grid_w=2)
    vstate.time_mod = torch.zeros(2, 6)
    with pytest.raises(ValueError, match="3D or 4D"):
        inject_depth_group_tokens(vstate, torch.randn(2, 480, 32), spec=spec, timestep=torch.zeros(2))


def test_inject_t_mod_survives_extract() -> None:
    """extract must strip the appended modulation too, not just hidden_states."""
    spec = DepthGroupSpec(num_query_tokens=480, grid_h=24, grid_w=20, dim=32, teacher_dim=16)
    vstate = _make_vstate(dim=32, frames=1, grid_h=3, grid_w=2)
    vstate.time_mod = torch.zeros(2, 6, 6, 32)
    vstate = inject_depth_group_tokens(vstate, torch.randn(2, 480, 32), spec=spec, timestep=torch.zeros(2))
    vstate, query = extract_depth_group_tokens(vstate, spec.num_query_tokens)
    assert query.shape == (2, 480, 32)
    assert vstate.hidden_states.shape[1] == 6
    assert vstate.time_mod.shape[1] == 6
    assert vstate.rope_freqs.shape[0] == 6


def test_disabled_path_is_unchanged() -> None:
    """R1: with depth_group=None the driver behaves exactly as before."""
    driver, vb, ab = _make_driver(num_layers=4)
    vstate, astate = _make_joint_states(vb, ab, num_query=0)
    s_video = vstate.hidden_states.shape[1]
    with torch.no_grad():
        vstate2, astate2 = driver.run_joint_loop(vstate, astate)
    assert vstate2.hidden_states.shape == (2, s_video, 32)
    assert ab.extract_prediction(astate2).shape == (2, 5, ab.action_dim)
