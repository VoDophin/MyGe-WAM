"""Regression tests for the depth-group arm under gradient checkpointing.

The bug these cover cost us a full run: the depth-group arm extends
``rope_freqs`` / ``time_mod`` to cover the appended 3D query tokens *before*
the transformer layer loop and truncates them back to the video length
*after* it. ``mot_driver._step_checkpointed`` shared those fields with the
checkpoint closure **by reference**, so the backward recompute read the
post-loop (truncated) values and the layer mixed 120-token modulation with
600-token hidden states::

    RuntimeError: The size of tensor a (600) must match the size of tensor b (120)

The 2212-test suite passed anyway, because nothing exercised "checkpointing
enabled" together with "the depth-group arm rewrote a loop-invariant field".
These tests close that gap.
"""

from __future__ import annotations

import copy

import pytest
import torch

from openwam.model.architectures.base import ActionState
from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
from openwam.model.video_backbone.base import BlockLoopState

VIDEO_TOKENS = 6
QUERY_TOKENS = 4
DIM = 8


class _Payload:
    """Minimal stand-in for the action backbone's per-forward payload."""

    def __init__(self, x_action: torch.Tensor) -> None:
        self.x_action = x_action


def _make_driver(seen: list) -> DualSystemMoTDriver:
    """A driver with only the hook ``_step_checkpointed`` actually needs."""
    driver = object.__new__(DualSystemMoTDriver)

    def _step_impl(layer_id, vstate, astate, *, attn_mask=None, suppress_inner_attn_ckpt=False):
        # Record what the layer *saw*, then keep the graph alive so the
        # checkpoint actually recomputes during backward.
        # rope_freqs: (L, ...) -> token count is dim 0.
        # time_mod: (B, L, 6, dim) -> token count is dim 1.
        seen.append((int(vstate.rope_freqs.shape[0]), int(vstate.time_mod.shape[1])))
        vstate.hidden_states = vstate.hidden_states * 2.0
        astate.payload.x_action = astate.payload.x_action * 2.0
        return vstate, astate

    driver._step_impl = _step_impl
    return driver


def _make_states():
    hidden = torch.randn(1, VIDEO_TOKENS + QUERY_TOKENS, DIM, requires_grad=True)
    # Extended form: video tokens + the appended 3D query tokens.
    freqs = torch.randn(VIDEO_TOKENS + QUERY_TOKENS, 8)
    time_mod = torch.randn(1, VIDEO_TOKENS + QUERY_TOKENS, 6, DIM)
    vstate = BlockLoopState(
        hidden_states=hidden,
        time_mod=time_mod,
        rope_freqs=freqs,
        context=torch.randn(1, 4, DIM),
    )
    action = torch.randn(1, 3, DIM, requires_grad=True)
    astate = ActionState(action_latents=action, timestep=torch.zeros(1), payload=_Payload(action))
    return vstate, astate


def test_checkpoint_closure_uses_values_captured_at_layer_entry(monkeypatch):
    """The recompute must observe the *extended* modulation, not the
    post-extract (truncated) one.

    The recompute is simulated deterministically: we capture the closure the
    checkpoint was handed, truncate the shared state the way ``extract`` does
    after the layer loop, and replay the closure. Relying on PyTorch to
    actually recompute during ``backward()`` is flaky in a synthetic harness —
    whether a checkpoint recomputes depends on what the body saved.
    """
    seen: list = []
    driver = _make_driver(seen)
    vstate, astate = _make_states()

    closures: list = []
    real_checkpoint = torch.utils.checkpoint.checkpoint

    def _fake_checkpoint(fn, *args, **kwargs):
        closures.append(fn)
        return real_checkpoint(fn, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _fake_checkpoint)

    driver._step_checkpointed(0, vstate, astate, attn_mask=None, offload=False)
    assert closures, "the layer was not wrapped in a checkpoint"

    # What ``extract_depth_group_tokens`` does once the layer loop is done.
    vstate.rope_freqs = vstate.rope_freqs[:VIDEO_TOKENS]
    vstate.time_mod = vstate.time_mod[:, :VIDEO_TOKENS]

    # Replay the closure the way a backward recompute would.
    seen.clear()
    closures[0](
        vstate.hidden_states.detach().requires_grad_(True),
        astate.payload.x_action.detach().requires_grad_(True),
    )
    assert seen, "the closure did not run"
    for freqs_len, time_mod_len in seen:
        assert freqs_len == VIDEO_TOKENS + QUERY_TOKENS
        assert time_mod_len == VIDEO_TOKENS + QUERY_TOKENS


def test_checkpoint_recompute_never_mixes_truncated_modulation_with_long_hidden():
    """The exact failure mode: truncated modulation + long hidden states.

    If the closure shared the reference, the recompute would multiply a
    600-token hidden state by a 120-token modulation and raise. Assert the
    shapes line up instead.
    """
    seen: list = []
    driver = _make_driver(seen)
    vstate, astate = _make_states()

    out_vstate, _ = driver._step_checkpointed(0, vstate, astate, attn_mask=None, offload=False)
    new_vx = out_vstate.hidden_states
    vstate.rope_freqs = vstate.rope_freqs[:VIDEO_TOKENS]
    vstate.time_mod = vstate.time_mod[:, :VIDEO_TOKENS]

    seen.clear()
    new_vx.sum().backward()
    for freqs_len, time_mod_len in seen:
        assert freqs_len == VIDEO_TOKENS + QUERY_TOKENS
        assert time_mod_len == VIDEO_TOKENS + QUERY_TOKENS
        assert freqs_len == time_mod_len == new_vx.shape[1]


def test_checkpoint_keeps_the_outer_state_untouched_by_recompute():
    """The docstring's original promise still holds: the recompute must not
    clobber the outer state's tensors."""
    seen: list = []
    driver = _make_driver(seen)
    vstate, astate = _make_states()

    outer_vx = vstate.hidden_states
    outer_ax = astate.payload.x_action

    out_vstate, out_astate = driver._step_checkpointed(0, vstate, astate, attn_mask=None, offload=False)
    new_vx = out_vstate.hidden_states
    new_ax = out_astate.payload.x_action
    vstate.rope_freqs = vstate.rope_freqs[:VIDEO_TOKENS]
    vstate.time_mod = vstate.time_mod[:, :VIDEO_TOKENS]
    (new_vx.sum() + new_ax.sum()).backward()

    # The forward legitimately propagates the layer's output onto the outer
    # state (that is how the next layer sees it). What must NOT happen is the
    # recompute clobbering it again — the value stays at 2x, not 4x.
    assert torch.allclose(vstate.hidden_states, outer_vx * 2.0)
    assert torch.allclose(astate.payload.x_action, outer_ax * 2.0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
