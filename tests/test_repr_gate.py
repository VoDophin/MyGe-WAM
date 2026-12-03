"""Unit tests for W6-2 zero-initialized & task/view-adaptive representation gating."""

from __future__ import annotations

import math

from openwam.model.architectures.dual_system.repr_gate import (
    apply_per_view_gate_pure,
    compute_tanh_gate_pure,
)


def test_pure_tanh_gate_zero_init_and_per_view_broadcast() -> None:
    assert compute_tanh_gate_pure(0.0) == 0.0
    ones = [1.0] * 480
    # Zero init -> exact zero perturbation across all 480 slots
    gated_zero = apply_per_view_gate_pure(ones, (0.0, 0.0, 0.0))
    assert all(v == 0.0 for v in gated_zero)

    # Distinct per-view gates (head=1.0, left=0.5, right=0.0 e.g. LIBERO inactive right wrist)
    gated = apply_per_view_gate_pure(ones, (1.0, 0.5, 0.0))
    assert abs(gated[0] - math.tanh(1.0)) < 1e-12             # head (row 0, col 0)
    assert abs(gated[16 * 20 + 0] - math.tanh(0.5)) < 1e-12   # left (row 16, col 0)
    assert gated[16 * 20 + 10] == 0.0                         # right (row 16, col 10)


def test_torch_aux_gate_zero_init_still_receives_full_gradient_if_available() -> None:
    try:
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.repr_gate import AuxRepresentationGate

    tokens = torch.ones(2, 480, 16)
    for mode in ("scalar", "per_view", "context_adaptive"):
        gate = AuxRepresentationGate(mode=mode, context_dim=32, hidden_dim=16, init_alpha=0.0)
        ctx = torch.randn(2, 5, 32)
        out = gate(tokens, context=ctx)
        # At step 0, output is identically zero (no pretraining shock!)
        assert torch.equal(out, torch.zeros_like(tokens))
        # Yet gradient w.r.t. alpha / ctx_mlp is strictly non-zero because d(tanh(0))/dx = 1!
        (out * torch.randn_like(out)).sum().backward()
        if mode == "context_adaptive":
            assert gate.base_alpha.grad.abs().sum() > 0
            assert gate.ctx_mlp[-1].weight.grad.abs().sum() > 0
        else:
            assert gate.alpha.grad.abs().sum() > 0
