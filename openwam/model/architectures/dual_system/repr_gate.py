"""Zero-Initialized & Task/View-Adaptive Representation Gating (W6-2 / Proposal P03+).

Problem solved
--------------
Injecting 480 randomly initialized query tokens (plus ``noise_std=0.5``) into
pretrained Wan2.2-5B at step 0 shocks every DiT self-attention layer, degrading
its pretrained dynamics prior before the auxiliary stream has learned anything.
Furthermore, different tasks and embodiments rely asymmetrically on camera views
(e.g., LIBERO-Plus has an empty black right-wrist tile; precision stacking relies
heavily on head + wrist 3D depth; fast sweeping relies on head motion).

Solution (ControlNet / Flamingo-style Zero-Init Residual Gate)
--------------------------------------------------------------
Scales the 480 auxiliary query tokens by ``tanh(alpha)`` where ``alpha`` starts
at ``0.0`` (or a small ``init_alpha``):
- **At step 0**: ``tanh(0.0) == 0.0`` -> zero perturbation to pretrained Wan2.2-5B
  attention while ``d(tanh(alpha))/d(alpha)|_{0} = 1.0`` preserves full gradient
  flow so the gate smoothly ramps open as the aux representation converges!
- Supports three opt-in modes:
  1. ``scalar``: one learnable global gate ``alpha``.
  2. ``per_view``: three learnable gates ``(head, left, right)`` broadcast across
     the ``(320, 80, 80)`` L-canvas slots (auto-suppresses black/inactive views!).
  3. ``context_adaptive``: task-prompt-conditioned lightweight MLP predicting
     per-sample ``(head, left, right)`` gates from pooled language context.
"""

from __future__ import annotations

import math
from typing import Sequence

VALID_GATE_MODES = ("none", "scalar", "per_view", "context_adaptive")


def compute_tanh_gate_pure(alpha: float) -> float:
    return math.tanh(float(alpha))


def apply_per_view_gate_pure(
    slot_values: Sequence[float],
    view_alphas: tuple[float, float, float],
    *,
    grid_hw: tuple[int, int] = (24, 20),
    head_rows_frac: float = 2.0 / 3.0,
) -> list[float]:
    """Pure-Python per-view ``tanh`` gating over row-major L-canvas slots (stdlib testable)."""
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    if len(slot_values) != gh * gw:
        raise ValueError(f"Expected {gh * gw} slot values, got {len(slot_values)}.")
    head_rows = round(gh * float(head_rows_frac))
    mid_col = gw // 2
    g_h, g_l, g_r = (math.tanh(float(a)) for a in view_alphas)
    out: list[float] = []
    for k, val in enumerate(slot_values):
        r, c = divmod(k, gw)
        if r < head_rows:
            g = g_h
        elif c < mid_col:
            g = g_l
        else:
            g = g_r
        out.append(float(val) * g)
    return out


def _build_torch_gate_class():
    import torch
    from torch import Tensor, nn

    from openwam.model.video_backbone.multiview_canvas import LCanvasLayout, slot_index_map

    class AuxRepresentationGate(nn.Module):
        """Zero-initialized learnable gate over 480 L-canvas auxiliary tokens."""

        def __init__(
            self,
            mode: str = "per_view",
            *,
            grid_hw: tuple[int, int] = (24, 20),
            context_dim: int = 4096,
            hidden_dim: int = 128,
            init_alpha: float = 0.0,
        ) -> None:
            super().__init__()
            if mode not in VALID_GATE_MODES:
                raise ValueError(f"mode must be one of {VALID_GATE_MODES}, got {mode!r}.")
            self.mode = mode
            self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
            self.num_slots = self.grid_hw[0] * self.grid_hw[1]

            # Precompute slot -> view_id (0=head, 1=left, 2=right) buffer
            layout = LCanvasLayout(grid_hw=self.grid_hw)
            idx_map = slot_index_map(layout)
            view_ids = torch.zeros(self.num_slots, dtype=torch.long)
            for i in idx_map["left"]:
                view_ids[i] = 1
            for i in idx_map["right"]:
                view_ids[i] = 2
            self.register_buffer("slot_view_ids", view_ids, persistent=False)

            if mode == "scalar":
                self.alpha = nn.Parameter(torch.full((1,), float(init_alpha)))
            elif mode == "per_view":
                self.alpha = nn.Parameter(torch.full((3,), float(init_alpha)))
            elif mode == "context_adaptive":
                self.base_alpha = nn.Parameter(torch.full((3,), float(init_alpha)))
                self.ctx_mlp = nn.Sequential(
                    nn.Linear(int(context_dim), int(hidden_dim)),
                    nn.SiLU(),
                    nn.Linear(int(hidden_dim), 3),
                )
                # Zero-init final projection so step-0 gate == tanh(init_alpha) identically
                nn.init.zeros_(self.ctx_mlp[-1].weight)
                nn.init.zeros_(self.ctx_mlp[-1].bias)

        def forward(
            self,
            tokens: Tensor,
            *,
            context: Tensor | None = None,
            context_mask: Tensor | None = None,
        ) -> Tensor:
            """Gate ``(B, N, D)`` auxiliary tokens."""
            if self.mode == "none":
                return tokens
            if self.mode == "scalar":
                return tokens * torch.tanh(self.alpha).to(dtype=tokens.dtype).view(1, 1, 1)
            if self.mode == "per_view":
                view_gates = torch.tanh(self.alpha).to(dtype=tokens.dtype)  # (3,)
                slot_gates = view_gates[self.slot_view_ids].view(1, self.num_slots, 1)
                return tokens * slot_gates
            # context_adaptive
            if context is None:
                alpha_b = self.base_alpha.unsqueeze(0).expand(tokens.shape[0], -1)
            else:
                ctx_f = context.float()
                if context_mask is not None:
                    m = context_mask.to(device=ctx_f.device, dtype=ctx_f.dtype).unsqueeze(-1)
                    pooled = (ctx_f * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
                else:
                    pooled = ctx_f.mean(dim=1)
                delta = self.ctx_mlp(pooled.to(dtype=self.ctx_mlp[0].weight.dtype))
                alpha_b = self.base_alpha.unsqueeze(0) + delta
            view_gates = torch.tanh(alpha_b).to(dtype=tokens.dtype)  # (B, 3)
            slot_gates = view_gates[:, self.slot_view_ids].unsqueeze(-1)  # (B, N, 1)
            return tokens * slot_gates

        def effective_view_gates(self) -> dict[str, float]:
            """Return detached scalar gate diagnostics for logging."""
            with torch.no_grad():
                if self.mode == "none":
                    return {"head": 1.0, "left": 1.0, "right": 1.0}
                if self.mode == "scalar":
                    v = float(torch.tanh(self.alpha).item())
                    return {"head": v, "left": v, "right": v}
                raw = self.alpha if self.mode == "per_view" else self.base_alpha
                vals = torch.tanh(raw).detach().cpu().tolist()
                return {"head": float(vals[0]), "left": float(vals[1]), "right": float(vals[2])}

    return AuxRepresentationGate


try:
    AuxRepresentationGate = _build_torch_gate_class()
except ImportError:  # pragma: no cover - non-torch stdlib environment
    AuxRepresentationGate = None  # type: ignore[assignment]


__all__ = [
    "AuxRepresentationGate",
    "VALID_GATE_MODES",
    "apply_per_view_gate_pure",
    "compute_tanh_gate_pure",
]
