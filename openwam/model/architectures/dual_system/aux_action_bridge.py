"""Zero-init Cross-Modal GeMo-to-Action Bridge (Mutual-GeMo-WAM v6).

Bridges distilled 3D+motion auxiliary tokens (projected through frozen Wan2.2 K/V)
into frozen ActionDiT attention layers without touching any pretrained B0 weights:
  - Per-layer K/V low-rank residual adapters align distilled aux tokens into
    ActionDiT's frozen query/key/value space (zero-init up-proj).
  - Per-layer output bottleneck translator maps ``attn_a_aux`` into ActionDiT's
    residual attention stream with **exact zero-init** ``o_up`` so Step 0 is
    bit-identical to B0 (0.000000 delta) while ``o_up`` receives full-rank
    action gradients immediately on Step 0 and ``k_up``/``v_up``/``query_stream``
    receive rich cross-modal gradients from Step 1 onward.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class PerLayerAuxActionBridge(nn.Module):
    """Single-layer zero-init cross-modal translator for ``Action -> Aux`` attention."""

    def __init__(self, dim: int, rank: int = 64) -> None:
        super().__init__()
        if dim <= 0 or rank <= 0:
            raise ValueError(f"PerLayerAuxActionBridge requires positive dim/rank, got dim={dim}, rank={rank}.")
        k_rank = max(int(rank) // 2, 16)
        self.dim = int(dim)
        self.rank = int(rank)

        self.k_norm = nn.LayerNorm(self.dim)
        self.k_down = nn.Linear(self.dim, k_rank, bias=False)
        self.k_up = nn.Linear(k_rank, self.dim, bias=False)

        self.v_norm = nn.LayerNorm(self.dim)
        self.v_down = nn.Linear(self.dim, self.rank, bias=False)
        self.v_up = nn.Linear(self.rank, self.dim, bias=False)

        self.o_norm = nn.LayerNorm(self.dim)
        self.o_down = nn.Linear(self.dim, self.rank, bias=True)
        self.o_up = nn.Linear(self.rank, self.dim, bias=True)

        # Exact zero-init on all up-projections guarantees 0.000000 B0 delta at Step 0.
        nn.init.zeros_(self.k_up.weight)
        nn.init.zeros_(self.v_up.weight)
        nn.init.zeros_(self.o_up.weight)
        nn.init.zeros_(self.o_up.bias)

    def adapt_kv(self, k_aux: Tensor, v_aux: Tensor) -> tuple[Tensor, Tensor]:
        """Align aux keys and values into frozen ActionDiT's attention subspace."""
        k_out = k_aux + self.k_up(F.silu(self.k_down(self.k_norm(k_aux))))
        v_out = v_aux + self.v_up(F.silu(self.v_down(self.v_norm(v_aux))))
        return k_out, v_out

    def project_out(self, attn_a_aux: Tensor) -> Tensor:
        """Translate aux-attended features into ActionDiT's residual attention stream."""
        return self.o_up(F.silu(self.o_down(self.o_norm(attn_a_aux))))


class AuxActionBridgeStack(nn.Module):
    """Per-layer stack of :class:`PerLayerAuxActionBridge` covering ``[start_layer, num_layers)``."""

    def __init__(self, num_layers: int, start_layer: int, dim: int, rank: int = 64) -> None:
        super().__init__()
        if not (0 <= start_layer < num_layers):
            raise ValueError(f"start_layer ({start_layer}) must be in [0, {num_layers}).")
        self.num_layers = int(num_layers)
        self.start_layer = int(start_layer)
        self.dim = int(dim)
        self.rank = int(rank)
        self.bridges = nn.ModuleList(
            [PerLayerAuxActionBridge(self.dim, self.rank) for _ in range(self.num_layers - self.start_layer)]
        )

    def for_layer(self, layer_id: int) -> Optional[PerLayerAuxActionBridge]:
        idx = int(layer_id) - self.start_layer
        if idx < 0 or idx >= len(self.bridges):
            return None
        return self.bridges[idx]


__all__ = ["AuxActionBridgeStack", "PerLayerAuxActionBridge"]
