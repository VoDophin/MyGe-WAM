"""Self-contained Zero-Init LoRA for Dual-System WAM (VideoDiT + ActionDiT).

Subclasses :class:`torch.nn.Linear` so wrapped modules preserve exact pretrained
``state_dict`` keys (``*.weight`` / ``*.bias``) when warm-starting from ``B0``
while adding zero-initialized low-rank residual adapters (``*.lora_A.weight`` /
``*.lora_B.weight``) with exact 0.000000 Step-0 delta and zero external
dependencies.
"""

from __future__ import annotations

import logging
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "self_attn.q",
    "self_attn.k",
    "self_attn.v",
    "self_attn.o",
)


@dataclass(frozen=True)
class LoRASpec:
    """Configuration for dual-system zero-init LoRA adaptation."""

    enable: bool = False
    rank: int = 16
    alpha: float = 16.0
    video_targets: tuple[str, ...] = DEFAULT_LORA_TARGETS
    action_targets: tuple[str, ...] = DEFAULT_LORA_TARGETS
    apply_to_video: bool = True
    apply_to_action: bool = True
    video_min_layer: int = 0
    action_min_layer: int = 0
    merge_on_eval: bool = False


def lora_spec_from_config(cfg: Optional[Mapping[str, object]]) -> Optional[LoRASpec]:
    """Parse ``cfg['lora']`` into a :class:`LoRASpec`, or ``None`` when disabled."""
    if not cfg or not hasattr(cfg, "get"):
        return None
    block = cfg.get("lora")
    if not block or not bool(block.get("enable", False)):
        return None
    rank = int(block.get("rank", 16))
    alpha = float(block.get("alpha", float(rank)))
    if rank <= 0:
        raise ValueError(f"lora.rank must be positive, got {rank}.")
    v_targets = tuple(str(t) for t in (block.get("video_targets") or DEFAULT_LORA_TARGETS))
    a_targets = tuple(str(t) for t in (block.get("action_targets") or DEFAULT_LORA_TARGETS))
    return LoRASpec(
        enable=True,
        rank=rank,
        alpha=alpha,
        video_targets=v_targets,
        action_targets=a_targets,
        apply_to_video=bool(block.get("apply_to_video", True)),
        apply_to_action=bool(block.get("apply_to_action", True)),
        video_min_layer=int(block.get("video_min_layer", 0) or 0),
        action_min_layer=int(block.get("action_min_layer", 0) or 0),
        merge_on_eval=bool(block.get("merge_on_eval", False)),
    )


class LoRALinear(nn.Linear):
    """Zero-init LoRA wrapper subclassing :class:`nn.Linear` with exact key parity.

    Because ``self.weight`` and ``self.bias`` directly reuse the wrapped base
    linear parameters without temporary copies, ``load_state_dict`` from a base
    ``B0`` checkpoint populates every base weight identically while leaving
    ``lora_A`` (Kaiming) and ``lora_B`` (exact zeros) ready for zero-shock
    warm-start.
    """

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0) -> None:
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base).__name__}.")
        if rank <= 0:
            raise ValueError(f"LoRALinear requires positive rank, got {rank}.")
        nn.Module.__init__(self)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.merged = False
        self._lora_disabled = False

        dev = self.weight.device
        dt = self.weight.dtype
        self.lora_A = nn.Linear(self.in_features, self.rank, bias=False, device=dev, dtype=dt)
        self.lora_B = nn.Linear(self.rank, self.out_features, bias=False, device=dev, dtype=dt)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: Tensor) -> Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        if self.merged or self._lora_disabled:
            return base_out
        return base_out + self.lora_B(self.lora_A(x)) * self.scale

    @torch.no_grad()
    def merge_into_base(self) -> None:
        """Fold ``scale * (lora_B @ lora_A)`` into ``self.weight`` in-place for zero-overhead eval."""
        if self.merged:
            return
        delta = (self.lora_B.weight.float() @ self.lora_A.weight.float()) * self.scale
        self.weight.data.add_(delta.to(dtype=self.weight.dtype, device=self.weight.device))
        self.merged = True

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, rank={self.rank}, alpha={self.alpha}, merged={self.merged}"
        )


def _matches_suffix(name: str, suffixes: Sequence[str]) -> bool:
    for sfx in suffixes:
        if name == sfx or name.endswith("." + sfx):
            return True
    return False


_BLOCK_INDEX_RE = re.compile(r"(?:^|\.)blocks\.(\d+)\.")


def _extract_block_index(name: str) -> Optional[int]:
    m = _BLOCK_INDEX_RE.search(name)
    return int(m.group(1)) if m is not None else None


def inject_lora(
    root: nn.Module,
    *,
    target_suffixes: Sequence[str] = DEFAULT_LORA_TARGETS,
    rank: int = 16,
    alpha: float = 16.0,
    min_layer_idx: int = 0,
) -> int:
    """Replace matching ``nn.Linear`` submodules under ``root`` with :class:`LoRALinear`."""
    replacements: list[tuple[nn.Module, str, LoRALinear]] = []
    min_idx = int(min_layer_idx or 0)
    for full_name, mod in root.named_modules():
        if isinstance(mod, LoRALinear) or not isinstance(mod, nn.Linear):
            continue
        if not _matches_suffix(full_name, target_suffixes):
            continue
        if min_idx > 0:
            blk_idx = _extract_block_index(full_name)
            if blk_idx is not None and blk_idx < min_idx:
                continue
        if "." in full_name:
            parent_name, attr = full_name.rsplit(".", 1)
            parent = root.get_submodule(parent_name)
        else:
            parent, attr = root, full_name
        replacements.append((parent, attr, LoRALinear(mod, rank=rank, alpha=alpha)))

    for parent, attr, wrapped in replacements:
        setattr(parent, attr, wrapped)
    return len(replacements)


def unfreeze_lora_params(root: nn.Module) -> int:
    """Set ``requires_grad=True`` on all LoRA adapter weights while leaving base weights frozen."""
    n_tensors = 0
    for mod in root.modules():
        if isinstance(mod, LoRALinear):
            mod.weight.requires_grad_(False)
            if mod.bias is not None:
                mod.bias.requires_grad_(False)
            mod.lora_A.weight.requires_grad_(True)
            mod.lora_B.weight.requires_grad_(True)
            n_tensors += 2
    return n_tensors


def merge_lora_weights(root: nn.Module) -> int:
    """Merge all :class:`LoRALinear` adapters into their base weights for zero-overhead inference."""
    merged = 0
    for mod in root.modules():
        if isinstance(mod, LoRALinear) and not mod.merged:
            mod.merge_into_base()
            merged += 1
    return merged


@contextmanager
def disable_lora(root: nn.Module) -> Iterator[None]:
    """Temporarily bypass all unmerged :class:`LoRALinear` adapters with zero extra VRAM.

    Used by B0-Anchored GeMo-REPA (v8) inside ``torch.no_grad()`` to obtain the
    exact frozen base-model (B0) prediction on clean frames without duplicating
    backbone weights.
    """
    mods: list[tuple[LoRALinear, bool]] = []
    for mod in root.modules():
        if isinstance(mod, LoRALinear):
            mods.append((mod, bool(mod._lora_disabled)))
            mod._lora_disabled = True
    try:
        yield
    finally:
        for mod, prev in mods:
            mod._lora_disabled = prev


def is_lora_param_key(key: str) -> bool:
    """True for LoRA adapter keys tolerated as missing when warm-starting from a base checkpoint."""
    return key.endswith(".lora_A.weight") or key.endswith(".lora_B.weight")


__all__ = [
    "DEFAULT_LORA_TARGETS",
    "LoRALinear",
    "LoRASpec",
    "disable_lora",
    "inject_lora",
    "is_lora_param_key",
    "lora_spec_from_config",
    "merge_lora_weights",
    "unfreeze_lora_params",
]
