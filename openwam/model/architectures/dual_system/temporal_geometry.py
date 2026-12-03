"""Multi-Horizon Keyframe 3D Geometry Readout & Loss (Proposal P06 / W10-3).

Bridges static single-frame 3D geometry (DA3 at ``t = T`` only) and multi-step
temporal dynamics (CoTracker3 at ``t = 2, 4, 6, 8``) with **ZERO extra sequence
length** on the shared 480 query slots:

- Given a 9-frame video window (``0..8``), extract frozen DA3 targets at two
  or more future keyframes (default ``keyframe_indices = (4, 8)``, i.e.
  mid-chunk contact geometry + end-chunk goal geometry).
- Predict both keyframe 3D feature grids via lightweight temporal readout heads
  (or factorized ``base + delta_t`` temporal residual heads) on the same 480
  slots, supervising both **per-keyframe geometry** and **inter-keyframe 3D
  geometric change** (``Y_end - Y_mid``) so the model explicitly learns how 3D
  scene geometry evolves across the manipulation phase!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

DEFAULT_GEOM_KEYFRAMES: tuple[int, ...] = (4, 8)


@dataclass(frozen=True)
class TemporalGeometrySpec:
    """Configuration for multi-horizon keyframe 3D geometry prediction (P06)."""

    keyframe_indices: tuple[int, ...] = DEFAULT_GEOM_KEYFRAMES
    delta_loss_weight: float = 0.5
    normalize_delta: bool = True

    def __post_init__(self) -> None:
        kfs = tuple(int(k) for k in self.keyframe_indices)
        if len(kfs) < 2:
            raise ValueError(f"TemporalGeometrySpec requires >= 2 keyframes, got {kfs}.")
        if any(k <= 0 for k in kfs) or tuple(sorted(set(kfs))) != kfs:
            raise ValueError(f"keyframe_indices must be strictly increasing positive ints, got {kfs}.")
        if float(self.delta_loss_weight) < 0.0:
            raise ValueError(f"delta_loss_weight must be non-negative, got {self.delta_loss_weight}.")
        object.__setattr__(self, "keyframe_indices", kfs)


def select_keyframe_indices_pure(num_frames: int, keyframes: Sequence[int] = DEFAULT_GEOM_KEYFRAMES) -> list[int]:
    """Validate and return keyframe indices within a ``num_frames`` window (pure Python)."""
    n = int(num_frames)
    if n < 2:
        raise ValueError(f"Video window must have >= 2 frames, got {n}.")
    out: list[int] = []
    for k in keyframes:
        ki = int(k)
        if not (0 < ki < n):
            raise ValueError(f"Keyframe index {ki} out of valid future range [1, {n - 1}].")
        out.append(ki)
    if sorted(set(out)) != out:
        raise ValueError(f"Keyframes must be strictly increasing, got {out}.")
    return out


def compute_temporal_delta_consistency_pure(
    pred_mid: Sequence[float],
    pred_end: Sequence[float],
    tgt_mid: Sequence[float],
    tgt_end: Sequence[float],
) -> float:
    """Pure-Python cosine distance between predicted & target 3D geometric change ``(end - mid)``."""
    import math

    dp = [float(b) - float(a) for a, b in zip(pred_mid, pred_end)]
    dt = [float(b) - float(a) for a, b in zip(tgt_mid, tgt_end)]
    dot = sum(x * y for x, y in zip(dp, dt))
    np_ = math.sqrt(sum(x * x for x in dp))
    nt_ = math.sqrt(sum(y * y for y in dt))
    if np_ <= 1e-12 or nt_ <= 1e-12:
        return 1.0
    return 1.0 - (dot / (np_ * nt_))


def temporal_geometry_distill_loss(
    preds_by_keyframe: Sequence[Sequence],
    targets_by_keyframe: Sequence[Sequence],
    *,
    layer_weights: Sequence[float] | None = None,
    delta_loss_weight: float = 0.5,
) -> tuple[object, dict[str, float]]:
    """Multi-keyframe DA3 distillation + inter-keyframe geometric change loss (Torch).

    Args:
        preds_by_keyframe: ``K`` keyframes, each a list of ``L`` tensors ``(B, N, D)``.
        targets_by_keyframe: ``K`` keyframes, each a list of ``L`` target tensors ``(B, N, D)``.
    """
    import torch

    from openwam.model.architectures.dual_system.depth_group_loss import (
        cosine_distance,
        depth_group_distill_loss,
        layer_norm_mse,
    )

    num_kf = len(preds_by_keyframe)
    if num_kf < 2 or num_kf != len(targets_by_keyframe):
        raise ValueError(
            f"Need >= 2 matching keyframes; got {num_kf} pred keyframes vs {len(targets_by_keyframe)} target keyframes."
        )

    per_kf_losses = []
    for kf_preds, kf_tgts in zip(preds_by_keyframe, targets_by_keyframe, strict=True):
        l_kf, _ = depth_group_distill_loss(kf_preds, kf_tgts, layer_weights=layer_weights)
        per_kf_losses.append(l_kf)
    loss_static = torch.stack(per_kf_losses).mean()

    # Inter-keyframe geometric delta loss: predicts how 3D geometry changes between consecutive keyframes
    delta_terms = []
    for k in range(num_kf - 1):
        for p_prev, p_next, t_prev, t_next in zip(
            preds_by_keyframe[k],
            preds_by_keyframe[k + 1],
            targets_by_keyframe[k],
            targets_by_keyframe[k + 1],
            strict=True,
        ):
            dp = p_next - p_prev
            dt = t_next - t_prev
            delta_terms.append(cosine_distance(dp, dt) + layer_norm_mse(dp, dt))
    loss_delta = torch.stack(delta_terms).mean()

    total = loss_static + float(delta_loss_weight) * loss_delta
    metrics = {
        "tgeom_static": float(loss_static.detach().item()),
        "tgeom_delta": float(loss_delta.detach().item()),
        "tgeom_total": float(total.detach().item()),
    }
    return total, metrics


__all__ = [
    "DEFAULT_GEOM_KEYFRAMES",
    "TemporalGeometrySpec",
    "compute_temporal_delta_consistency_pure",
    "select_keyframe_indices_pure",
    "temporal_geometry_distill_loss",
]
