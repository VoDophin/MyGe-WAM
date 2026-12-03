"""Semantic-group distillation: frozen DINOv3 features + anti-collapse terms.

``depth_group_distill_loss`` (cos + LN-MSE) works for *any* feature width and is
reused verbatim for the semantic arm - the geometry/semantics difference lives
entirely in the teacher, not in the loss shape.

What is **not** reusable is the collapse risk. Cosine distance is scale
invariant and LayerNorm removes the per-token mean, so a readout that outputs
one constant vector for all 480 slots can still score a respectable ``cos``.
For a 2048-d geometry target that failure mode is unlikely; for a 768-d
semantic target it is the default outcome of an untuned linear head. Hence two
VICReg-style terms on the prediction batch:

* variance: ``mean_j relu(1 - std_j(x))`` - every feature dimension must vary
  across the 480 slots, otherwise the head ignored its input.
* covariance: ``sum_{i!=j} cov_ij^2 / D`` - dimensions must not be redundant.

Both act on the *prediction* only. The teacher side is frozen and already has
healthy statistics, so regularising it would add nothing.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor

from openwam.model.architectures.dual_system.depth_group_loss import (
    cosine_distance,
    layer_norm_mse,
)

#: VICReg variance floor - features below unit std get pushed up.
DEFAULT_VAR_EPS = 1e-4
#: Weight of the variance term relative to cos + LN-MSE.
DEFAULT_VAR_WEIGHT = 1.0
#: Weight of the covariance (redundancy) term.
DEFAULT_COV_WEIGHT = 0.04


def _flatten_slots(pred: Tensor) -> Tensor:
    """``(B, N, D)`` -> ``(B*N, D)``; the slot axis is the sample axis."""
    if pred.dim() != 3:
        raise ValueError(f"expected (B, N, D) predictions, got {tuple(pred.shape)}.")
    return pred.reshape(-1, pred.shape[-1]).float()


def variance_term(pred: Tensor, eps: float = DEFAULT_VAR_EPS) -> Tensor:
    """Hinge on the per-dimension standard deviation across slots."""
    x = _flatten_slots(pred)
    if x.shape[0] < 2:
        return x.new_zeros(())
    std = torch.sqrt(x.var(dim=0, unbiased=False) + eps)
    return torch.relu(1.0 - std).mean()


def covariance_term(pred: Tensor, eps: float = DEFAULT_VAR_EPS) -> Tensor:
    """Off-diagonal covariance penalty (redundancy between feature dims)."""
    x = _flatten_slots(pred)
    n, dim = x.shape
    if n < 2 or dim < 2:
        return x.new_zeros(())
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / (n - 1)
    off_diag = cov - torch.diag(torch.diagonal(cov))
    return (off_diag**2).sum() / dim


def dino_group_distill_loss(
    predictions: Sequence[Tensor],
    targets: Sequence[Tensor],
    *,
    layer_weights: Optional[Sequence[float]] = None,
    loss_scale: float = 1.0,
    var_weight: float = DEFAULT_VAR_WEIGHT,
    cov_weight: float = DEFAULT_COV_WEIGHT,
    regularize_all_layers: bool = True,
) -> tuple[Tensor, list[Tensor], dict]:
    """cos + LN-MSE per readout layer, plus anti-collapse regularisers.

    Args:
        predictions: one ``(B, N, D)`` tensor per readout layer.
        targets: one ``(B, N, D)`` tensor per readout layer (same ``D``).
        layer_weights: per-layer weight, aligned with ``predictions``.
        loss_scale: constant folded into the returned total.
        var_weight: weight of :func:`variance_term` (0 disables).
        cov_weight: weight of :func:`covariance_term` (0 disables).
        regularize_all_layers: when True (default), apply VICReg variance and
            covariance regularisers averaged across *all* readout layers rather
            than only the final layer, preventing early/mid head collapse.

    Returns:
        ``(loss, per_layer, metrics)``. ``metrics`` carries the numbers that
        decide whether the head learned a *representation* rather than a
        constant: ``feat_std`` (target-side std for scale reference),
        ``pred_std`` (collapses to ~0 on failure), ``pred_std_min`` (min across
        all readout layers), ``collapse_ratio`` (``pred_std / feat_std``), and
        ``ln_collapse_ratio`` (scale-free variance ratio after LayerNorming the
        target).
    """
    if len(predictions) == 0:
        raise ValueError("semantic-group loss requires at least one readout layer.")
    if len(predictions) != len(targets):
        raise ValueError(
            f"{len(predictions)} predictions but {len(targets)} teacher targets; "
            "readout_layers and teacher taps must pair up one-to-one."
        )
    num_layers = len(predictions)
    weights = (
        tuple(float(w) for w in layer_weights) if layer_weights is not None else (1.0,) * num_layers
    )
    if len(weights) != num_layers:
        raise ValueError(f"layer_weights has {len(weights)} entries but got {num_layers} predictions.")

    per_layer: list[Tensor] = []
    for pred, target, weight in zip(predictions, targets, weights, strict=True):
        if pred.shape != target.shape:
            raise ValueError(
                f"prediction {tuple(pred.shape)} and target {tuple(target.shape)} shapes differ; "
                "check flow/dino group teacher_dim against the readout width."
            )
        per_layer.append(weight * (cosine_distance(pred, target) + layer_norm_mse(pred, target)))

    total = torch.stack(per_layer).mean()

    reg_preds = predictions if regularize_all_layers else (predictions[-1],)
    regulariser = total.new_zeros(())
    if var_weight > 0.0:
        var_loss = torch.stack([variance_term(p) for p in reg_preds]).mean()
        regulariser = regulariser + float(var_weight) * var_loss
    if cov_weight > 0.0:
        cov_loss = torch.stack([covariance_term(p) for p in reg_preds]).mean()
        regulariser = regulariser + float(cov_weight) * cov_loss

    with torch.no_grad():
        layer_pred_stds = [
            p.detach().float().reshape(-1, p.shape[-1]).std(dim=0, unbiased=False).mean()
            for p in predictions
        ]
        last_pred = predictions[-1].detach().float()
        last_tgt = targets[-1].detach().float()
        pred_std = layer_pred_stds[-1]
        pred_std_min = torch.stack(layer_pred_stds).min()
        tgt_std = last_tgt.reshape(-1, last_tgt.shape[-1]).std(dim=0, unbiased=False).mean()
        ln_tgt = torch.nn.functional.layer_norm(last_tgt, (last_tgt.shape[-1],))
        ln_tgt_std = ln_tgt.reshape(-1, ln_tgt.shape[-1]).std(dim=0, unbiased=False).mean()
        metrics = {
            "feat_std": float(tgt_std),
            "pred_std": float(pred_std),
            "pred_std_min": float(pred_std_min),
            "collapse_ratio": float(pred_std / tgt_std.clamp(min=1e-6)),
            "ln_collapse_ratio": float(pred_std / ln_tgt_std.clamp(min=1e-6)),
            "cos": float(1.0 - cosine_distance(last_pred, last_tgt)),
            "var_term": float(variance_term(last_pred)),
        }

    return (total + regulariser) * float(loss_scale), per_layer, metrics


__all__ = [
    "DEFAULT_COV_WEIGHT",
    "DEFAULT_VAR_WEIGHT",
    "covariance_term",
    "dino_group_distill_loss",
    "variance_term",
]
