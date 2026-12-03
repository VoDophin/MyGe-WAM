"""Depth-group distillation: frozen DA3 teacher + cos / LN-MSE loss (T5).

Loss (design §4.3):

``loss_3d = Σ_l w_l · (cos(pred_l, tgt_l) + MSE(LN(pred_l), LN(tgt_l))) / L``

with ``L`` readout layers, ``w = (1.0, 1.2, 1.4, 1.6)`` and

* ``cos(pred, tgt) = mean(1 - cosine_similarity(pred, tgt, dim=-1))``
* ``LN(x) = F.layer_norm(x, (teacher_dim,))`` — layer-norm first so the student
  is graded on the *direction/shape* of the feature, not on matching the
  teacher's (much larger) activation scale.

The teacher is owned by :class:`DepthGroupDistiller`, which wraps
:class:`~openwam.model.video_backbone.da3_teacher_port.DA3TeacherPort` and is
constructed **lazily** — a disabled depth-group run never loads the 1.6 GB
DA3-LARGE checkpoint (R1).
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from openwam.model.architectures.dual_system.depth_group import DEFAULT_QUERY_GRID_HW
from openwam.model.video_backbone.da3_teacher_port import (
    DEFAULT_TEACHER_GRID_SIZE,
    DA3TeacherPort,
)


def cosine_distance(pred: Tensor, target: Tensor) -> Tensor:
    """``mean(1 - cos(pred, target))`` over the batch and slot axes."""
    return (1.0 - F.cosine_similarity(pred.float(), target.float(), dim=-1)).mean()


def layer_norm_mse(pred: Tensor, target: Tensor) -> Tensor:
    """MSE between the layer-normalised features (scale-invariant)."""
    feature_dim = pred.shape[-1]
    return F.mse_loss(
        F.layer_norm(pred.float(), (feature_dim,)),
        F.layer_norm(target.float(), (feature_dim,)),
    )


def depth_group_distill_loss(
    predictions: Sequence[Tensor],
    targets: Sequence[Tensor],
    *,
    layer_weights: Optional[Iterable[float]] = None,
) -> tuple[Tensor, list[Tensor]]:
    """Weighted cos + LN-MSE distillation loss across the readout layers.

    Args:
        predictions: One ``(B, num_query_tokens, teacher_dim)`` tensor per
            readout layer, ordered like ``DepthGroupSpec.readout_layers``.
        targets: The frozen teacher's pooled targets, same shapes. Order must
            match ``predictions`` (both follow the teacher layer order).
        layer_weights: Per-layer weight. ``None`` means uniform.

    Returns:
        ``(loss_3d, [loss_3d_q{layer}, ...])`` — the scalar to backpropagate
        and the per-layer terms for logging.
    """
    if len(predictions) != len(targets):
        raise ValueError(
            f"depth_group_distill_loss got {len(predictions)} predictions but {len(targets)} targets; "
            "the readout layers and the teacher layers must line up one-to-one."
        )
    num_layers = len(predictions)
    if num_layers == 0:
        raise ValueError("depth_group_distill_loss requires at least one readout layer.")

    weights = tuple(float(w) for w in layer_weights) if layer_weights is not None else (1.0,) * num_layers
    if len(weights) != num_layers:
        raise ValueError(f"layer_weights has {len(weights)} entries but there are {num_layers} readout layers.")

    per_layer: list[Tensor] = []
    for index, (pred, target, weight) in enumerate(zip(predictions, targets, weights, strict=True)):
        if pred.shape != target.shape:
            raise ValueError(
                f"depth-group readout layer {index}: prediction shape {tuple(pred.shape)} does not match "
                f"target shape {tuple(target.shape)}."
            )
        per_layer.append(weight * (cosine_distance(pred, target) + layer_norm_mse(pred, target)))

    total = torch.stack(per_layer).sum() / float(num_layers)
    return total, per_layer


class DepthGroupDistiller(nn.Module):
    """Frozen DA3 teacher that turns canvas pixels into 480-slot targets.

    Args:
        model_path_or_name: Local DA3 checkpoint directory (or HF repo id).
        teacher_layers: DA3 backbone layers to read out (DA3-LARGE: 11/15/19/23).
        code_root: Optional standalone DA3 checkout root (or its ``src``).
        process_res: Square resolution fed to the teacher (504).
        grid_size: Teacher patch grid side (36).
        query_grid_size: Canvas grid the teacher pools down to (24, 20).
    """

    def __init__(
        self,
        model_path_or_name: str,
        *,
        teacher_layers: Iterable[int] = (11, 15, 19, 23),
        code_root: Optional[str] = None,
        process_res: int = 504,
        num_views: int = 1,
        grid_size: int = DEFAULT_TEACHER_GRID_SIZE,
        query_grid_size: tuple[int, int] = DEFAULT_QUERY_GRID_HW,
        dtype: torch.dtype = torch.bfloat16,
        per_view_canvas: bool = False,
    ) -> None:
        super().__init__()
        self.port = DA3TeacherPort(
            model_path_or_name,
            process_res=process_res,
            dtype=dtype,
            teacher_layers=teacher_layers,
            code_root=code_root,
            num_views=num_views,
            grid_size=grid_size,
            query_grid_size=query_grid_size,
            per_view_canvas=per_view_canvas,
        )

    @property
    def num_query_tokens(self) -> int:
        return self.port.query_num_tokens

    @property
    def feature_dim(self) -> int:
        return self.port.feature_dim

    @torch.inference_mode()
    def forward(self, pixels: Tensor) -> list[Tensor]:
        """Run the frozen teacher on the L-shaped canvas.

        Args:
            pixels: ``(B, 1, 3, H, W)`` (or ``(B, 3, H, W)`` — a view axis is
                added). Values may be 0-255 or 0-1; the teacher normalises.

        Returns:
            One ``(B, num_query_tokens, feature_dim)`` target per teacher layer.
        """
        if pixels.dim() == 4:
            pixels = pixels.unsqueeze(1)
        if pixels.dim() != 5:
            raise ValueError(f"depth_group_pixels must be 4D or 5D, got {tuple(pixels.shape)}.")
        return self.port(pixels)


__all__ = [
    "DepthGroupDistiller",
    "cosine_distance",
    "depth_group_distill_loss",
    "layer_norm_mse",
]
