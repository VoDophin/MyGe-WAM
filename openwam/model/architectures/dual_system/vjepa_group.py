"""V-JEPA 2.1 Auxiliary-Stream Distillation Plugin (Proposal P05 / W6-1).

Key scientific advantage over replacing the video backbone's native VAE
(``video_backbone.encoder.name='vjepa21'``):
- Swapping the video backbone's VAE forces ``from_scratch=true``, wiping out
  Wan2.2-5B's 10,000-hour pretrained video-world-model weights.
- Distilling frozen V-JEPA 2.1 spatiotemporal patch features into the 480-slot
  ``aux_stream`` **preserves 100% of Wan2.2-5B's pretrained weights** while
  testing implicit self-supervised predictive world latents on an apples-to-apples
  footing against explicit 3D geometry (DA3), 2D motion (CoTracker3), semantics
  (DINOv3), and GeMo-WAM!

Exact spatial parity:
- V-JEPA 2.1 uses ``spatial_compression = 16`` (see ``encoder/vjepa21.py:84``).
- On the ``384x320`` RoboTwin L-canvas, ``(384/16, 320/16) = (24, 20) = 480``
  slots — exact 1:1 grid coincidence with ZERO spatial interpolation!
- Targets are Layer-Normalised per token to pull V-JEPA 2.1's O(30)-scale
  features onto unit scale before ``cos + LN-MSE + all-layer VICReg``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

DEFAULT_VJEPA_SPATIAL_COMPRESSION: int = 16
DEFAULT_VJEPA_GRID_HW: tuple[int, int] = (24, 20)
DEFAULT_VJEPA_CANVAS_HW: tuple[int, int] = (384, 320)
DEFAULT_VJEPA_READOUT_LAYERS: tuple[int, ...] = (14, 19, 24, 29)
VALID_VJEPA_TEMPORAL_MODES = ("last_latent", "mean_future")


def verify_vjepa_grid_alignment(
    canvas_hw: tuple[int, int] = DEFAULT_VJEPA_CANVAS_HW,
    *,
    spatial_compression: int = DEFAULT_VJEPA_SPATIAL_COMPRESSION,
    query_grid_hw: tuple[int, int] = DEFAULT_VJEPA_GRID_HW,
) -> tuple[int, int]:
    """Verify exact 1:1 patch-grid coincidence between V-JEPA 2.1 and query slots (pure Python)."""
    ch, cw = int(canvas_hw[0]), int(canvas_hw[1])
    sc = int(spatial_compression)
    gh, gw = int(query_grid_hw[0]), int(query_grid_hw[1])
    if sc <= 0:
        raise ValueError(f"spatial_compression must be positive, got {sc}.")
    if ch % sc != 0 or cw % sc != 0:
        raise ValueError(f"canvas_hw {canvas_hw} must be divisible by spatial_compression={sc}.")
    vjepa_hw = (ch // sc, cw // sc)
    if vjepa_hw != (gh, gw):
        raise ValueError(
            f"V-JEPA spatial grid {vjepa_hw} (from canvas {canvas_hw} / {sc}) "
            f"does not match query_grid_hw {query_grid_hw}."
        )
    return vjepa_hw


def _build_torch_vjepa_symbols():
    import torch
    import torch.nn.functional as F
    from torch import Tensor

    from openwam.model.architectures.dual_system.depth_group import (
        DEFAULT_QUERY_GRID_HW,
        DepthGroupSpec,
        DepthGroupStream,
    )
    from openwam.model.architectures.dual_system.dino_group_loss import (
        DEFAULT_COV_WEIGHT,
        DEFAULT_VAR_WEIGHT,
        dino_group_distill_loss,
    )

    @dataclass(frozen=True)
    class VjepaGroupSpec(DepthGroupSpec):
        """Configuration for implicit V-JEPA 2.1 spatiotemporal distillation."""

        teacher_dim: int = 1024  # ViT-L=1024, ViT-G=1408
        readout_layers: tuple[int, ...] = DEFAULT_VJEPA_READOUT_LAYERS
        inference_noise_mode: str = "fixed"
        rope_mode: str = "spatial_3d"
        temporal_target_mode: str = "last_latent"  # last_latent | mean_future
        normalize_targets: bool = True
        var_weight: float = DEFAULT_VAR_WEIGHT
        cov_weight: float = DEFAULT_COV_WEIGHT
        regularize_all_layers: bool = True
        loss_scale: float = 1.0
        canvas_hw: tuple[int, int] = DEFAULT_VJEPA_CANVAS_HW
        model_path: Optional[str] = None
        vjepa21_forward: str = "video"

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.temporal_target_mode not in VALID_VJEPA_TEMPORAL_MODES:
                raise ValueError(
                    f"temporal_target_mode must be one of {VALID_VJEPA_TEMPORAL_MODES}, "
                    f"got {self.temporal_target_mode!r}."
                )
            verify_vjepa_grid_alignment(self.canvas_hw, query_grid_hw=(self.grid_h, self.grid_w))
            if float(self.loss_scale) <= 0.0:
                raise ValueError(f"loss_scale must be positive, got {self.loss_scale!r}.")

    class VjepaGroupStream(DepthGroupStream):
        """Shared-skeleton query + readout stream for V-JEPA 2.1 distillation."""

    def pool_vjepa_latents_to_query_grid(
        latents: Tensor,
        *,
        num_readout_layers: int = 4,
        temporal_target_mode: str = "last_latent",
        normalize_targets: bool = True,
    ) -> list[Tensor]:
        """Convert V-JEPA 2.1 video latents ``(B, C, T_lat, H_lat, W_lat)`` -> ``[(B, 480, C) x L]``.

        - ``last_latent``: predicts the final future latent ``latents[:, :, -1]`` (parallel to DA3/DINOv3).
        - ``mean_future``: predicts the temporal mean across future latents ``latents[:, :, 1:]``
          (capturing trajectory-wide spatiotemporal evolution).
        """
        if latents.ndim != 5:
            raise ValueError(f"Expected 5D V-JEPA latents (B, C, T, H, W), got {tuple(latents.shape)}.")
        if temporal_target_mode == "last_latent":
            selected = latents[:, :, -1]  # (B, C, H, W)
        elif temporal_target_mode == "mean_future":
            selected = latents[:, :, 1:].mean(dim=2) if latents.shape[2] > 1 else latents[:, :, 0]
        else:
            raise ValueError(f"Unsupported temporal_target_mode={temporal_target_mode!r}.")

        b, c, h, w = selected.shape
        # Row-major flatten: (B, C, H, W) -> (B, H*W, C)
        tokens = selected.permute(0, 2, 3, 1).reshape(b, h * w, c).float()
        if normalize_targets:
            tokens = F.layer_norm(tokens, (c,))
        return [tokens for _ in range(int(num_readout_layers))]

    def vjepa_group_distill_loss(
        predictions: Sequence[Tensor],
        targets: Sequence[Tensor],
        *,
        layer_weights: Optional[Sequence[float]] = None,
        loss_scale: float = 1.0,
        var_weight: float = DEFAULT_VAR_WEIGHT,
        cov_weight: float = DEFAULT_COV_WEIGHT,
        regularize_all_layers: bool = True,
    ) -> tuple[Tensor, list[Tensor], dict]:
        return dino_group_distill_loss(
            predictions,
            targets,
            layer_weights=layer_weights,
            loss_scale=loss_scale,
            var_weight=var_weight,
            cov_weight=cov_weight,
            regularize_all_layers=regularize_all_layers,
        )

    def vjepa_group_spec_from_config(
        cfg: Optional[Mapping[str, object]],
        *,
        num_trunk_layers: Optional[int] = None,
        trunk_dim: Optional[int] = None,
    ) -> Optional[VjepaGroupSpec]:
        if not cfg:
            return None
        block = cfg.get("vjepa_group")
        if not block or not bool(block.get("enable", False)):
            return None
        grid = block.get("grid_hw") or DEFAULT_QUERY_GRID_HW
        grid_h, grid_w = int(grid[0]), int(grid[1])
        canvas = block.get("canvas_hw") or DEFAULT_VJEPA_CANVAS_HW
        readout = tuple(int(l) for l in (block.get("readout_layers") or DEFAULT_VJEPA_READOUT_LAYERS))
        dim_cfg = block.get("dim")
        return VjepaGroupSpec(
            num_query_tokens=int(block.get("num_query_tokens", grid_h * grid_w)),
            grid_h=grid_h,
            grid_w=grid_w,
            dim=int(dim_cfg) if dim_cfg else int(trunk_dim or 3072),
            teacher_dim=int(block.get("teacher_dim", 1024)),
            readout_layers=readout,
            timestep_mode=str(block.get("timestep_mode", "zero")),
            noise_std=float(block.get("noise_std", 0.5)),
            inference_noise_mode=str(block.get("inference_noise_mode", "fixed")),
            rope_mode=str(block.get("rope_mode", "spatial_3d")),
            aux_gate_mode=str(block.get("aux_gate_mode", "none")),
            aux_gate_init_alpha=float(block.get("aux_gate_init_alpha", 0.0)),
            aux_sees_action=bool(block.get("aux_sees_action", True)),
            action_aux_residual_gate=bool(block.get("action_aux_residual_gate", False)),
            num_trunk_layers=int(num_trunk_layers or block.get("num_trunk_layers", 30)),
            aux_injection_start_layer=int(block.get("aux_injection_start_layer", 0)),
            temporal_target_mode=str(block.get("temporal_target_mode", "last_latent")),
            normalize_targets=bool(block.get("normalize_targets", True)),
            var_weight=float(block.get("var_weight", DEFAULT_VAR_WEIGHT)),
            cov_weight=float(block.get("cov_weight", DEFAULT_COV_WEIGHT)),
            regularize_all_layers=bool(block.get("regularize_all_layers", True)),
            loss_scale=float(block.get("loss_scale", 1.0)),
            canvas_hw=(int(canvas[0]), int(canvas[1])),
            model_path=block.get("model_path"),
            vjepa21_forward=str(block.get("vjepa21_forward", "video")),
        )

    return (
        VjepaGroupSpec,
        VjepaGroupStream,
        pool_vjepa_latents_to_query_grid,
        vjepa_group_distill_loss,
        vjepa_group_spec_from_config,
    )


try:
    (
        VjepaGroupSpec,
        VjepaGroupStream,
        pool_vjepa_latents_to_query_grid,
        vjepa_group_distill_loss,
        vjepa_group_spec_from_config,
    ) = _build_torch_vjepa_symbols()
except ImportError:  # pragma: no cover - non-torch stdlib environment
    VjepaGroupSpec = None  # type: ignore[assignment]
    VjepaGroupStream = None  # type: ignore[assignment]
    pool_vjepa_latents_to_query_grid = None  # type: ignore[assignment]
    vjepa_group_distill_loss = None  # type: ignore[assignment]
    vjepa_group_spec_from_config = None  # type: ignore[assignment]


__all__ = [
    "DEFAULT_VJEPA_CANVAS_HW",
    "DEFAULT_VJEPA_GRID_HW",
    "DEFAULT_VJEPA_READOUT_LAYERS",
    "DEFAULT_VJEPA_SPATIAL_COMPRESSION",
    "VALID_VJEPA_TEMPORAL_MODES",
    "VjepaGroupSpec",
    "VjepaGroupStream",
    "pool_vjepa_latents_to_query_grid",
    "verify_vjepa_grid_alignment",
    "vjepa_group_distill_loss",
    "vjepa_group_spec_from_config",
]
