"""Pseudo-3D Scene Flow target builder & loss (Experiment E3.3 / Proposal P03 stretch).

Lifts CoTracker3 2D point tracks ``(x_k, y_k)`` using per-frame metric depth maps
``D_k(x, y)`` (e.g. from frozen DA3Metric) into unified **3D motion targets**:

    (dx_grid, dy_grid, dlog_z)  per horizon k in (2, 4, 6, 8)  -> 3K channels

where:
- ``dx_grid = (x_k - x_0) / step_x``
- ``dy_grid = (y_k - y_0) / step_y``
- ``dlog_z  = log(z_k / z_0)``  (scale-invariant relative depth motion; positive = moving away,
  negative = approaching camera; bounded via ``max_abs_dlog_z`` plausibility filter).

Why ``dlog_z`` instead of raw ``z_k - z_0``:
- Immune to global metric-scale drift between DA3 checkpoints and camera focal lengths;
- Naturally comparable in magnitude to grid-unit ``(dx_grid, dy_grid)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


DEFAULT_MIN_DEPTH: float = 1e-2
DEFAULT_MAX_ABS_DLOG_Z: float = 1.5  # ~4.5x depth ratio in a single 1-second chunk -> implausible
DEFAULT_Z_WEIGHT: float = 1.0


@dataclass(frozen=True)
class Pseudo3DPointMotion:
    dx_grid: float
    dy_grid: float
    dlog_z: float
    valid: bool


def compute_pseudo_3d_displacement_pure(
    x0: float,
    y0: float,
    z0: float,
    xk: float,
    yk: float,
    zk: float,
    *,
    visible: bool = True,
    step_x: float = 16.0,
    step_y: float = 16.0,
    max_disp_grid: float = 7.0,
    min_depth: float = DEFAULT_MIN_DEPTH,
    max_abs_dlog_z: float = DEFAULT_MAX_ABS_DLOG_Z,
) -> Pseudo3DPointMotion:
    """Pure-Python single-point 3D scene-flow displacement & plausibility check."""
    dx = (float(xk) - float(x0)) / float(step_x)
    dy = (float(yk) - float(y0)) / float(step_y)
    depth_ok = (float(z0) > min_depth) and (float(zk) > min_depth)
    dlog_z = math.log(float(zk) / float(z0)) if depth_ok else 0.0
    xy_ok = math.hypot(dx, dy) <= float(max_disp_grid)
    z_ok = depth_ok and (abs(dlog_z) <= float(max_abs_dlog_z))
    valid = bool(visible) and xy_ok and z_ok
    return Pseudo3DPointMotion(dx_grid=dx, dy_grid=dy, dlog_z=dlog_z, valid=valid)


@dataclass
class SceneFlow3DTargets:
    """Batched Torch pseudo-3D scene flow targets ``(B, N, K, 3)`` + masks."""

    flow_3d: object  # Tensor (B, N, K, 3) = (dx_grid, dy_grid, dlog_z)
    valid: object    # Tensor (B, N, K) bool
    visible: object  # Tensor (B, N, K) bool
    horizons: tuple[int, ...]


def sample_depth_at_tracks_torch(depth_maps, tracks):
    """Bilinearly sample ``depth_maps`` ``(B, T, H, W)`` at pixel coords ``tracks`` ``(B, T, N, 2)``.

    ``tracks[..., 0]`` is pixel ``x in [0, W-1]``; ``tracks[..., 1]`` is pixel ``y in [0, H-1]``.
    Returns ``(B, T, N)`` sampled depth values.
    """
    import torch
    import torch.nn.functional as F

    if depth_maps.ndim != 4:
        raise ValueError(f"depth_maps must be (B, T, H, W), got {tuple(depth_maps.shape)}.")
    if tracks.ndim != 4 or tracks.shape[-1] != 2:
        raise ValueError(f"tracks must be (B, T, N, 2), got {tuple(tracks.shape)}.")
    b, t, h, w = depth_maps.shape
    n = tracks.shape[2]

    # Normalize pixel coords to [-1, 1] for grid_sample(align_corners=False)
    gx = (tracks[..., 0].float() / max(float(w), 1.0)) * 2.0 - 1.0
    gy = (tracks[..., 1].float() / max(float(h), 1.0)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).reshape(b * t, n, 1, 2)
    inp = depth_maps.float().reshape(b * t, 1, h, w)
    sampled = F.grid_sample(inp, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled.reshape(b, t, n)


def build_pseudo_3d_scene_flow_targets(
    tracks,
    visibility,
    depth_maps,
    *,
    horizons: Sequence[int] = (2, 4, 6, 8),
    grid_hw: tuple[int, int] = (24, 20),
    canvas_hw: tuple[int, int] = (384, 320),
    max_disp_frac: float = 1.0 / 3.0,
    min_depth: float = DEFAULT_MIN_DEPTH,
    max_abs_dlog_z: float = DEFAULT_MAX_ABS_DLOG_Z,
) -> SceneFlow3DTargets:
    """Build ``(B, N, K, 3)`` pseudo-3D scene flow targets from CoTracker3 + metric depth."""
    import torch

    if visibility.dim() == 4 and visibility.shape[-1] == 1:
        visibility = visibility[..., 0]
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    ch, cw = int(canvas_hw[0]), int(canvas_hw[1])
    step_x = float(cw) / float(gw)
    step_y = float(ch) / float(gh)
    max_px = float(max_disp_frac) * min(ch, cw)

    z_tracks = sample_depth_at_tracks_torch(depth_maps, tracks)  # (B, T, N)
    base_xy = tracks[:, 0]    # (B, N, 2)
    base_z = z_tracks[:, 0]   # (B, N)

    flows, valids, visibles = [], [], []
    for k in horizons:
        k = int(k)
        disp_xy = tracks[:, k] - base_xy
        dx = disp_xy[..., 0] / step_x
        dy = disp_xy[..., 1] / step_y
        zk = z_tracks[:, k]
        depth_ok = (base_z > min_depth) & (zk > min_depth) & torch.isfinite(base_z) & torch.isfinite(zk)
        safe_ratio = torch.where(depth_ok, zk / base_z.clamp(min=min_depth), torch.ones_like(zk))
        dlog_z = torch.log(safe_ratio.clamp(min=1e-6))
        z_plausible = depth_ok & (dlog_z.abs() <= float(max_abs_dlog_z))
        xy_plausible = disp_xy.norm(dim=-1) <= max_px
        vis = visibility[:, k].to(dtype=torch.bool)

        flows.append(torch.stack([dx, dy, torch.where(z_plausible, dlog_z, torch.zeros_like(dlog_z))], dim=-1))
        visibles.append(vis)
        valids.append(vis & xy_plausible & z_plausible)

    return SceneFlow3DTargets(
        flow_3d=torch.stack(flows, dim=2),
        valid=torch.stack(valids, dim=2),
        visible=torch.stack(visibles, dim=2),
        horizons=tuple(int(h) for h in horizons),
    )


def scene_flow_3d_loss(
    predictions: Sequence,
    targets: SceneFlow3DTargets,
    *,
    layer_weights: Sequence[float] | None = None,
    z_weight: float = DEFAULT_Z_WEIGHT,
    loss_scale: float = 1.0,
) -> tuple[object, dict[str, float]]:
    """Weighted L1 loss over ``(dx_grid, dy_grid, dlog_z)`` across readout layers."""
    import torch

    tgt = targets.flow_3d  # (B, N, K, 3)
    valid = targets.valid.float()  # (B, N, K)
    num_layers = len(predictions)
    weights = tuple(float(w) for w in layer_weights) if layer_weights is not None else (1.0,) * num_layers
    denom = valid.sum().clamp(min=1.0)

    channel_w = torch.tensor([1.0, 1.0, float(z_weight)], device=tgt.device, dtype=tgt.dtype).view(1, 1, 1, 3)
    per_layer = []
    for pred, lw in zip(predictions, weights, strict=True):
        p = pred.view(tgt.shape) if pred.ndim == 3 else pred
        err = ((p - tgt).abs() * channel_w).sum(dim=-1)  # (B, N, K)
        per_layer.append(lw * (err * valid).sum() / denom)

    total = torch.stack(per_layer).mean() * float(loss_scale)
    with torch.no_grad():
        last = predictions[-1].detach().view(tgt.shape)
        epe_xy = (((last[..., :2] - tgt[..., :2]).norm(dim=-1) * valid).sum() / denom).item()
        mae_z = (((last[..., 2] - tgt[..., 2]).abs() * valid).sum() / denom).item()
        zero_xy = ((tgt[..., :2].norm(dim=-1) * valid).sum() / denom).item()
        zero_z = ((tgt[..., 2].abs() * valid).sum() / denom).item()
    return total, {
        "sf3d_epe_xy": float(epe_xy),
        "sf3d_mae_logz": float(mae_z),
        "sf3d_zero_xy": float(zero_xy),
        "sf3d_zero_logz": float(zero_z),
        "sf3d_valid_ratio": float(valid.mean().item()),
    }


__all__ = [
    "Pseudo3DPointMotion",
    "SceneFlow3DTargets",
    "build_pseudo_3d_scene_flow_targets",
    "compute_pseudo_3d_displacement_pure",
    "sample_depth_at_tracks_torch",
    "scene_flow_3d_loss",
]
