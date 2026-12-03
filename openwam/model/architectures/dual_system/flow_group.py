"""Flow-group auxiliary stream: future *motion* targets from a frozen CoTracker3.

This is the second plugin of the ``aux_stream`` idea. It is deliberately
**structurally identical** to :mod:`~openwam.model.architectures.dual_system.depth_group`:

* the same 480 query tokens on the same 24x20 canvas grid,
* the same injection / RoPE / timestep / attention-mask machinery (reused, not
  re-implemented — :class:`FlowGroupSpec` subclasses :class:`DepthGroupSpec`
  and the stream is a :class:`DepthGroupStream`),
* the same four readout taps at ``readout_layers``,
* the same ``lambda_aux`` weighting.

Only two things differ:

1. **the target**: instead of DA3 features of the last frame, the readout heads
   regress the per-grid-cell displacement from frame 0 to frames ``horizons``
   (``2 * len(horizons)`` channels), and
2. **the loss**: ``cos + LN-MSE`` cannot be used because ``LayerNorm`` divides
   out the vector norm and the flow *magnitude* is the signal. Flow uses a
   motion-weighted L1 endpoint error instead.

The teacher is *not* stored on the module tree (same reason as the DA3
distiller: it must never land in a training checkpoint), so it lives in a plain
dict on the architecture.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from openwam.model.architectures.dual_system.depth_group import (
    DEFAULT_QUERY_GRID_HW,
    DepthGroupSpec,
    DepthGroupStream,
    resolve_readout_layers,
)

#: Placeholder tap positions, used only to derive ``readout_layers`` through
#: the same mapping the depth arm uses (``round(t / 23 * 29)`` = 14/19/24/29).
DEFAULT_HORIZONS_FOR_MAPPING: tuple[int, ...] = (11, 15, 19, 23)

#: Default pixel-frame horizons, indexed into the 9-frame window the dataloader
#: emits (``num_frames=33``, ``video_stride=4``). ``8`` is the last frame.
DEFAULT_HORIZONS: tuple[int, ...] = (2, 4, 6, 8)

#: Channel layout: one (dx, dy) pair per horizon, in ``horizons`` order.
DEFAULT_STATIC_THRESHOLD_PX: float = 0.5
DEFAULT_MAX_DISP_FRAC: float = 1.0 / 3.0


@dataclass(frozen=True)
class FlowGroupSpec(DepthGroupSpec):
    """Configuration for the flow auxiliary stream.

    Shares every field name with :class:`DepthGroupSpec` on purpose: the
    MoT driver and ``inject_depth_group_tokens`` are duck-typed on
    ``num_query_tokens`` / ``readout_layers`` / ``rope_theta`` /
    ``timestep_mode``, so no trunk-side code needs to know which plugin is
    active.

    ``teacher_dim`` is *derived* (``2 * len(horizons)``) and is what the
    readout heads project to. ``teacher_layers`` is inert here (CoTracker has
    no layer taps) but is kept because ``DepthGroupSpec.layer_weights`` maps
    the default ``(1.0, 1.2, 1.4, 1.6)`` through it.
    """

    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    #: Noise added to the query tokens at *inference*. The depth arm adds
    #: ``noise_std`` on every forward (a long-standing wart); the flow arm
    #: defaults to 0 so the 3D block is deterministic at deploy time.
    inference_noise_std: float = 0.0
    #: Constant multiplied into the loss so that two arms with the same
    #: ``lambda_aux`` produce the same step-0 gradient norm on the trunk.
    loss_scale: float = 1.0
    teacher: str = "cotracker3_offline"
    teacher_ckpt: Optional[str] = None
    teacher_code_root: Optional[str] = None
    static_threshold_px: float = DEFAULT_STATIC_THRESHOLD_PX
    max_disp_frac: float = DEFAULT_MAX_DISP_FRAC
    #: P02 opt-in: normalize motion_w separately per camera view (head/left/right).
    per_view_motion_weight: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        horizons = tuple(int(h) for h in self.horizons)
        if not horizons:
            raise ValueError("flow_group.horizons must be non-empty.")
        if any(h <= 0 for h in horizons):
            raise ValueError(f"flow_group.horizons must be positive, got {horizons}.")
        if tuple(sorted(set(horizons))) != horizons:
            raise ValueError(f"flow_group.horizons must be unique and increasing, got {horizons}.")
        if float(self.loss_scale) <= 0.0:
            raise ValueError(f"flow_group.loss_scale must be positive, got {self.loss_scale!r}.")
        # ``DepthGroupSpec`` is ``frozen=True``, so normalisation has to go
        # through ``object.__setattr__``.
        object.__setattr__(self, "horizons", horizons)
        # The readout width *is* the target width; nothing else makes sense.
        object.__setattr__(self, "teacher_dim", 2 * len(horizons))

    @property
    def num_horizons(self) -> int:
        return len(self.horizons)

    @property
    def channels(self) -> int:
        return 2 * len(self.horizons)


class FlowGroupStream(DepthGroupStream):
    """Query tokens + readout heads for the flow arm.

    Identical wiring to :class:`DepthGroupStream` — the only reason this class
    exists is so ``isinstance`` checks and log lines can say "flow".
    """


def flow_group_spec_from_config(
    cfg: Optional[Mapping[str, object]],
    *,
    num_trunk_layers: Optional[int] = None,
    trunk_dim: Optional[int] = None,
) -> Optional[FlowGroupSpec]:
    """Build a :class:`FlowGroupSpec` from ``cfg["flow_group"]``, or ``None``.

    Returns ``None`` (arm fully disabled, official path untouched) when the
    block is absent or ``enable`` is false.
    """
    if not cfg:
        return None
    block = cfg.get("flow_group")
    if not block:
        return None
    if not bool(block.get("enable", False)):
        return None

    grid = block.get("grid_hw")
    if grid is not None and len(tuple(grid)) != 2:
        raise ValueError(f"flow_group.grid_hw must be a (h, w) pair, got {grid!r}.")
    grid_h = int(grid[0]) if grid else DEFAULT_QUERY_GRID_HW[0]
    grid_w = int(grid[1]) if grid else DEFAULT_QUERY_GRID_HW[1]
    num_query_tokens = int(block.get("num_query_tokens", grid_h * grid_w))

    horizons = block.get("horizons")
    horizons = tuple(int(h) for h in horizons) if horizons else DEFAULT_HORIZONS

    readout_layers = block.get("readout_layers")
    if readout_layers:
        resolved_readout = tuple(int(layer) for layer in readout_layers)
    elif num_trunk_layers is not None:
        resolved_readout = resolve_readout_layers(DEFAULT_HORIZONS_FOR_MAPPING, int(num_trunk_layers))
    else:
        resolved_readout = (14, 19, 24, 29)

    dim_cfg = block.get("dim")
    trunk_dim_resolved = int(dim_cfg) if dim_cfg else int(trunk_dim or 3072)

    return FlowGroupSpec(
        num_query_tokens=num_query_tokens,
        grid_h=grid_h,
        grid_w=grid_w,
        dim=trunk_dim_resolved,
        readout_layers=resolved_readout,
        readout=str(block.get("readout", "linear")),
        timestep_mode=str(block.get("timestep_mode", "zero")),
        noise_std=float(block.get("noise_std", 0.5)),
        inference_noise_std=float(block.get("inference_noise_std", 0.0)),
        inference_noise_mode=str(block.get("inference_noise_mode", "off")),
        slot_pe=bool(block.get("slot_pe", True)),
        rope_theta=float(block.get("rope_theta", 10000.0)),
        rope_mode=str(block.get("rope_mode", "1d")),
        rope_temporal_index=float(block.get("rope_temporal_index", 1.0)),
        horizons=horizons,
        loss_scale=float(block.get("loss_scale", 1.0)),
        teacher=str(block.get("teacher", "cotracker3_offline")),
        teacher_ckpt=block.get("teacher_ckpt"),
        teacher_code_root=block.get("teacher_code_root"),
        static_threshold_px=float(block.get("static_threshold_px", DEFAULT_STATIC_THRESHOLD_PX)),
        max_disp_frac=float(block.get("max_disp_frac", DEFAULT_MAX_DISP_FRAC)),
        per_view_canvas=bool(block.get("per_view_canvas", False)),
        per_view_motion_weight=bool(block.get("per_view_motion_weight", False)),
        aux_gate_mode=str(block.get("aux_gate_mode", "none")),
        aux_gate_init_alpha=float(block.get("aux_gate_init_alpha", 0.0)),
        aux_sees_action=bool(block.get("aux_sees_action", True)),
        action_aux_residual_gate=bool(block.get("action_aux_residual_gate", False)),
        num_trunk_layers=int(num_trunk_layers or block.get("num_trunk_layers", 30)),
        aux_injection_start_layer=int(block.get("aux_injection_start_layer", 0)),
    )


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

@dataclass
class FlowTargets:
    """One batch of motion targets.

    Attributes:
        flow: ``(B, N, K, 2)`` displacement in *grid* units (already divided by
            the pixel stride), horizon-major.
        valid: ``(B, N, K)`` bool, True where the point was tracked and the
            displacement is plausible.
        visible: ``(B, N, K)`` bool, the raw ``pred_visibility`` (before the
            plausibility filter); kept for logging.
        horizons: the horizon indices these tensors were built from.
    """

    flow: Tensor
    valid: Tensor
    visible: Tensor
    horizons: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.horizons)


def build_flow_targets(
    tracks: Tensor,
    visibility: Tensor,
    *,
    horizons: Sequence[int],
    grid_hw: tuple[int, int],
    canvas_hw: tuple[int, int],
    max_disp_frac: float = DEFAULT_MAX_DISP_FRAC,
) -> FlowTargets:
    """Turn CoTracker output into grid-unit displacements.

    Args:
        tracks: ``(B, T, N, 2)`` pixel coordinates ``(x, y)`` per frame.
        visibility: ``(B, T, N)`` (a trailing ``(B, T, N, 1)`` is squeezed).
        horizons: pixel-frame indices ``k``; the target is ``track[k] - track[0]``.
        grid_hw: ``(H_grid, W_grid)``, e.g. ``(24, 20)``.
        canvas_hw: ``(H_px, W_px)`` of the frame the tracker ran on.

    Returns:
        :class:`FlowTargets` with ``flow`` in grid units and ``valid`` /
        ``visible`` masks of shape ``(B, N, K)``.
    """
    if tracks.dim() != 4 or tracks.shape[-1] != 2:
        raise ValueError(f"tracks must be (B, T, N, 2), got {tuple(tracks.shape)}.")
    if visibility.dim() == 4 and visibility.shape[-1] == 1:
        visibility = visibility[..., 0]
    if visibility.dim() != 3:
        raise ValueError(f"visibility must be (B, T, N), got {tuple(visibility.shape)}.")

    num_frames = int(tracks.shape[1])
    grid_h, grid_w = int(grid_hw[0]), int(grid_hw[1])
    canvas_h, canvas_w = int(canvas_hw[0]), int(canvas_hw[1])
    # Pixel stride between neighbouring grid cells. For 384x320 / 24x20 both
    # are 16, but keeping them separate means a non-square canvas still lands
    # in the same unit system on both axes.
    step_x = canvas_w / float(grid_w)
    step_y = canvas_h / float(grid_h)

    base = tracks[:, 0:1]  # (B, 1, N, 2)
    flows, valids, visibles = [], [], []
    for k in horizons:
        k = int(k)
        if k >= num_frames:
            raise ValueError(
                f"flow_group horizon {k} exceeds the {num_frames}-frame tracker output; "
                "horizons index pixel frames of the window, so max is T-1."
            )
        disp = tracks[:, k] - base[:, 0]  # (B, N, 2)
        flow = torch.stack([disp[..., 0] / step_x, disp[..., 1] / step_y], dim=-1)
        vis = visibility[:, k].to(dtype=torch.bool)
        mag_px = disp.norm(dim=-1)
        max_px = float(max_disp_frac) * min(canvas_h, canvas_w)
        plausible = mag_px <= max_px
        flows.append(flow)
        visibles.append(vis)
        valids.append(vis & plausible)

    return FlowTargets(
        flow=torch.stack(flows, dim=2),  # (B, N, K, 2)
        valid=torch.stack(valids, dim=2),
        visible=torch.stack(visibles, dim=2),
        horizons=tuple(int(h) for h in horizons),
    )


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def flow_group_epe_loss(
    predictions: Sequence[Tensor],
    targets: FlowTargets,
    *,
    layer_weights: Optional[Sequence[float]] = None,
    static_threshold_px: float = DEFAULT_STATIC_THRESHOLD_PX,
    pixel_stride: float = 16.0,
    loss_scale: float = 1.0,
    per_view_motion_weight: bool = False,
    grid_hw: tuple[int, int] = DEFAULT_QUERY_GRID_HW,
) -> tuple[Tensor, list[Tensor], dict]:
    """Motion-weighted L1 endpoint error across the readout layers.

    Args:
        predictions: one ``(B, N, 2K)`` tensor per readout layer.
        targets: output of :func:`build_flow_targets`.
        layer_weights: per-layer weight (defaults to uniform).
        static_threshold_px: cells whose *every* horizon is below this are kept
            in the loss (they must be predicted as zero) but are not upweighted.
        pixel_stride: grid-unit -> pixel conversion, only used to apply
            ``static_threshold_px`` in the same units as the model target.
        loss_scale: constant that matches the depth arm's step-0 gradient norm.

    Returns:
        ``(loss, per_layer_losses, metrics)``. ``metrics`` carries the numbers
        that actually decide whether this head learned anything — see the
        ``zero_baseline`` entry: if ``epe`` cannot beat it, the auxiliary head
        is not wired up regardless of what the loss curve looks like.
    """
    flow = targets.flow  # (B, N, K, 2)
    valid = targets.valid  # (B, N, K)
    if flow.dim() != 4 or flow.shape[-1] != 2:
        raise ValueError(f"targets.flow must be (B, N, K, 2), got {tuple(flow.shape)}.")

    num_layers = len(predictions)
    if num_layers == 0:
        raise ValueError("flow_group_epe_loss requires at least one readout layer.")
    weights = tuple(float(w) for w in layer_weights) if layer_weights is not None else (1.0,) * num_layers
    if len(weights) != num_layers:
        raise ValueError(f"layer_weights has {len(weights)} entries but got {num_layers} predictions.")

    # Motion weights are target statistics: never let them carry gradient.
    mag = flow.norm(dim=-1).detach()  # (B, N, K)
    if per_view_motion_weight:
        from openwam.model.video_backbone.multiview_canvas import (
            LCanvasLayout,
            compute_per_view_motion_weights,
        )

        w = compute_per_view_motion_weights(
            mag,
            layout=LCanvasLayout(grid_hw=grid_hw),
            static_threshold_px=static_threshold_px,
            pixel_stride=pixel_stride,
        )
    else:
        mean_mag = mag.mean().clamp(min=1e-6)
        motion_w = (mag / mean_mag).clamp(max=5.0)
        static = (mag * float(pixel_stride)) < float(static_threshold_px)
        w = torch.where(static, torch.ones_like(motion_w), motion_w)

    denom = valid.float().sum().clamp(min=1.0)

    per_layer: list[Tensor] = []
    for pred, layer_w in zip(predictions, weights, strict=True):
        pred = _as_bnk2(pred, flow.shape[1], flow.shape[2])
        err = (pred - flow).abs().sum(dim=-1)  # (B, N, K) L1 over (dx, dy)
        per_layer.append(layer_w * (err * w * valid.float()).sum() / denom)

    total = torch.stack(per_layer).mean() * float(loss_scale)

    with torch.no_grad():
        last = _as_bnk2(predictions[-1].detach(), flow.shape[1], flow.shape[2])
        metrics = _flow_metrics(last, flow, valid, targets.visible, targets.horizons)
    return total, per_layer, metrics


def _as_bnk2(pred: Tensor, num_tokens: int, num_horizons: int) -> Tensor:
    """Coerce a readout output to ``(B, N, K, 2)``.

    The heads emit ``(B, N, 2K)``; reshaping here (instead of at the call site)
    keeps every plugin free to pick its own channel layout as long as
    ``teacher_dim == 2 * len(horizons)``.
    """
    if pred.dim() == 4 and pred.shape[-1] == 2:
        return pred
    expected = (pred.shape[0], num_tokens, num_horizons * 2)
    if tuple(pred.shape) != expected:
        raise ValueError(
            f"flow_group prediction shape {tuple(pred.shape)} cannot be reshaped to "
            f"(B, {num_tokens}, {num_horizons}, 2); expected {expected}. "
            "Check flow_group.horizons against the readout width."
        )
    return pred.view(pred.shape[0], num_tokens, num_horizons, 2)


def _flow_metrics(pred: Tensor, flow: Tensor, valid: Tensor, visible: Tensor, horizons: Sequence[int]) -> dict:
    """Diagnostics that do not participate in the loss."""
    valid_f = valid.float()
    denom = valid_f.sum(dim=(0, 1)).clamp(min=1.0)  # (K,)
    epe = ((pred - flow).norm(dim=-1) * valid_f).sum(dim=(0, 1)) / denom
    zero = (flow.norm(dim=-1) * valid_f).sum(dim=(0, 1)) / denom
    pred_mag = (pred.norm(dim=-1) * valid_f).sum(dim=(0, 1)) / denom
    tgt_mag = zero
    stats: dict = {
        "epe": epe.mean().item(),
        "zero_baseline": zero.mean().item(),
        "ratio": (pred_mag.mean() / tgt_mag.mean().clamp(min=1e-6)).item(),
        "visible_ratio": visible.float().mean().item(),
        "valid_ratio": valid_f.mean().item(),
    }
    for i, k in enumerate(horizons):
        stats[f"epe_h{k}"] = epe[i].item()
    return stats


__all__ = [
    "DEFAULT_HORIZONS",
    "FlowGroupSpec",
    "FlowGroupStream",
    "FlowTargets",
    "build_flow_targets",
    "flow_group_epe_loss",
    "flow_group_spec_from_config",
]
