"""GeMo-WAM (MyGe-WAM flagship): Shared-slot Geometry + Motion unified aux stream (Proposal P03).

Unifies the complementary physical priors of ``depth_group`` (DA3 3D geometry of
the future state) and ``flow_group`` (CoTracker3 multi-horizon 2D dynamics across
``t=2,4,6,8``) on the **exact same 480 spatial query slots** — adding zero extra
attention sequence length to the MoT trunk — combined with:

1. **P02 View-Decoupled Teachers** (``per_view_canvas=True``, ``per_view_motion_weight=True``)
2. **P02 Wan-Native 3D Spatial RoPE** (``rope_mode="spatial_3d"``)
3. **Adaptive EMA Loss Balancing** (:class:`GeMoLossBalancer`) so geometry and
   motion maintain stable relative supervision pressure on the shared trunk
4. **Video-Prior Training + Zero-Mismatch 1-Frame Fast Inference**:
   Under ``timestep_mode="inherit"`` (``lv1``) the model trains with full video
   flow-matching (preserving Wan2.2-5B's pretrained dynamics prior), while
   ``fast_inference_first_frame_only=True`` drops the 8 future video frames at
   ``eval()`` time with zero attention mismatch for ActionDiT (because
   ``build_depth_group_attention_mask`` isolates Action from future video).

Pure-Python balancer math lives at top level (no eager torch dependency at
import for the balancer helper) while Torch stream/loss classes are guarded cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence


DEFAULT_GEMO_HORIZONS: tuple[int, ...] = (2, 4, 6, 8)
DEFAULT_GEMO_READOUT_LAYERS: tuple[int, ...] = (14, 19, 24, 29)


class GeMoLossBalancer:
    """EMA loss-scale balancer between geometry (DA3) and motion (CoTracker3) losses.

    Maintains detached exponential moving averages of the raw ``loss_depth`` and
    ``loss_flow`` magnitudes so that effective contributions stay proportional to
    ``(depth_weight, flow_weight)`` regardless of raw unit differences.
    Pure Python (zero tensor graph side effects).
    """

    def __init__(
        self,
        *,
        depth_weight: float = 1.0,
        flow_weight: float = 1.0,
        decay: float = 0.99,
        eps: float = 1e-6,
        enabled: bool = True,
    ) -> None:
        if depth_weight < 0.0 or flow_weight < 0.0:
            raise ValueError("depth_weight and flow_weight must be non-negative.")
        if depth_weight == 0.0 and flow_weight == 0.0:
            raise ValueError("At least one of depth_weight or flow_weight must be positive.")
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"decay must lie in [0, 1), got {decay}.")
        self.depth_weight = float(depth_weight)
        self.flow_weight = float(flow_weight)
        self.decay = float(decay)
        self.eps = float(eps)
        self.enabled = bool(enabled)
        self.ema_depth: float | None = None
        self.ema_flow: float | None = None

    def state_dict(self) -> dict[str, float | None]:
        """Serialize EMA state for checkpoint save/resume continuity."""
        return {"ema_depth": self.ema_depth, "ema_flow": self.ema_flow}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore EMA state from a checkpoint dict (ignores None / negative sentinels)."""
        ed = state.get("ema_depth")
        ef = state.get("ema_flow")
        self.ema_depth = float(ed) if (ed is not None and float(ed) > 0.0) else None
        self.ema_flow = float(ef) if (ef is not None and float(ef) > 0.0) else None

    def update_and_get_scales(self, raw_depth: float, raw_flow: float) -> tuple[float, float]:
        """Update EMAs with detached scalar losses and return ``(scale_depth, scale_flow)``."""
        d_val = max(float(raw_depth), self.eps)
        f_val = max(float(raw_flow), self.eps)
        if not self.enabled:
            return (self.depth_weight, self.flow_weight)

        if self.ema_depth is None:
            self.ema_depth = d_val
            self.ema_flow = f_val
        else:
            self.ema_depth = self.decay * self.ema_depth + (1.0 - self.decay) * d_val
            self.ema_flow = self.decay * self.ema_flow + (1.0 - self.decay) * f_val

        # Anchor total scale to geometric mean so overall gradient magnitude stays smooth
        assert self.ema_depth is not None and self.ema_flow is not None
        anchor = (self.ema_depth * self.ema_flow) ** 0.5
        total_w = self.depth_weight + self.flow_weight
        scale_depth = (self.depth_weight / total_w) * (anchor / max(self.ema_depth, self.eps)) * 2.0
        scale_flow = (self.flow_weight / total_w) * (anchor / max(self.ema_flow, self.eps)) * 2.0
        return (scale_depth, scale_flow)


def _build_torch_gemo_symbols():
    """Construct Torch-backed GeMo classes (called at import when torch is available)."""
    import torch
    from torch import Tensor, nn

    from openwam.model.architectures.dual_system.depth_group import (
        DA3_LARGE_TEACHER_LAYERS,
        DEFAULT_NUM_QUERY_TOKENS,
        DEFAULT_QUERY_GRID_HW,
        DepthGroupQueryStream,
        DepthGroupReadout,
        DepthGroupSpec,
        _read_teacher_config,
        resolve_readout_layers,
    )
    from openwam.model.architectures.dual_system.depth_group_loss import depth_group_distill_loss
    from openwam.model.architectures.dual_system.flow_group import (
        DEFAULT_MAX_DISP_FRAC,
        DEFAULT_STATIC_THRESHOLD_PX,
        FlowTargets,
        flow_group_epe_loss,
    )

    @dataclass(frozen=True)
    class GeMoGroupSpec(DepthGroupSpec):
        """Configuration for the unified Geometry + Motion auxiliary stream (P03)."""

        # P02 defaults on for GeMo-WAM flagship
        inference_noise_mode: str = "fixed"
        rope_mode: str = "spatial_3d"
        rope_temporal_index: float = 1.0
        per_view_canvas: bool = True

        # Motion head config
        horizons: tuple[int, ...] = DEFAULT_GEMO_HORIZONS
        flow_teacher: str = "cotracker3_offline"
        flow_teacher_ckpt: Optional[str] = None
        flow_teacher_code_root: Optional[str] = None
        static_threshold_px: float = DEFAULT_STATIC_THRESHOLD_PX
        max_disp_frac: float = DEFAULT_MAX_DISP_FRAC
        per_view_motion_weight: bool = True
        #: E3.3 opt-in: predict 3K pseudo-3D scene flow (dx_grid, dy_grid, dlog_z)
        #: instead of 2K 2D optical flow (False = standard 2D GeMo).
        use_pseudo_3d_flow: bool = False
        scene_flow_z_weight: float = 1.0
        #: P06 opt-in: multi-horizon keyframe 3D geometry indices (e.g. (4, 8)).
        #: Empty tuple () keeps standard single-frame DA3 at t=T with zero extra params (R1).
        temporal_keyframe_indices: tuple[int, ...] = ()
        temporal_delta_weight: float = 0.5

        # Joint loss weighting & EMA balancing
        depth_weight: float = 1.0
        flow_weight: float = 1.0
        depth_loss_scale: float = 1.0
        flow_loss_scale: float = 1.0
        ema_balance: bool = True
        ema_decay: float = 0.99
        loss_scale: float = 1.0

        # FastWAM x GeMo inference optimization: drop future video frames at eval()
        fast_inference_first_frame_only: bool = True

        def __post_init__(self) -> None:
            super().__post_init__()
            horizons = tuple(int(h) for h in self.horizons)
            if not horizons or any(h <= 0 for h in horizons) or tuple(sorted(set(horizons))) != horizons:
                raise ValueError(f"gemo_group.horizons must be unique increasing positive ints, got {horizons}.")
            if float(self.loss_scale) <= 0.0:
                raise ValueError(f"gemo_group.loss_scale must be positive, got {self.loss_scale!r}.")
            if float(self.depth_weight) < 0.0 or float(self.flow_weight) < 0.0:
                raise ValueError("depth_weight and flow_weight must be non-negative.")
            if float(self.depth_weight) == 0.0 and float(self.flow_weight) == 0.0:
                raise ValueError("At least one of depth_weight or flow_weight must be positive.")
            object.__setattr__(self, "horizons", horizons)
            kfs = tuple(int(k) for k in self.temporal_keyframe_indices)
            if kfs:
                from openwam.model.architectures.dual_system.temporal_geometry import TemporalGeometrySpec

                TemporalGeometrySpec(keyframe_indices=kfs, delta_loss_weight=self.temporal_delta_weight)
            object.__setattr__(self, "temporal_keyframe_indices", kfs)

        @property
        def flow_channels(self) -> int:
            return (3 if self.use_pseudo_3d_flow else 2) * len(self.horizons)

    class GeMoGroupStream(nn.Module):
        """One shared 480-slot query stream + dual readout heads (Geometry + Motion)."""

        def __init__(
            self,
            spec: GeMoGroupSpec = GeMoGroupSpec(),
            *,
            query_init_std: float = 0.02,
            slot_pe_init_std: float = 0.02,
        ) -> None:
            super().__init__()
            self.spec = spec
            self.query_stream = DepthGroupQueryStream(
                num_query_tokens=spec.num_query_tokens,
                dim=spec.dim,
                query_init_std=query_init_std,
                slot_pe_init_std=slot_pe_init_std,
                noise_std=spec.noise_std,
                inference_noise_mode=spec.inference_noise_mode,
                slot_pe=spec.slot_pe,
                num_views=1,
                grid_h=spec.grid_h,
                grid_w=spec.grid_w,
            )
            self.depth_readout = DepthGroupReadout(
                spec.readout_layers,
                dim=spec.dim,
                teacher_dim=spec.teacher_dim,
                readout=spec.readout,
            )
            self.flow_readout = DepthGroupReadout(
                spec.readout_layers,
                dim=spec.dim,
                teacher_dim=spec.flow_channels,
                readout=spec.readout,
            )
            if len(spec.temporal_keyframe_indices) >= 2:
                # Earlier keyframes (t < T) get dedicated linear heads; final keyframe reuses depth_readout.
                self.temporal_depth_readouts: Optional[nn.ModuleList] = nn.ModuleList(
                    [
                        DepthGroupReadout(
                            spec.readout_layers,
                            dim=spec.dim,
                            teacher_dim=spec.teacher_dim,
                            readout=spec.readout,
                        )
                        for _ in range(len(spec.temporal_keyframe_indices) - 1)
                    ]
                )
            else:
                self.temporal_depth_readouts = None
            gate_mode = str(getattr(spec, "aux_gate_mode", "none"))
            if gate_mode != "none":
                from openwam.model.architectures.dual_system.repr_gate import AuxRepresentationGate

                self.aux_gate: Optional[nn.Module] = AuxRepresentationGate(
                    mode=gate_mode,
                    grid_hw=(spec.grid_h, spec.grid_w),
                    init_alpha=float(getattr(spec, "aux_gate_init_alpha", 0.0)),
                )
            else:
                self.aux_gate = None
            if bool(getattr(spec, "action_aux_residual_gate", False)):
                n_layers = max(int(getattr(spec, "num_trunk_layers", 30)), max(spec.readout_layers) + 1)
                self.action_aux_gate_alpha: Optional[nn.Parameter] = nn.Parameter(torch.zeros(n_layers))
            else:
                self.action_aux_gate_alpha = None
            bridge_rank = int(getattr(spec, "action_aux_bridge_rank", 0) or 0)
            if bridge_rank > 0:
                from openwam.model.architectures.dual_system.aux_action_bridge import AuxActionBridgeStack

                n_layers = max(int(getattr(spec, "num_trunk_layers", 30)), max(spec.readout_layers) + 1)
                start_l = int(getattr(spec, "aux_injection_start_layer", 0) or 0)
                self.aux_action_bridge: Optional[nn.Module] = AuxActionBridgeStack(
                    num_layers=n_layers,
                    start_layer=start_l,
                    dim=spec.dim,
                    rank=bridge_rank,
                )
            else:
                self.aux_action_bridge = None

        @property
        def num_query_tokens(self) -> int:
            return self.query_stream.num_query_tokens

        def build_tokens(
            self,
            batch_size: int,
            device: torch.device,
            dtype: torch.dtype,
            *,
            generator: Optional[torch.Generator] = None,
            add_noise: Optional[bool] = None,
            context: Optional[Tensor] = None,
            context_mask: Optional[Tensor] = None,
        ) -> Tensor:
            tokens = self.query_stream(batch_size, device, dtype, generator=generator, add_noise=add_noise)
            if self.aux_gate is not None:
                tokens = self.aux_gate(tokens, context=context, context_mask=context_mask)
            return tokens

        def predict(self, hidden_by_layer: Mapping[int, Tensor]) -> dict[str, object]:
            depth_last = self.depth_readout(hidden_by_layer)
            out: dict[str, object] = {
                "depth": depth_last,
                "flow": self.flow_readout(hidden_by_layer),
            }
            if self.temporal_depth_readouts is not None:
                out["depth_keyframes"] = [head(hidden_by_layer) for head in self.temporal_depth_readouts] + [depth_last]
            return out

    def gemo_group_spec_from_config(
        cfg: Optional[Mapping[str, object]],
        *,
        num_trunk_layers: Optional[int] = None,
        trunk_dim: Optional[int] = None,
    ) -> Optional[GeMoGroupSpec]:
        """Build a :class:`GeMoGroupSpec` from ``cfg["gemo_group"]``, or ``None`` (R1)."""
        if not cfg:
            return None
        block = cfg.get("gemo_group")
        if not block or not bool(block.get("enable", False)):
            return None

        grid = block.get("grid_hw")
        if grid is not None and len(tuple(grid)) != 2:
            raise ValueError(f"gemo_group.grid_hw must be a (h, w) pair, got {grid!r}.")
        grid_h = int(grid[0]) if grid else DEFAULT_QUERY_GRID_HW[0]
        grid_w = int(grid[1]) if grid else DEFAULT_QUERY_GRID_HW[1]
        num_query_tokens = int(block.get("num_query_tokens", grid_h * grid_w))

        teacher_cfg = _read_teacher_config(block.get("teacher_model"))
        if block.get("teacher_layers"):
            teacher_layers = tuple(int(l) for l in block["teacher_layers"])
        elif teacher_cfg is not None and teacher_cfg.get("out_layers"):
            teacher_layers = tuple(int(l) for l in teacher_cfg["out_layers"])[-len(DA3_LARGE_TEACHER_LAYERS) :]
        else:
            teacher_layers = DA3_LARGE_TEACHER_LAYERS

        if block.get("teacher_dim"):
            teacher_dim_resolved = int(block["teacher_dim"])
        elif teacher_cfg is not None and teacher_cfg.get("dim_in"):
            teacher_dim_resolved = int(teacher_cfg["dim_in"])
        else:
            teacher_dim_resolved = 2048

        readout_layers = block.get("readout_layers")
        if readout_layers:
            resolved_readout = tuple(int(l) for l in readout_layers)
        elif num_trunk_layers is not None:
            resolved_readout = resolve_readout_layers(teacher_layers, int(num_trunk_layers))
        else:
            resolved_readout = DEFAULT_GEMO_READOUT_LAYERS

        horizons = block.get("horizons")
        horizons = tuple(int(h) for h in horizons) if horizons else DEFAULT_GEMO_HORIZONS

        dim_cfg = block.get("dim")
        trunk_dim_resolved = int(dim_cfg) if dim_cfg else int(trunk_dim or 3072)

        return GeMoGroupSpec(
            num_query_tokens=num_query_tokens,
            grid_h=grid_h,
            grid_w=grid_w,
            dim=trunk_dim_resolved,
            teacher_dim=teacher_dim_resolved,
            teacher_layers=teacher_layers,
            readout_layers=resolved_readout,
            readout=str(block.get("readout", "linear")),
            timestep_mode=str(block.get("timestep_mode", "inherit")),
            noise_std=float(block.get("noise_std", 0.5)),
            inference_noise_mode=str(block.get("inference_noise_mode", "fixed")),
            slot_pe=bool(block.get("slot_pe", True)),
            rope_theta=float(block.get("rope_theta", 10000.0)),
            rope_mode=str(block.get("rope_mode", "spatial_3d")),
            rope_temporal_index=float(block.get("rope_temporal_index", 1.0)),
            per_view_canvas=bool(block.get("per_view_canvas", True)),
            aux_gate_mode=str(block.get("aux_gate_mode", "none")),
            aux_gate_init_alpha=float(block.get("aux_gate_init_alpha", 0.0)),
            aux_sees_action=bool(block.get("aux_sees_action", True)),
            action_aux_residual_gate=bool(block.get("action_aux_residual_gate", False)),
            num_trunk_layers=int(num_trunk_layers or block.get("num_trunk_layers", 30)),
            aux_injection_start_layer=int(block.get("aux_injection_start_layer", 0)),
            action_sees_future_video=bool(block.get("action_sees_future_video", False)),
            future_video_sees_aux=bool(block.get("future_video_sees_aux", True)),
            future_video_drop_prob=float(block.get("future_video_drop_prob", 0.0)),
            action_aux_gate_scale=float(block.get("action_aux_gate_scale", 1.0)),
            student_ood_aug_prob=float(block.get("student_ood_aug_prob", 0.0)),
            student_ood_future_blur_prob=float(block.get("student_ood_future_blur_prob", 0.0)),
            action_aux_bridge_rank=int(block.get("action_aux_bridge_rank", 0) or 0),
            high_noise_future_video_prob=float(block.get("high_noise_future_video_prob", 0.0)),
            high_noise_future_video_min_sigma=float(block.get("high_noise_future_video_min_sigma", 0.85)),
            direct_video_repa=bool(block.get("direct_video_repa", False)),
            student_ood_rich_dr=bool(block.get("student_ood_rich_dr", False)),
            student_ood_clutter_prob=float(block.get("student_ood_clutter_prob", -1.0)),
            student_ood_blur_prob=float(block.get("student_ood_blur_prob", -1.0)),
            b0_anchor_action_weight=float(block.get("b0_anchor_action_weight", 0.0)),
            b0_anchor_video_weight=float(block.get("b0_anchor_video_weight", 0.0)),
            horizons=horizons,
            flow_teacher=str(block.get("flow_teacher", "cotracker3_offline")),
            flow_teacher_ckpt=block.get("flow_teacher_ckpt"),
            flow_teacher_code_root=block.get("flow_teacher_code_root"),
            static_threshold_px=float(block.get("static_threshold_px", DEFAULT_STATIC_THRESHOLD_PX)),
            max_disp_frac=float(block.get("max_disp_frac", DEFAULT_MAX_DISP_FRAC)),
            per_view_motion_weight=bool(block.get("per_view_motion_weight", True)),
            use_pseudo_3d_flow=bool(block.get("use_pseudo_3d_flow", False)),
            scene_flow_z_weight=float(block.get("scene_flow_z_weight", 1.0)),
            temporal_keyframe_indices=tuple(int(k) for k in (block.get("temporal_keyframe_indices") or ())),
            temporal_delta_weight=float(block.get("temporal_delta_weight", 0.5)),
            depth_weight=float(block.get("depth_weight", 1.0)),
            flow_weight=float(block.get("flow_weight", 1.0)),
            depth_loss_scale=float(block.get("depth_loss_scale", 1.0)),
            flow_loss_scale=float(block.get("flow_loss_scale", 1.0)),
            ema_balance=bool(block.get("ema_balance", True)),
            ema_decay=float(block.get("ema_decay", 0.99)),
            loss_scale=float(block.get("loss_scale", 1.0)),
            fast_inference_first_frame_only=bool(block.get("fast_inference_first_frame_only", True)),
        )

    def gemo_group_combined_loss(
        depth_predictions: Sequence[Tensor],
        depth_targets: Sequence[Tensor],
        flow_predictions: Sequence[Tensor],
        flow_targets: FlowTargets,
        *,
        spec: GeMoGroupSpec,
        pixel_stride: float = 16.0,
        balancer: Optional[GeMoLossBalancer] = None,
        depth_predictions_by_keyframe: Optional[Sequence[Sequence[Tensor]]] = None,
        depth_targets_by_keyframe: Optional[Sequence[Sequence[Tensor]]] = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Combine DA3 geometry distillation + CoTracker3 motion EPE on shared 480 slots."""
        tgeom_metrics: dict[str, float] = {}
        if depth_predictions_by_keyframe is not None and depth_targets_by_keyframe is not None:
            from openwam.model.architectures.dual_system.temporal_geometry import temporal_geometry_distill_loss

            loss_depth_raw, tgeom_metrics = temporal_geometry_distill_loss(
                depth_predictions_by_keyframe,
                depth_targets_by_keyframe,
                layer_weights=spec.layer_weights,
                delta_loss_weight=spec.temporal_delta_weight,
            )
        else:
            loss_depth_raw, _ = depth_group_distill_loss(
                depth_predictions,
                depth_targets,
                layer_weights=spec.layer_weights,
            )
        loss_depth = loss_depth_raw * float(spec.depth_loss_scale)

        if spec.use_pseudo_3d_flow:
            from openwam.model.architectures.dual_system.scene_flow_3d import scene_flow_3d_loss

            loss_flow_raw, flow_metrics = scene_flow_3d_loss(
                flow_predictions,
                flow_targets,
                layer_weights=spec.layer_weights,
                z_weight=spec.scene_flow_z_weight,
                loss_scale=spec.flow_loss_scale,
            )
        else:
            loss_flow_raw, _, flow_metrics = flow_group_epe_loss(
                flow_predictions,
                flow_targets,
                layer_weights=spec.layer_weights,
                static_threshold_px=spec.static_threshold_px,
                pixel_stride=pixel_stride,
                loss_scale=spec.flow_loss_scale,
                per_view_motion_weight=spec.per_view_motion_weight,
                grid_hw=(spec.grid_h, spec.grid_w),
            )

        if balancer is not None:
            s_depth, s_flow = balancer.update_and_get_scales(
                float(loss_depth.detach().item()),
                float(loss_flow_raw.detach().item()),
            )
        else:
            s_depth, s_flow = float(spec.depth_weight), float(spec.flow_weight)

        total = (s_depth * loss_depth + s_flow * loss_flow_raw) * float(spec.loss_scale)
        metrics: dict[str, float] = {
            "depth_raw": float(loss_depth.detach().item()),
            "flow_raw": float(loss_flow_raw.detach().item()),
            "scale_depth": float(s_depth),
            "scale_flow": float(s_flow),
        }
        for k, v in flow_metrics.items():
            metrics[f"flow_{k}"] = float(v)
        for k, v in tgeom_metrics.items():
            metrics[k] = float(v)
        return total, metrics

    return GeMoGroupSpec, GeMoGroupStream, gemo_group_spec_from_config, gemo_group_combined_loss


try:  # Allow importing GeMoLossBalancer in torch-free local stdlib verification
    (
        GeMoGroupSpec,
        GeMoGroupStream,
        gemo_group_spec_from_config,
        gemo_group_combined_loss,
    ) = _build_torch_gemo_symbols()
except ImportError:  # pragma: no cover - non-torch stdlib environment
    GeMoGroupSpec = None  # type: ignore[assignment]
    GeMoGroupStream = None  # type: ignore[assignment]
    gemo_group_spec_from_config = None  # type: ignore[assignment]
    gemo_group_combined_loss = None  # type: ignore[assignment]


__all__ = [
    "DEFAULT_GEMO_HORIZONS",
    "DEFAULT_GEMO_READOUT_LAYERS",
    "GeMoGroupSpec",
    "GeMoGroupStream",
    "GeMoLossBalancer",
    "gemo_group_combined_loss",
    "gemo_group_spec_from_config",
]
