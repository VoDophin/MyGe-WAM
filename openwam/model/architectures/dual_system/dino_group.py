"""Semantic-group arm: config + student-side stream (aux_stream plugin #3).

This is the third plugin on the same skeleton as the depth and flow arms. It
reuses ``DepthGroupStream`` and ``DepthGroupReadout`` unchanged - the query
tokens, slot PE, RoPE, attention mask, trunk injection and ``t=0`` pinning are
all shared code. What differs from the depth arm is exactly three things:

======  ==================  =========================  ==========================
        depth arm           flow arm                   semantic arm (this file)
======  ==================  =========================  ==========================
teacher DA3 (geometry)      CoTracker3 (motion)        DINOv3 (semantics)
input   last frame          whole 33-frame window      last frame
target  (B,480,2048)        (B,480,4,2)=8 channels     (B,480,768)
loss    cos + LN-MSE        motion-weighted L1 EPE     cos + LN-MSE + VICReg
======  ==================  =========================  ==========================

Because the depth and semantic arms differ *only* in the feature space, they
form the cleanest single-variable comparison in the whole matrix: same frame
source, same loss family, same readout structure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

from openwam.model.architectures.dual_system.depth_group import (
    DEFAULT_QUERY_GRID_HW,
    DepthGroupSpec,
    DepthGroupStream,
    resolve_readout_layers,
)
from openwam.model.architectures.dual_system.dino_group_loss import (
    DEFAULT_COV_WEIGHT,
    DEFAULT_VAR_WEIGHT,
)
from openwam.model.video_backbone.dinov3_teacher_port import (
    DEFAULT_CANVAS_HW,
    DEFAULT_DINOV3_MODEL,
    DEFAULT_DINOV3_TAPS,
)

#: Teacher taps used when the config omits ``teacher_layers``.
DEFAULT_DINO_TAPS = DEFAULT_DINOV3_TAPS
#: Readout taps paired one-to-one with :data:`DEFAULT_DINO_TAPS`.
DEFAULT_DINO_READOUT_LAYERS = (19, 24, 29)
#: ViT-B/16 feature width; ViT-L/16 would be 1024.
DEFAULT_DINO_TEACHER_DIM = 768


@dataclass(frozen=True)
class DinoGroupSpec(DepthGroupSpec):
    """Configuration for the semantic auxiliary stream.

    Every field name is inherited from :class:`DepthGroupSpec` except the
    teacher-specific additions, so the MoT driver, ``inject_depth_group_tokens``
    and ``DepthGroupReadout`` need no knowledge of which plugin is active.
    """

    teacher_dim: int = DEFAULT_DINO_TEACHER_DIM
    teacher_layers: tuple[int, ...] = DEFAULT_DINO_TAPS
    readout_layers: tuple[int, ...] = DEFAULT_DINO_READOUT_LAYERS
    #: Teacher family tag (informational; the port class is chosen by the arm).
    teacher: str = "dinov3"
    #: Feed the window's **last** frame, exactly like the depth arm. Reading
    #: ``t=0`` would turn the task into "copy your input".
    use_last_frame: bool = True
    #: ``timm`` model id. The ``facebook/*`` repos are gated; timm's re-publish
    #: is not, so timm is the default path.
    teacher_model: str = DEFAULT_DINOV3_MODEL
    #: Directory prepended to ``sys.path`` so an out-of-env timm install works.
    timm_path: Optional[str] = None
    #: Pixel canvas the teacher is fed; must equal ``grid_hw * patch_size``.
    canvas_hw: tuple[int, int] = DEFAULT_CANVAS_HW
    #: Anti-collapse weights (see :mod:`dino_group_loss`).
    var_weight: float = DEFAULT_VAR_WEIGHT
    cov_weight: float = DEFAULT_COV_WEIGHT
    #: Apply VICReg anti-collapse across every readout layer (not just the last).
    regularize_all_layers: bool = True
    #: Layer-normalise raw DINOv3 block targets onto unit scale before loss/metrics.
    normalize_targets: bool = False
    #: Constant folded into the loss so two arms with the same ``lambda``
    #: produce a comparable step-0 gradient norm on the trunk.
    loss_scale: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.teacher_layers) != len(self.readout_layers):
            raise ValueError(
                f"semantic-group arm needs one readout head per teacher tap: "
                f"teacher_layers={self.teacher_layers} vs readout_layers={self.readout_layers}."
            )
        if self.teacher_dim <= 0:
            raise ValueError(f"teacher_dim must be positive, got {self.teacher_dim!r}.")
        if float(self.loss_scale) <= 0.0:
            raise ValueError(f"loss_scale must be positive, got {self.loss_scale!r}.")
        if float(self.var_weight) < 0.0 or float(self.cov_weight) < 0.0:
            raise ValueError("var_weight / cov_weight must be non-negative.")

        # ``DepthGroupSpec`` is frozen, so normalisation goes through object.__setattr__.
        object.__setattr__(self, "teacher_layers", tuple(int(t) for t in self.teacher_layers))
        object.__setattr__(self, "readout_layers", tuple(int(r) for r in self.readout_layers))
        object.__setattr__(self, "canvas_hw", (int(self.canvas_hw[0]), int(self.canvas_hw[1])))


class DinoGroupStream(DepthGroupStream):
    """Query tokens + readout heads for the semantic arm.

    Empty subclass on purpose: it exists so ``isinstance`` checks and log lines
    can say "dino", while the wiring stays single-sourced in the depth group.
    """


def dino_group_spec_from_config(
    cfg: Optional[Mapping[str, object]],
    *,
    num_trunk_layers: Optional[int] = None,
    trunk_dim: Optional[int] = None,
) -> Optional[DinoGroupSpec]:
    """Build a :class:`DinoGroupSpec` from ``cfg["dino_group"]``, or ``None``.

    Returns ``None`` (arm fully disabled, official path untouched) when the
    block is absent or ``enable`` is false.
    """
    if not cfg:
        return None
    block = cfg.get("dino_group")
    if not block:
        return None
    if not bool(block.get("enable", False)):
        return None

    grid = block.get("grid_hw")
    if grid is not None and len(tuple(grid)) != 2:
        raise ValueError(f"dino_group.grid_hw must be a (h, w) pair, got {grid!r}.")
    grid_h = int(grid[0]) if grid else DEFAULT_QUERY_GRID_HW[0]
    grid_w = int(grid[1]) if grid else DEFAULT_QUERY_GRID_HW[1]
    num_query_tokens = int(block.get("num_query_tokens", grid_h * grid_w))

    taps = block.get("teacher_layers") or block.get("taps")
    taps = tuple(int(t) for t in taps) if taps else DEFAULT_DINO_TAPS

    readout_layers = block.get("readout_layers")
    if readout_layers:
        resolved_readout = tuple(int(layer) for layer in readout_layers)
    elif num_trunk_layers is not None:
        resolved_readout = resolve_readout_layers(taps, int(num_trunk_layers))
    else:
        resolved_readout = DEFAULT_DINO_READOUT_LAYERS
    if len(resolved_readout) != len(taps):
        # Either the config was explicit and wrong, or the derivation collapsed
        # two taps onto one student layer; both break the 1:1 target pairing.
        raise ValueError(
            f"dino_group needs len(readout_layers) == len(teacher_layers): "
            f"{resolved_readout} vs {taps}. Set readout_layers explicitly."
        )

    dim_cfg = block.get("dim")
    trunk_dim_resolved = int(dim_cfg) if dim_cfg else int(trunk_dim or 3072)

    canvas = block.get("canvas_hw")
    canvas_hw = (int(canvas[0]), int(canvas[1])) if canvas else DEFAULT_CANVAS_HW

    return DinoGroupSpec(
        num_query_tokens=num_query_tokens,
        grid_h=grid_h,
        grid_w=grid_w,
        dim=trunk_dim_resolved,
        teacher_dim=int(block.get("teacher_dim", DEFAULT_DINO_TEACHER_DIM)),
        teacher_layers=taps,
        readout_layers=resolved_readout,
        readout=str(block.get("readout", "linear")),
        timestep_mode=str(block.get("timestep_mode", "zero")),
        noise_std=float(block.get("noise_std", 0.5)),
        inference_noise_mode=str(block.get("inference_noise_mode", "step")),
        slot_pe=bool(block.get("slot_pe", True)),
        rope_theta=float(block.get("rope_theta", 10000.0)),
        rope_mode=str(block.get("rope_mode", "1d")),
        rope_temporal_index=float(block.get("rope_temporal_index", 1.0)),
        per_view_canvas=bool(block.get("per_view_canvas", False)),
        aux_gate_mode=str(block.get("aux_gate_mode", "none")),
        aux_gate_init_alpha=float(block.get("aux_gate_init_alpha", 0.0)),
        aux_sees_action=bool(block.get("aux_sees_action", True)),
        action_aux_residual_gate=bool(block.get("action_aux_residual_gate", False)),
        num_trunk_layers=int(num_trunk_layers or block.get("num_trunk_layers", 30)),
        aux_injection_start_layer=int(block.get("aux_injection_start_layer", 0)),
        use_last_frame=bool(block.get("use_last_frame", True)),
        teacher=str(block.get("teacher", "dinov3")),
        teacher_model=str(block.get("teacher_model", DEFAULT_DINOV3_MODEL)),
        timm_path=block.get("timm_path"),
        canvas_hw=canvas_hw,
        var_weight=float(block.get("var_weight", DEFAULT_VAR_WEIGHT)),
        cov_weight=float(block.get("cov_weight", DEFAULT_COV_WEIGHT)),
        regularize_all_layers=bool(block.get("regularize_all_layers", True)),
        normalize_targets=bool(block.get("normalize_targets", False)),
        loss_scale=float(block.get("loss_scale", 1.0)),
    )


__all__ = [
    "DEFAULT_DINO_READOUT_LAYERS",
    "DEFAULT_DINO_TAPS",
    "DEFAULT_DINO_TEACHER_DIM",
    "DinoGroupSpec",
    "DinoGroupStream",
    "dino_group_spec_from_config",
]
