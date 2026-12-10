"""DualSystem joint self-attention architecture.

True joint attention (MMDiT / FastWAM MoT style): at every transformer
layer, the video and action backbones each compute Q/K/V independently
through ``pre_attn_at_layer``; :class:`DualSystemMoTDriver` concatenates the
two modalities, runs a single mixed self-attention, splits the result,
and feeds each slice back through ``post_attn_at_layer``.

The driver lives on ``self._mot_driver`` as a plain Python object with
no parameters; ``forward`` delegates the per-layer loop to it.
"""

from __future__ import annotations

import logging
import os
from typing import Callable, Optional, Tuple

import torch
from torch import Tensor

from openwam.model.action_backbone.separate_action_dit import ActionDiT
from openwam.model.architectures.base import BaseWAMArchitecture
from openwam.model.architectures.dual_system.depth_group import (
    DepthGroupSpec,
    DepthGroupStream,
    depth_group_spec_from_config,
    extract_depth_group_tokens,
    inject_depth_group_tokens,
)
from openwam.model.architectures.dual_system.depth_group_loss import (
    DepthGroupDistiller,
    depth_group_distill_loss,
)
from openwam.model.architectures.dual_system.flow_group import (
    FlowGroupSpec,
    FlowGroupStream,
    build_flow_targets,
    flow_group_epe_loss,
    flow_group_spec_from_config,
)
from openwam.model.architectures.dual_system.dino_group import (
    DinoGroupSpec,
    DinoGroupStream,
    dino_group_spec_from_config,
)
from openwam.model.architectures.dual_system.dino_group_loss import dino_group_distill_loss
from openwam.model.architectures.dual_system.gemo_group import (
    GeMoGroupSpec,
    GeMoGroupStream,
    GeMoLossBalancer,
    gemo_group_combined_loss,
    gemo_group_spec_from_config,
)
from openwam.model.architectures.dual_system.vjepa_group import (
    VjepaGroupSpec,
    VjepaGroupStream,
    pool_vjepa_latents_to_query_grid,
    vjepa_group_distill_loss,
    vjepa_group_spec_from_config,
)
from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
from openwam.model.architectures.registry import register_architecture
from openwam.model.architectures.utils.common import resolve_bridge_layers
from openwam.model.architectures.utils.mask_modes import ACTION_SEES_VIDEO
from openwam.model.compile_options import (
    as_bool,
    cfg_get,
    compile_enabled,
    section_enabled,
    self_attn_compile_cfg,
    torch_compile_kwargs,
)

logger = logging.getLogger(__name__)


@register_architecture(
    "dual_system_self_attn",
    status="supported",
    note="DualSystem joint self-attention: MoT-style mixed attention at every layer.",
    framework="dual_system",
    variant="joint_self_attn",
)
class DualSystemSelfAttnArchitecture(BaseWAMArchitecture):
    """DualSystem with true joint self-attention (FastWAM MoT pattern).

    Depth-group arm (v1.1, R-Q1/R-P1): when ``cfg["depth_group"].enable`` is
    true the architecture owns a :class:`DepthGroupStream` (3D query tokens +
    per-layer Linear readout heads) and, on every forward,

    1. pins the trunk timestep to 0 when ``timestep_mode == "zero"`` (R-TS),
    2. appends the 3D block to the video backbone's token stream so it shares
       the trunk's AdaLN / QKV / FFN (path 1),
    3. collects the 3D slice of ``hidden_states`` at ``readout_layers`` and
       projects it through the readout heads, exposing the result on
       :attr:`depth_group_predictions` for the distillation loss,
    4. strips the 3D block back out before ``finalize``.

    With the block disabled none of the above exists: no extra parameters, no
    extra compute, bit-identical to the official path (R1).
    """

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self._mot_driver: DualSystemMoTDriver | None = None
        self._mot_driver_kwargs: dict = {}
        self._compiled_mot_run_joint_loop: Optional[Callable[..., Tuple[object, object]]] = None
        self._compiled_mot_run_joint_loop_aux: Optional[Callable[..., Tuple[object, object]]] = None
        self.depth_group_spec: DepthGroupSpec | None = None
        self.depth_group_stream: DepthGroupStream | None = None
        self._depth_group_predictions: list[Tensor] | None = None
        self._depth_group_cfg: dict = {}
        # Flow-group arm (aux_stream plugin #2). Mutually exclusive with the
        # depth arm: both occupy the same 480 slots, the same mask and the same
        # four readout taps, so running both would just double the block.
        self.flow_group_spec: FlowGroupSpec | None = None
        self.flow_group_stream: FlowGroupStream | None = None
        self._flow_group_predictions: list[Tensor] | None = None
        self._flow_group_cfg: dict = {}
        self._flow_group_teacher_box: dict = {}
        self._flow_group_pixels_hw: tuple[int, int] | None = None
        # Semantic-group arm (aux_stream plugin #3). Also mutually exclusive with
        # the other two: it is the same 480 slots / mask / readout taps, only the
        # teacher and the target feature space differ.
        self.dino_group_spec: DinoGroupSpec | None = None
        self.dino_group_stream: DinoGroupStream | None = None
        self._dino_group_predictions: list[Tensor] | None = None
        self._dino_group_cfg: dict = {}
        self._dino_group_teacher_box: dict = {}
        # GeMo-WAM flagship arm (aux_stream plugin #4): unified Geometry + Motion
        # on shared 480 slots (Proposal P03). Mutually exclusive with single arms.
        self.gemo_group_spec: GeMoGroupSpec | None = None
        self.gemo_group_stream: GeMoGroupStream | None = None
        self._gemo_group_predictions: dict[str, list[Tensor]] | None = None
        self._gemo_group_cfg: dict = {}
        self._gemo_group_teacher_box: dict = {}
        self._gemo_group_balancer: GeMoLossBalancer | None = None
        self._gemo_group_pixels_hw: tuple[int, int] | None = None
        # V-JEPA 2.1 implicit spatiotemporal distillation arm (aux_stream plugin #5 / P05).
        self.vjepa_group_spec: VjepaGroupSpec | None = None
        self.vjepa_group_stream: VjepaGroupStream | None = None
        self._vjepa_group_predictions: list[Tensor] | None = None
        self._vjepa_group_cfg: dict = {}
        self._vjepa_group_teacher_box: dict = {}
        # The frozen DA3 teacher is ~1.6 GB and must never reach a training
        # checkpoint nor the B0 loader's key set, so it is deliberately kept
        # out of the nn.Module tree (a plain dict attribute is not registered).
        self._depth_group_teacher_box: dict = {}
        if cfg is None:
            return
        if self.video_backbone is not None:
            cfg = dict(cfg) if isinstance(cfg, dict) else {k: v for k, v in cfg.items()}
            cfg.setdefault("num_dit_layers", self.video_backbone.num_layers)
            cfg.setdefault("video_dim", self.video_backbone.dim)
            cfg.setdefault("num_heads", self.video_backbone.num_heads)
            cfg.setdefault("attn_head_dim", self.video_backbone.head_dim)
        bl = resolve_bridge_layers(cfg)
        video_dim = self._resolve_video_dim(cfg)
        # Default the action-side raw context width to the loaded backbone's
        # text_dim (Wan T5-XXL=4096, Cosmos-Predict2.5=1024); explicit cfg/CLI
        # still wins. Falls back to 4096 when the backbone doesn't expose it.
        _vb_text_dim = getattr(self.video_backbone, "text_dim", None)
        text_dim = int(self._cfg_get(cfg, "text_dim", _vb_text_dim or 4096))
        self._init_proprio_context(cfg, text_dim=text_dim)

        # FastWAM-Joint compat: action residual hidden_dim may differ from
        # video_dim. The MoT driver only requires num_heads / attn_head_dim
        # parity (validated at DualSystemMoTDriver.__init__).
        action_dim_hidden = int(cfg.get("dim", 1024))
        num_heads = int(cfg.get("num_heads", 24))
        attn_head_dim = int(cfg.get("attn_head_dim", video_dim // num_heads))

        self.action_backbone = ActionDiT(
            action_dim=int(cfg.get("action_dim", 20)),
            dim=action_dim_hidden,
            ffn_dim=int(cfg.get("ffn_dim", 4 * action_dim_hidden)),
            num_heads=num_heads,
            num_layers=len(bl),
            video_dim=video_dim,
            bridge_layers=bl,
            variant="joint_self_attn",
            attn_head_dim=attn_head_dim,
            text_dim=text_dim,
            shift_action=cfg.get("shift_action"),
        )

        # MoT driver is built once both backbones are available. The video
        # backbone is normally constructed in ``BaseWAMArchitecture._init_video_backbone``
        # (already done by ``super().__init__``), so we can build the driver
        # right here. Tests that swap in a mock video backbone after init call
        # :meth:`build_mot_driver` directly.
        self._mot_driver_kwargs = {
            "mot_checkpoint_mixed_attn": bool(cfg.get("mot_checkpoint_mixed_attn", True)),
            "attention_mask_mode": str(cfg.get("attention_mask_mode", ACTION_SEES_VIDEO)),
            "video_attention_mask_mode": str(cfg.get("video_attention_mask_mode", "first_frame_causal")),
        }
        if self.video_backbone is not None:
            self.build_mot_driver()

        # Depth-group stream: only materialised when enabled, so the disabled
        # path adds neither parameters nor compute (R1 / V1).
        self._depth_group_cfg = dict(cfg.get("depth_group") or {}) if hasattr(cfg, "get") else {}
        self.depth_group_spec = depth_group_spec_from_config(
            cfg,
            num_trunk_layers=getattr(self.video_backbone, "num_layers", None),
            trunk_dim=getattr(self.video_backbone, "dim", None),
        )
        if self.depth_group_spec is not None:
            self.depth_group_stream = DepthGroupStream(self.depth_group_spec)

        # Flow-group stream: same construction path, different target.
        self._flow_group_cfg = dict(cfg.get("flow_group") or {}) if hasattr(cfg, "get") else {}
        self.flow_group_spec = flow_group_spec_from_config(
            cfg,
            num_trunk_layers=getattr(self.video_backbone, "num_layers", None),
            trunk_dim=getattr(self.video_backbone, "dim", None),
        )
        if self.flow_group_spec is not None:
            if self.depth_group_spec is not None:
                raise ValueError(
                    "depth_group and flow_group are mutually exclusive: both occupy the same 480 "
                    "auxiliary slots, mask and readout taps. Enable exactly one."
                )
            self.flow_group_stream = FlowGroupStream(self.flow_group_spec)

        # Semantic-group stream: same skeleton, DINOv3 teacher instead of DA3.
        self._dino_group_cfg = dict(cfg.get("dino_group") or {}) if hasattr(cfg, "get") else {}
        self.dino_group_spec = dino_group_spec_from_config(
            cfg,
            num_trunk_layers=getattr(self.video_backbone, "num_layers", None),
            trunk_dim=getattr(self.video_backbone, "dim", None),
        )
        if self.dino_group_spec is not None:
            if self.depth_group_spec is not None or self.flow_group_spec is not None:
                raise ValueError(
                    "dino_group is mutually exclusive with depth_group and flow_group: all three "
                    "occupy the same 480 auxiliary slots, mask and readout taps. Enable exactly one."
                )
            self.dino_group_stream = DinoGroupStream(self.dino_group_spec)

        # GeMo-WAM flagship stream (P03): unified Geometry + Motion on shared 480 slots.
        self._gemo_group_cfg = dict(cfg.get("gemo_group") or {}) if hasattr(cfg, "get") else {}
        self.gemo_group_spec = gemo_group_spec_from_config(
            cfg,
            num_trunk_layers=getattr(self.video_backbone, "num_layers", None),
            trunk_dim=getattr(self.video_backbone, "dim", None),
        )
        if self.gemo_group_spec is not None:
            if (
                self.depth_group_spec is not None
                or self.flow_group_spec is not None
                or self.dino_group_spec is not None
            ):
                raise ValueError(
                    "gemo_group is mutually exclusive with depth_group, flow_group, and dino_group: "
                    "all occupy the same 480 auxiliary slots. Enable exactly one."
                )
            self.gemo_group_stream = GeMoGroupStream(self.gemo_group_spec)
            self._gemo_group_balancer = GeMoLossBalancer(
                depth_weight=self.gemo_group_spec.depth_weight,
                flow_weight=self.gemo_group_spec.flow_weight,
                decay=self.gemo_group_spec.ema_decay,
                enabled=self.gemo_group_spec.ema_balance,
            )

        # V-JEPA 2.1 implicit world-latent stream (P05): preserves Wan2.2-5B weights.
        self._vjepa_group_cfg = dict(cfg.get("vjepa_group") or {}) if hasattr(cfg, "get") else {}
        self.vjepa_group_spec = vjepa_group_spec_from_config(
            cfg,
            num_trunk_layers=getattr(self.video_backbone, "num_layers", None),
            trunk_dim=getattr(self.video_backbone, "dim", None),
        )
        if self.vjepa_group_spec is not None:
            if (
                self.depth_group_spec is not None
                or self.flow_group_spec is not None
                or self.dino_group_spec is not None
                or self.gemo_group_spec is not None
            ):
                raise ValueError(
                    "vjepa_group is mutually exclusive with depth_group, flow_group, dino_group, and gemo_group. "
                    "Enable exactly one."
                )
            self.vjepa_group_stream = VjepaGroupStream(self.vjepa_group_spec)

        # Optional Zero-Init Dual-System LoRA (v7): wraps matching nn.Linear
        # layers in-place while preserving exact B0 state-dict keys.
        from openwam.model.architectures.utils.lora import inject_lora, lora_spec_from_config

        self.lora_spec = lora_spec_from_config(cfg)
        if self.lora_spec is not None:
            n_v, n_a = 0, 0
            if self.lora_spec.apply_to_video and self.video_backbone is not None:
                _vdit = getattr(self.video_backbone, "dit", None)
                if _vdit is not None:
                    n_v = inject_lora(
                        _vdit,
                        target_suffixes=self.lora_spec.video_targets,
                        rank=self.lora_spec.rank,
                        alpha=self.lora_spec.alpha,
                        min_layer_idx=self.lora_spec.video_min_layer,
                    )
            if self.lora_spec.apply_to_action and self.action_backbone is not None:
                n_a = inject_lora(
                    self.action_backbone,
                    target_suffixes=self.lora_spec.action_targets,
                    rank=self.lora_spec.rank,
                    alpha=self.lora_spec.alpha,
                    min_layer_idx=self.lora_spec.action_min_layer,
                )
            logger.info(
                "Injected Zero-Init LoRA (rank=%d, alpha=%.1f): %d VideoDiT + %d ActionDiT linear layers.",
                self.lora_spec.rank,
                self.lora_spec.alpha,
                n_v,
                n_a,
            )

    @property
    def depth_group_predictions(self) -> list[Tensor] | None:
        """3D readout predictions ``[(B, 480, 2048) x 4]`` from the last forward.

        ``None`` when the depth-group arm is disabled. Consumed by the
        distillation loss in ``compute_loss``; the tensors live on the
        autograd graph of that forward, so they must be used before the next
        forward call.
        """
        return self._depth_group_predictions

    def ensure_depth_group_teacher(self) -> DepthGroupDistiller:
        """Lazily construct (and cache) the frozen DA3 teacher.

        Built on first use so a disabled run never pays for loading the
        ~1.6 GB checkpoint, and stored outside the module tree so it never
        lands in a training checkpoint or in the B0 loader's key set.

        Config (``depth_group`` block): ``teacher_model`` (or
        ``$DEPTH_GROUP_TEACHER_MODEL``), ``teacher_code_root`` (or
        ``$DA3_CODE_ROOT``), ``teacher_layers``, ``teacher_process_res``,
        ``teacher_grid_size``.
        """
        cached = self._depth_group_teacher_box.get("teacher")
        if cached is not None:
            return cached
        if self.depth_group_spec is None:
            raise RuntimeError("ensure_depth_group_teacher called with the depth-group arm disabled.")
        if self.depth_group_stream is None:
            raise RuntimeError("ensure_depth_group_teacher called before the depth-group stream was built.")

        block = self._depth_group_cfg
        model = block.get("teacher_model") or os.environ.get("DEPTH_GROUP_TEACHER_MODEL")
        if not model:
            raise RuntimeError(
                "depth_group.teacher_model is not set. Point it at a local DA3-LARGE-1.1 checkpoint "
                "directory (or export DEPTH_GROUP_TEACHER_MODEL)."
            )
        spec = self.depth_group_spec
        distiller = DepthGroupDistiller(
            str(model),
            teacher_layers=tuple(block.get("teacher_layers", spec.teacher_layers)),
            code_root=block.get("teacher_code_root") or os.environ.get("DA3_CODE_ROOT"),
            process_res=int(block.get("teacher_process_res", 504)),
            num_views=1,
            grid_size=int(block.get("teacher_grid_size", 36)),
            query_grid_size=(spec.grid_h, spec.grid_w),
            per_view_canvas=bool(getattr(spec, "per_view_canvas", False)),
        )
        distiller.to(device=torch.device(self.device))
        # Sanity: the teacher must land on the same canvas grid as the student.
        if distiller.num_query_tokens != spec.num_query_tokens:
            raise RuntimeError(
                f"depth-group teacher produces {distiller.num_query_tokens} slots but the student uses "
                f"{spec.num_query_tokens}; the canvas grids disagree."
            )
        self._depth_group_teacher_box["teacher"] = distiller
        return distiller

    def _depth_group_targets(self, inputs: dict) -> list | None:
        """T5 hook: frozen-teacher targets, computed before the joint forward."""
        if self.depth_group_spec is None:
            return None
        pixels = inputs.get("depth_group_pixels")
        if pixels is None:
            raise KeyError(
                "lambda_3d != 0 but the batch has no 'depth_group_pixels'. Build the batch with "
                "prepare_inputs() on an architecture whose depth_group.enable is true (R-P1)."
            )
        teacher = self.ensure_depth_group_teacher()
        return teacher(pixels.to(device=torch.device(self.device)))

    def _depth_group_loss_terms(self, targets, device) -> tuple | None:
        """T5 hook: score the forward's 3D predictions against ``targets``."""
        if self.depth_group_spec is None or targets is None:
            return None
        predictions = self.depth_group_predictions
        if predictions is None:
            raise RuntimeError(
                "depth-group targets were computed but the joint forward produced no 3D predictions; "
                "the readout layers may fall outside the trunk."
            )
        loss_3d, per_layer = depth_group_distill_loss(
            predictions, targets, layer_weights=self.depth_group_spec.layer_weights
        )
        return loss_3d, per_layer, list(self.depth_group_spec.readout_layers)

    # ------------------------------------------------------------------
    # Flow-group arm (aux_stream plugin #2)
    # ------------------------------------------------------------------

    @property
    def flow_group_predictions(self) -> list[Tensor] | None:
        """Readout predictions ``[(B, 480, 2K) x L]`` from the last forward."""
        return self._flow_group_predictions

    def ensure_flow_group_teacher(self):
        """Lazily build (and cache) the frozen CoTracker3 teacher.

        Kept out of the module tree for the same reason as the DA3 distiller:
        it must never reach a training checkpoint or a deploy-time key set.
        """
        cached = self._flow_group_teacher_box.get("teacher")
        if cached is not None:
            return cached
        if self.flow_group_spec is None:
            raise RuntimeError("ensure_flow_group_teacher called with the flow-group arm disabled.")

        from openwam.model.video_backbone.flow_teacher_port import FlowTeacherPort

        spec = self.flow_group_spec
        block = self._flow_group_cfg
        ckpt = block.get("teacher_ckpt") or os.environ.get("FLOW_GROUP_TEACHER_CKPT") or spec.teacher_ckpt
        code_root = block.get("teacher_code_root") or os.environ.get("COTRACKER_CODE_ROOT") or spec.teacher_code_root
        teacher = FlowTeacherPort(
            str(ckpt) if ckpt else None,
            code_root=str(code_root) if code_root else None,
            grid_hw=(spec.grid_h, spec.grid_w),
            offline=str(spec.teacher).endswith("offline"),
            device=torch.device(self.device),
            per_view_canvas=bool(getattr(spec, "per_view_canvas", False)),
        )
        if teacher.num_query_tokens != spec.num_query_tokens:
            raise RuntimeError(
                f"flow-group teacher produces {teacher.num_query_tokens} slots but the student uses "
                f"{spec.num_query_tokens}; the canvas grids disagree."
            )
        self._flow_group_teacher_box["teacher"] = teacher
        return teacher

    def _flow_group_targets(self, inputs: dict):
        """Frozen-teacher targets, computed before the joint forward (fail-fast)."""
        if self.flow_group_spec is None:
            return None
        frames = inputs.get("flow_group_frames")
        if frames is None:
            raise KeyError(
                "lambda_flow != 0 but the batch has no 'flow_group_frames'. Build the batch with "
                "prepare_inputs() on an architecture whose flow_group.enable is true."
            )
        if frames.dim() != 5 or frames.shape[2] != 3:
            raise ValueError(
                f"flow_group_frames must be (B, T, 3, H, W), got {tuple(frames.shape)}."
            )
        spec = self.flow_group_spec
        canvas_hw = (int(frames.shape[-2]), int(frames.shape[-1]))
        self._flow_group_pixels_hw = canvas_hw
        teacher = self.ensure_flow_group_teacher()
        tracks, visibility = teacher(frames.to(device=torch.device(self.device)))
        return build_flow_targets(
            tracks,
            visibility,
            horizons=spec.horizons,
            grid_hw=(spec.grid_h, spec.grid_w),
            canvas_hw=canvas_hw,
            max_disp_frac=spec.max_disp_frac,
        )

    def _flow_group_loss_terms(self, targets, device):
        """Motion-weighted EPE between the readout heads and ``targets``."""
        if self.flow_group_spec is None or targets is None:
            return None
        predictions = self.flow_group_predictions
        if predictions is None:
            raise RuntimeError(
                "flow-group targets were computed but the joint forward produced no predictions; "
                "the readout layers may fall outside the trunk."
            )
        spec = self.flow_group_spec
        canvas_hw = self._flow_group_pixels_hw or (384, 320)
        pixel_stride = float(canvas_hw[1]) / float(spec.grid_w)
        return flow_group_epe_loss(
            predictions,
            targets,
            layer_weights=spec.layer_weights,
            static_threshold_px=spec.static_threshold_px,
            pixel_stride=pixel_stride,
            loss_scale=spec.loss_scale,
            per_view_motion_weight=bool(getattr(spec, "per_view_motion_weight", False)),
            grid_hw=(spec.grid_h, spec.grid_w),
        )

    # ------------------------------------------------------------------
    # Semantic-group arm (aux_stream plugin #3)
    # ------------------------------------------------------------------

    @property
    def dino_group_predictions(self) -> list[Tensor] | None:
        """Semantic readout predictions ``[(B, 480, 768) x L]`` from the last forward."""
        return self._dino_group_predictions

    def ensure_dino_group_teacher(self):
        """Lazily build (and cache) the frozen DINOv3 teacher.

        Kept outside the module tree for the same reason as the DA3 and
        CoTracker3 teachers: it must never reach a training checkpoint or a
        deploy-time key set.

        Config (``dino_group`` block): ``teacher_model`` (or
        ``$DINO_GROUP_TEACHER_MODEL``), ``timm_path`` (or
        ``$DINO_GROUP_TIMM_PATH``), ``teacher_layers``, ``canvas_hw``.
        """
        cached = self._dino_group_teacher_box.get("teacher")
        if cached is not None:
            return cached
        if self.dino_group_spec is None:
            raise RuntimeError("ensure_dino_group_teacher called with the semantic-group arm disabled.")

        from openwam.model.video_backbone.dinov3_teacher_port import Dinov3TeacherPort

        spec = self.dino_group_spec
        block = self._dino_group_cfg
        model_name = (
            block.get("teacher_model") or os.environ.get("DINO_GROUP_TEACHER_MODEL") or spec.teacher_model
        )
        timm_path = block.get("timm_path") or os.environ.get("DINO_GROUP_TIMM_PATH") or spec.timm_path
        teacher = Dinov3TeacherPort(
            str(model_name),
            taps=spec.teacher_layers,
            grid_hw=(spec.grid_h, spec.grid_w),
            canvas_hw=(int(spec.canvas_hw[0]), int(spec.canvas_hw[1])),
            timm_path=str(timm_path) if timm_path else None,
            dtype=torch.bfloat16,
            pretrained=bool(block.get("teacher_pretrained", True)),
            normalize_targets=bool(getattr(spec, "normalize_targets", False)),
            per_view_canvas=bool(getattr(spec, "per_view_canvas", False)),
        )
        if teacher.num_query_tokens != spec.num_query_tokens:
            raise RuntimeError(
                f"semantic-group teacher produces {teacher.num_query_tokens} slots but the student "
                f"uses {spec.num_query_tokens}; the canvas grids disagree."
            )
        if teacher.feature_dim != spec.teacher_dim:
            raise RuntimeError(
                f"semantic-group teacher emits {teacher.feature_dim}-d features but teacher_dim is "
                f"{spec.teacher_dim}; the readout heads would not match the targets."
            )
        self._dino_group_teacher_box["teacher"] = teacher
        return teacher

    def _dino_group_targets(self, inputs: dict):
        """Frozen DINOv3 targets of the window's last frame (fail-fast)."""
        if self.dino_group_spec is None:
            return None
        pixels = inputs.get("dino_group_pixels")
        if pixels is None:
            raise KeyError(
                "lambda_dino != 0 but the batch has no 'dino_group_pixels'. Build the batch with "
                "prepare_inputs() on an architecture whose dino_group.enable is true."
            )
        if pixels.dim() != 4 or pixels.shape[1] != 3:
            raise ValueError(
                f"dino_group_pixels must be (B, 3, H, W), got {tuple(pixels.shape)}."
            )
        teacher = self.ensure_dino_group_teacher()
        return teacher(pixels.to(device=torch.device(self.device)))

    def _dino_group_loss_terms(self, targets, device):
        """cos + LN-MSE (+ anti-collapse) between the readout heads and ``targets``."""
        if self.dino_group_spec is None or targets is None:
            return None
        predictions = self.dino_group_predictions
        if predictions is None:
            raise RuntimeError(
                "semantic-group targets were computed but the joint forward produced no predictions; "
                "the readout layers may fall outside the trunk."
            )
        spec = self.dino_group_spec
        return dino_group_distill_loss(
            predictions,
            targets,
            layer_weights=spec.layer_weights,
            loss_scale=spec.loss_scale,
            var_weight=spec.var_weight,
            cov_weight=spec.cov_weight,
            regularize_all_layers=bool(getattr(spec, "regularize_all_layers", True)),
        )

    # ------------------------------------------------------------------
    # GeMo-WAM flagship arm (aux_stream plugin #4: Geometry + Motion)
    # ------------------------------------------------------------------

    @property
    def gemo_group_predictions(self) -> dict[str, list[Tensor]] | None:
        return self._gemo_group_predictions

    def ensure_gemo_group_teachers(self):
        """Lazily construct (and cache) both frozen teachers (DA3 + CoTracker3)."""
        cached = self._gemo_group_teacher_box.get("teachers")
        if cached is not None:
            return cached
        if self.gemo_group_spec is None:
            raise RuntimeError("ensure_gemo_group_teachers called with gemo_group disabled.")

        from openwam.model.video_backbone.flow_teacher_port import FlowTeacherPort

        spec = self.gemo_group_spec
        block = self._gemo_group_cfg
        da3_model = block.get("teacher_model") or os.environ.get("DEPTH_GROUP_TEACHER_MODEL")
        if not da3_model:
            raise RuntimeError("gemo_group.teacher_model (or $DEPTH_GROUP_TEACHER_MODEL) is not set.")
        da3_teacher = DepthGroupDistiller(
            str(da3_model),
            teacher_layers=tuple(block.get("teacher_layers", spec.teacher_layers)),
            code_root=block.get("teacher_code_root") or os.environ.get("DA3_CODE_ROOT"),
            process_res=int(block.get("teacher_process_res", 504)),
            num_views=1,
            grid_size=int(block.get("teacher_grid_size", 36)),
            query_grid_size=(spec.grid_h, spec.grid_w),
            per_view_canvas=spec.per_view_canvas,
        )
        da3_teacher.to(device=torch.device(self.device))

        flow_ckpt = block.get("flow_teacher_ckpt") or os.environ.get("FLOW_GROUP_TEACHER_CKPT") or spec.flow_teacher_ckpt
        flow_code = (
            block.get("flow_teacher_code_root")
            or os.environ.get("COTRACKER_CODE_ROOT")
            or spec.flow_teacher_code_root
        )
        flow_teacher = FlowTeacherPort(
            str(flow_ckpt) if flow_ckpt else None,
            code_root=str(flow_code) if flow_code else None,
            grid_hw=(spec.grid_h, spec.grid_w),
            offline=str(spec.flow_teacher).endswith("offline"),
            device=torch.device(self.device),
            per_view_canvas=spec.per_view_canvas,
        )
        pair = (da3_teacher, flow_teacher)
        self._gemo_group_teacher_box["teachers"] = pair
        return pair

    def _gemo_group_targets(self, inputs: dict):
        if self.gemo_group_spec is None:
            return None
        pixels = inputs.get("depth_group_pixels")
        frames = inputs.get("flow_group_frames")
        if pixels is None or frames is None:
            raise KeyError(
                "lambda_gemo != 0 requires both 'depth_group_pixels' and 'flow_group_frames' "
                "(populated automatically by prepare_inputs() when gemo_group.enable is true)."
            )
        spec = self.gemo_group_spec
        canvas_hw = (int(frames.shape[-2]), int(frames.shape[-1]))
        self._gemo_group_pixels_hw = canvas_hw
        da3_teacher, flow_teacher = self.ensure_gemo_group_teachers()

        # P06 multi-horizon keyframe 3D geometry: extract DA3 features at every selected keyframe
        depth_targets_by_kf = None
        if len(spec.temporal_keyframe_indices) >= 2:
            from openwam.model.architectures.dual_system.temporal_geometry import select_keyframe_indices_pure

            valid_kfs = select_keyframe_indices_pure(int(frames.shape[1]), spec.temporal_keyframe_indices)
            depth_targets_by_kf = [
                da3_teacher(frames[:, k : k + 1].to(device=torch.device(self.device))) for k in valid_kfs
            ]
            depth_targets = depth_targets_by_kf[-1]
        else:
            depth_targets = da3_teacher(pixels.to(device=torch.device(self.device)))

        tracks, visibility = flow_teacher(frames.to(device=torch.device(self.device)))
        if spec.use_pseudo_3d_flow:
            from openwam.model.architectures.dual_system.scene_flow_3d import build_pseudo_3d_scene_flow_targets

            depth_maps = inputs.get("gemo_depth_maps")
            if depth_maps is None and hasattr(da3_teacher, "predict_metric_depth"):
                depth_maps = da3_teacher.predict_metric_depth(frames.to(device=torch.device(self.device)))
            if depth_maps is None:
                raise RuntimeError(
                    "gemo_group.use_pseudo_3d_flow=True requires per-frame metric depth maps via "
                    "inputs['gemo_depth_maps'] (B, T, H, W) or a da3_teacher exposing predict_metric_depth(frames)."
                )
            flow_targets = build_pseudo_3d_scene_flow_targets(
                tracks,
                visibility,
                depth_maps.to(device=tracks.device),
                horizons=spec.horizons,
                grid_hw=(spec.grid_h, spec.grid_w),
                canvas_hw=canvas_hw,
                max_disp_frac=spec.max_disp_frac,
            )
        else:
            flow_targets = build_flow_targets(
                tracks,
                visibility,
                horizons=spec.horizons,
                grid_hw=(spec.grid_h, spec.grid_w),
                canvas_hw=canvas_hw,
                max_disp_frac=spec.max_disp_frac,
            )
        return (depth_targets, flow_targets, depth_targets_by_kf)

    def _gemo_group_loss_terms(self, targets, device):
        if self.gemo_group_spec is None or targets is None:
            return None
        predictions = self.gemo_group_predictions
        if predictions is None:
            raise RuntimeError("gemo_group targets computed but joint forward produced no predictions.")
        if len(targets) == 3:
            depth_targets, flow_targets, depth_targets_by_kf = targets
        else:
            depth_targets, flow_targets = targets
            depth_targets_by_kf = None
        spec = self.gemo_group_spec
        canvas_hw = self._gemo_group_pixels_hw or (384, 320)
        pixel_stride = float(canvas_hw[1]) / float(spec.grid_w)
        return gemo_group_combined_loss(
            predictions["depth"],
            depth_targets,
            predictions["flow"],
            flow_targets,
            spec=spec,
            pixel_stride=pixel_stride,
            balancer=self._gemo_group_balancer,
            depth_predictions_by_keyframe=predictions.get("depth_keyframes"),
            depth_targets_by_keyframe=depth_targets_by_kf,
        )

    # ------------------------------------------------------------------
    # V-JEPA 2.1 implicit spatiotemporal arm (aux_stream plugin #5 / P05)
    # ------------------------------------------------------------------

    @property
    def vjepa_group_predictions(self) -> list[Tensor] | None:
        return self._vjepa_group_predictions

    def ensure_vjepa_group_teacher(self):
        """Lazily build (and cache) the frozen V-JEPA 2.1 encoder outside nn.Module tree."""
        cached = self._vjepa_group_teacher_box.get("teacher")
        if cached is not None:
            return cached
        if self.vjepa_group_spec is None:
            raise RuntimeError("ensure_vjepa_group_teacher called with vjepa_group disabled.")
        from openwam.model.video_backbone.encoder import build_video_encoder

        spec = self.vjepa_group_spec
        model_path = self._vjepa_group_cfg.get("model_path") or os.environ.get("VJEPA21_MODEL_PATH") or spec.model_path
        if not model_path:
            raise RuntimeError("vjepa_group.model_path (or $VJEPA21_MODEL_PATH) is not set.")
        encoder = build_video_encoder(
            {"name": "vjepa21", "model_path": str(model_path), "vjepa21_forward": spec.vjepa21_forward}
        )
        encoder.eval()
        encoder.requires_grad_(False)
        encoder.to(device=torch.device(self.device))
        self._vjepa_group_teacher_box["teacher"] = encoder
        return encoder

    def _vjepa_group_targets(self, inputs: dict):
        if self.vjepa_group_spec is None:
            return None
        frames = inputs.get("vjepa_group_frames")
        if frames is None:
            raise KeyError(
                "lambda_vjepa != 0 but the batch has no 'vjepa_group_frames'. "
                "Build the batch with prepare_inputs() when vjepa_group.enable is true."
            )
        spec = self.vjepa_group_spec
        teacher = self.ensure_vjepa_group_teacher()
        latents = teacher(frames.to(device=torch.device(self.device)))
        return pool_vjepa_latents_to_query_grid(
            latents,
            num_readout_layers=len(spec.readout_layers),
            temporal_target_mode=spec.temporal_target_mode,
            normalize_targets=spec.normalize_targets,
        )

    def _vjepa_group_loss_terms(self, targets, device):
        if self.vjepa_group_spec is None or targets is None:
            return None
        predictions = self.vjepa_group_predictions
        if predictions is None:
            raise RuntimeError("vjepa_group targets computed but joint forward produced no predictions.")
        spec = self.vjepa_group_spec
        return vjepa_group_distill_loss(
            predictions,
            targets,
            layer_weights=spec.layer_weights,
            loss_scale=spec.loss_scale,
            var_weight=spec.var_weight,
            cov_weight=spec.cov_weight,
            regularize_all_layers=spec.regularize_all_layers,
        )

    def build_mot_driver(self) -> DualSystemMoTDriver:
        """Construct the :class:`DualSystemMoTDriver` from the current backbones.

        Re-callable; raises if either backbone is missing. Tests that swap in
        a mock video backbone after ``__init__`` should call this method to
        wire up the driver afterwards.
        """
        if self.video_backbone is None:
            raise RuntimeError(
                "DualSystemSelfAttnArchitecture.build_mot_driver: video_backbone is not "
                "set. Construct the architecture with a video_backbone config or attach "
                "one before calling this method."
            )
        if self.action_backbone is None:
            raise RuntimeError(
                "DualSystemSelfAttnArchitecture.build_mot_driver: action_backbone is not "
                "set. Architecture must be built from a non-None cfg."
            )

        self._mot_driver = DualSystemMoTDriver(
            self.video_backbone,
            self.action_backbone,
            **self._mot_driver_kwargs,
        )
        return self._mot_driver

    @property
    def mot_driver(self) -> DualSystemMoTDriver | None:
        """The MoT joint-attention driver (None if the architecture wasn't fully built)."""
        return self._mot_driver

    def apply_compile_optimizations(self, compile_cfg) -> None:
        """Compile the eval-time MoT joint loop when requested."""

        super().apply_compile_optimizations(compile_cfg)
        self._compiled_mot_run_joint_loop = None
        self._compiled_mot_run_joint_loop_aux = None
        if not compile_enabled(compile_cfg, default=False, strict=True):
            return

        section = self_attn_compile_cfg(compile_cfg)
        if not section_enabled(section, default=True):
            logger.info("dual self-attn MoT compile disabled by config; running eager.")
            return
        if self.video_backbone is None or self.action_backbone is None:
            logger.warning("dual self-attn MoT compile requested before backbones are ready; running eager.")
            return

        aux_spec, aux_stream_compile = self._active_aux_spec_and_stream()
        if aux_spec is not None and bool(getattr(aux_spec, "direct_video_repa", False)):
            # Direct Video-Trunk REPA (v7) uses ZERO aux tokens at eval time,
            # so fall straight through to B0's native compiled MoT joint loop.
            aux_spec = None
            aux_stream_compile = None
        if aux_spec is not None:
            allow_aux_eval = as_bool(
                cfg_get(
                    section,
                    "allow_aux_eval_compile",
                    cfg_get(compile_cfg, "allow_aux_eval_compile", False),
                ),
                default=False,
            )
            if not allow_aux_eval:
                logger.info(
                    "Aux representation stream is enabled: skipping MoT joint-loop torch.compile "
                    "(per-layer aux readout collection runs eager)."
                )
                return
            driver = self._mot_driver or self.build_mot_driver()
            aux_bridges_compile = (
                getattr(aux_stream_compile, "aux_action_bridge", None) if aux_stream_compile is not None else None
            )
            aux_bridge_scale_compile = float(getattr(aux_spec, "action_aux_gate_scale", 1.0))

            def _run_joint_loop_aux(vstate, astate, action_aux_gate_alphas):
                return driver.run_joint_loop(
                    vstate,
                    astate,
                    use_gradient_checkpointing=False,
                    use_gradient_checkpointing_offload=False,
                    depth_group=aux_spec,
                    depth_group_collector=None,
                    collect_aux_readouts=False,
                    action_aux_gate_alphas=action_aux_gate_alphas,
                    aux_action_bridges=aux_bridges_compile,
                    aux_bridge_scale=aux_bridge_scale_compile,
                )

            kwargs = torch_compile_kwargs(section, default_mode="reduce-overhead")
            try:
                self._compiled_mot_run_joint_loop_aux = torch.compile(_run_joint_loop_aux, **kwargs)
            except Exception as exc:  # pragma: no cover - defensive setup fallback
                self._compiled_mot_run_joint_loop_aux = None
                logger.warning("dual self-attn aux-eval MoT torch.compile setup failed; running eager: %s", exc)
                return
            logger.info(
                "Enabled dual self-attn aux-eval MoT compile (collect_aux_readouts=False in eval) with kwargs=%s",
                kwargs,
            )
            return

        driver = self._mot_driver or self.build_mot_driver()

        def _run_joint_loop(vstate, astate):
            return driver.run_joint_loop(
                vstate,
                astate,
                use_gradient_checkpointing=False,
                use_gradient_checkpointing_offload=False,
            )

        kwargs = torch_compile_kwargs(section, default_mode="reduce-overhead")
        try:
            self._compiled_mot_run_joint_loop = torch.compile(_run_joint_loop, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive setup fallback
            self._compiled_mot_run_joint_loop = None
            logger.warning("dual self-attn MoT torch.compile setup failed; running eager: %s", exc)
            return
        logger.info("Enabled dual self-attn MoT compile with torch.compile kwargs=%s", kwargs)

    def forward(
        self,
        noisy_actions: Optional[Tensor],
        action_timestep: Optional[Tensor],
        *,
        proprio: Optional[Tensor] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        **pipeline_inputs,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        vb = self.video_backbone
        ab = self.action_backbone
        if vb is None:
            raise RuntimeError(
                "video_backbone is None — pass pipe= to build_architecture or "
                "architecture.__init__ to enable forward()."
            )

        pipeline_inputs = self._append_proprio_context_token(dict(pipeline_inputs), proprio)
        action_context = pipeline_inputs.get("context")
        action_context_mask = pipeline_inputs.get("context_mask")
        if action_context is not None and action_context_mask is None and pipeline_inputs.get("seq_lens") is not None:
            seq_lens = pipeline_inputs["seq_lens"].to(device=action_context.device)
            positions = torch.arange(action_context.shape[1], device=action_context.device)
            action_context_mask = positions.unsqueeze(0) < seq_lens.unsqueeze(1)
        # Opt every Wan backbone into 4D + clean-prefix-aligned t_mod (mirrors
        # TI2V's native ``seperated_timestep + fuse_vae_embedding_in_latents``
        # path; TI2V itself fires that path first so these kwargs are inert for
        # it). VACE and I2V do NOT emit ``first_frame_latents`` (VACE routes
        # its first-frame condition through ``vace_context``; I2V uses the
        # ``y`` channel), so for them ``zero_clean_prefix_t_mod`` is
        # structurally inert — kept on only so the joint MoT driver gets the
        # 4D ``t_mod`` it needs. ``setdefault`` so explicit callers can still
        # pass False.
        pipeline_inputs.setdefault("force_per_token_t_mod", True)
        pipeline_inputs.setdefault("zero_clean_prefix_t_mod", True)

        # Either aux plugin can land here: the MoT driver, the token injector
        # and the mask builder are all duck-typed on ``num_query_tokens`` /
        # ``readout_layers`` / ``timestep_mode`` / ``rope_theta``, which both
        # specs expose. ``aux_stream`` is whichever plugin is actually built.
        aux_is_flow = self.flow_group_spec is not None
        aux_is_dino = self.dino_group_spec is not None
        aux_is_gemo = self.gemo_group_spec is not None
        aux_is_vjepa = self.vjepa_group_spec is not None
        if self.depth_group_spec is not None:
            aux_spec, aux_stream = self.depth_group_spec, self.depth_group_stream
        elif aux_is_flow:
            aux_spec, aux_stream = self.flow_group_spec, self.flow_group_stream
        elif aux_is_dino:
            aux_spec, aux_stream = self.dino_group_spec, self.dino_group_stream
        elif aux_is_gemo:
            aux_spec, aux_stream = self.gemo_group_spec, self.gemo_group_stream
        elif aux_is_vjepa:
            aux_spec, aux_stream = self.vjepa_group_spec, self.vjepa_group_stream
        else:
            aux_spec, aux_stream = None, None
        # ``depth_group`` keeps its historical name: everything below (masking,
        # injection, rope, extraction) is duck-typed on the spec, so every aux
        # plugin rides the exact same path.
        depth_group = aux_spec
        # FastWAM x GeMo fast inference: when trained under lv1 (timestep_mode="inherit")
        # with ``fast_inference_first_frame_only=True``, eval() can safely contract the
        # video stream to the clean first frame at t=0 with zero attention mismatch for
        # ActionDiT (build_depth_group_attention_mask isolates action from future video).
        fast_eval_contract = (
            depth_group is not None
            and (not self.training)
            and bool(getattr(depth_group, "fast_inference_first_frame_only", False))
        )
        contract_video_to_first_frame = (
            depth_group is not None
            and (depth_group.timestep_mode == "zero" or fast_eval_contract)
        )
        # R-TS: pin the trunk timestep to 0 whenever the video stream is 1-frame only.
        if contract_video_to_first_frame:
            pipeline_inputs["timestep"] = torch.zeros_like(pipeline_inputs["timestep"])

        if contract_video_to_first_frame:
            latents = pipeline_inputs.get("latents")
            if latents is not None:
                if latents.dim() != 5:
                    raise ValueError(
                        f"depth-group mode expects 5D latents (B, C, F, H, W), got {tuple(latents.shape)}."
                    )
                if latents.shape[2] > 1:
                    # Keep only the conditioning first frame. ``first_frame_latents``
                    # (if present) still replaces index 0 below, so the clean
                    # reference survives the cut.
                    pipeline_inputs["latents"] = latents[:, :, 0:1].contiguous()
                # The clean-prefix machinery is meaningless on a 1-frame stream
                # and would zero out every token's modulation; drop it.
                pipeline_inputs.pop("num_clean_prefix_frames", None)
                pipeline_inputs.pop("zero_clean_prefix_t_mod", None)

        vstate = vb.prepare(
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            **pipeline_inputs,
        )

        # Every forward starts with a clean aux prediction slot (this attr is
        # read by compute_loss right after the call).
        self._depth_group_predictions = None
        self._flow_group_predictions = None
        self._dino_group_predictions = None
        self._gemo_group_predictions = None
        self._vjepa_group_predictions = None

        if noisy_actions is None or ab is None:
            for block_id in range(vb.num_layers):
                vstate = vb.run_block(block_id, vstate)
            return vb.finalize(vstate), None

        driver = self._mot_driver
        if driver is None:
            driver = self.build_mot_driver()

        astate = ab.prepare_state(
            noisy_actions,
            action_timestep,
            context=action_context,
            context_mask=action_context_mask,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )

        # --- Aux stream: append the block to the shared trunk (R-P1 path 1),
        # OR tap VideoDiT's own first-frame hidden states directly (v7 REPA).
        direct_repa = bool(depth_group is not None and getattr(depth_group, "direct_video_repa", False))
        depth_group_collector: dict | None = None
        repa_readout_layers: frozenset | None = None
        repa_collector: dict | None = None
        if direct_repa:
            if self.training and torch.is_grad_enabled() and aux_stream is not None:
                repa_readout_layers = frozenset(int(l) for l in depth_group.readout_layers)
                repa_collector = {}
        elif depth_group is not None and aux_stream is not None:
            # The depth arm has always injected noise on every forward,
            # inference included (each of the 30 denoising steps draws a fresh
            # block). The flow arm keeps that at train time but defaults to a
            # deterministic inference block — see FlowGroupSpec.
            add_noise = None
            if aux_is_flow:
                mode = str(getattr(self.flow_group_spec, "inference_noise_mode", "off"))
                if mode == "step":
                    add_noise = bool(self.training) or float(self.flow_group_spec.inference_noise_std) > 0.0
                # fixed / off: leave add_noise=None so the stream applies its own mode
            if getattr(aux_stream, "aux_gate", None) is not None:
                tokens = aux_stream.build_tokens(
                    vstate.hidden_states.shape[0],
                    vstate.hidden_states.device,
                    vstate.hidden_states.dtype,
                    add_noise=add_noise,
                    context=action_context,
                    context_mask=action_context_mask,
                )
            else:
                tokens = aux_stream.build_tokens(
                    vstate.hidden_states.shape[0],
                    vstate.hidden_states.device,
                    vstate.hidden_states.dtype,
                    add_noise=add_noise,
                )
            vstate = inject_depth_group_tokens(
                vstate,
                tokens,
                spec=depth_group,
                timestep=pipeline_inputs.get("timestep"),
            )
            depth_group_collector = {}

        compiled_loop = getattr(self, "_compiled_mot_run_joint_loop", None)
        if depth_group is not None and (not direct_repa) and compiled_loop is not None:
            # Collecting the aux slice into a caller-owned dict every layer is
            # not traceable; aux-stream models always run the eager loop.
            # Clear the handle so this warning fires once rather than on every denoising step.
            self._compiled_mot_run_joint_loop = None
            logger.warning(
                "Aux stream is enabled: bypassing the compiled MoT joint loop "
                "(per-layer readout collection is not compile-safe). Running eager."
            )
            compiled_loop = None
        if direct_repa and self.training:
            # During training we collect VideoDiT hidden states for REPA heads;
            # keep compiled_loop intact for eval!
            compiled_loop = None

        action_aux_gate_alphas = (
            getattr(aux_stream, "action_aux_gate_alpha", None) if aux_stream is not None else None
        )
        aux_action_bridges = (
            getattr(aux_stream, "aux_action_bridge", None) if aux_stream is not None else None
        )
        aux_bridge_scale = 1.0
        if depth_group is not None and (not self.training):
            _gate_scale = float(getattr(depth_group, "action_aux_gate_scale", 1.0))
            aux_bridge_scale = _gate_scale
            if action_aux_gate_alphas is not None and _gate_scale != 1.0:
                action_aux_gate_alphas = action_aux_gate_alphas * _gate_scale
        drop_future_video_for_action = False
        if self.training and depth_group is not None:
            fv_drop_prob = float(getattr(depth_group, "future_video_drop_prob", 0.0) or 0.0)
            if fv_drop_prob > 0.0 and bool(torch.rand(()).item() < fv_drop_prob):
                drop_future_video_for_action = True
        driver_depth_group = None if direct_repa else depth_group
        compiled_aux_loop = getattr(self, "_compiled_mot_run_joint_loop_aux", None)
        used_compiled_aux = False
        if (
            driver_depth_group is not None
            and compiled_aux_loop is not None
            and not self.training
            and not use_gradient_checkpointing
            and not use_gradient_checkpointing_offload
        ):
            try:
                vstate, astate = compiled_aux_loop(vstate, astate, action_aux_gate_alphas)
                used_compiled_aux = True
            except Exception as exc:
                self._compiled_mot_run_joint_loop_aux = None
                logger.warning("dual self-attn aux-eval compiled MoT loop failed; falling back to eager: %s", exc)
                vstate, astate = driver.run_joint_loop(
                    vstate,
                    astate,
                    use_gradient_checkpointing=use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                    depth_group=driver_depth_group,
                    depth_group_collector=depth_group_collector,
                    action_aux_gate_alphas=action_aux_gate_alphas,
                    drop_future_video_for_action=drop_future_video_for_action,
                    aux_action_bridges=aux_action_bridges,
                    aux_bridge_scale=aux_bridge_scale,
                    repa_readout_layers=repa_readout_layers,
                    repa_collector=repa_collector,
                )
        elif compiled_loop is not None and not use_gradient_checkpointing and not use_gradient_checkpointing_offload:
            try:
                vstate, astate = compiled_loop(vstate, astate)
            except Exception as exc:
                self._compiled_mot_run_joint_loop = None
                logger.warning("dual self-attn compiled MoT loop failed; falling back to eager: %s", exc)
                vstate, astate = driver.run_joint_loop(
                    vstate,
                    astate,
                    use_gradient_checkpointing=use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                    depth_group=driver_depth_group,
                    depth_group_collector=depth_group_collector,
                    action_aux_gate_alphas=action_aux_gate_alphas,
                    drop_future_video_for_action=drop_future_video_for_action,
                    aux_action_bridges=aux_action_bridges,
                    aux_bridge_scale=aux_bridge_scale,
                    repa_readout_layers=repa_readout_layers,
                    repa_collector=repa_collector,
                )
        else:
            vstate, astate = driver.run_joint_loop(
                vstate,
                astate,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                depth_group=driver_depth_group,
                depth_group_collector=depth_group_collector,
                action_aux_gate_alphas=action_aux_gate_alphas,
                drop_future_video_for_action=drop_future_video_for_action,
                aux_action_bridges=aux_action_bridges,
                aux_bridge_scale=aux_bridge_scale,
                repa_readout_layers=repa_readout_layers,
                repa_collector=repa_collector,
            )

        # --- Aux stream: project the collected features, then strip the block
        if direct_repa and self.training and aux_stream is not None and repa_collector:
            predictions = aux_stream.predict(repa_collector)
            if aux_is_flow:
                self._flow_group_predictions = predictions
            elif aux_is_dino:
                self._dino_group_predictions = predictions
            elif aux_is_gemo:
                self._gemo_group_predictions = predictions
            elif aux_is_vjepa:
                self._vjepa_group_predictions = predictions
            else:
                self._depth_group_predictions = predictions
        elif (not direct_repa) and depth_group is not None and aux_stream is not None:
            if not used_compiled_aux:
                predictions = aux_stream.predict(depth_group_collector or {})
                if aux_is_flow:
                    self._flow_group_predictions = predictions
                elif aux_is_dino:
                    self._dino_group_predictions = predictions
                elif aux_is_gemo:
                    self._gemo_group_predictions = predictions
                elif aux_is_vjepa:
                    self._vjepa_group_predictions = predictions
                else:
                    self._depth_group_predictions = predictions
            vstate, _ = extract_depth_group_tokens(vstate, depth_group.num_query_tokens)

        return vb.finalize(vstate), ab.extract_prediction(astate)

    def _active_aux_spec_and_stream(self):
        """Return ``(spec, stream)`` for whichever of the 5 aux streams is enabled, else ``(None, None)``."""
        if self.depth_group_spec is not None:
            return self.depth_group_spec, self.depth_group_stream
        if self.flow_group_spec is not None:
            return self.flow_group_spec, self.flow_group_stream
        if self.dino_group_spec is not None:
            return self.dino_group_spec, self.dino_group_stream
        if self.gemo_group_spec is not None:
            return self.gemo_group_spec, self.gemo_group_stream
        if self.vjepa_group_spec is not None:
            return self.vjepa_group_spec, self.vjepa_group_stream
        return None, None

    @torch.no_grad()
    def prefill_aux_kv(
        self,
        *,
        proprio: Optional[Tensor] = None,
        **pipeline_inputs,
    ):
        """Run the 5B video+aux trunk ONCE and return an :class:`AuxKVCache` for cached action denoising (P07).

        Enforces all mathematical invariants for exact equivalence:
        - ``not self.training`` (eval mode)
        - an active aux stream with ``aux_sees_action=False``
        - deterministic query noise (``inference_noise_mode != 'step'``)
        - 1-frame contracted conditioning video at ``t=0``
        """
        if self.training:
            raise RuntimeError("prefill_aux_kv is an eval-time optimization; call arch.eval() first.")
        aux_spec, aux_stream = self._active_aux_spec_and_stream()
        if aux_spec is None or aux_stream is None:
            raise RuntimeError("prefill_aux_kv requires an enabled aux stream.")
        if bool(getattr(aux_spec, "aux_sees_action", True)):
            raise ValueError("prefill_aux_kv requires aux_sees_action=False on the active aux spec.")
        noise_mode = str(getattr(aux_spec, "inference_noise_mode", "step"))
        if noise_mode == "step":
            raise ValueError(
                "prefill_aux_kv requires deterministic inference_noise_mode ('fixed' or 'off'), got 'step'."
            )

        vb = self.video_backbone
        if vb is None:
            raise RuntimeError("video_backbone is None.")
        driver = self._mot_driver or self.build_mot_driver()

        pi = self._append_proprio_context_token(dict(pipeline_inputs), proprio)
        action_context = pi.get("context")
        action_context_mask = pi.get("context_mask")
        if action_context is not None and action_context_mask is None and pi.get("seq_lens") is not None:
            seq_lens = pi["seq_lens"].to(device=action_context.device)
            positions = torch.arange(action_context.shape[1], device=action_context.device)
            action_context_mask = positions.unsqueeze(0) < seq_lens.unsqueeze(1)

        pi.setdefault("force_per_token_t_mod", True)
        pi.setdefault("zero_clean_prefix_t_mod", True)
        pi["timestep"] = torch.zeros_like(pi["timestep"])
        latents = pi.get("latents")
        if latents is not None and latents.dim() == 5 and latents.shape[2] > 1:
            pi["latents"] = latents[:, :, 0:1].contiguous()
        pi.pop("num_clean_prefix_frames", None)
        pi.pop("zero_clean_prefix_t_mod", None)
        pi.pop("use_gradient_checkpointing", None)
        pi.pop("use_gradient_checkpointing_offload", None)

        vstate = vb.prepare(
            use_gradient_checkpointing=False,
            use_gradient_checkpointing_offload=False,
            **pi,
        )
        if getattr(aux_stream, "aux_gate", None) is not None:
            tokens = aux_stream.build_tokens(
                vstate.hidden_states.shape[0],
                vstate.hidden_states.device,
                vstate.hidden_states.dtype,
                add_noise=None,
                context=action_context,
                context_mask=action_context_mask,
            )
        else:
            tokens = aux_stream.build_tokens(
                vstate.hidden_states.shape[0],
                vstate.hidden_states.device,
                vstate.hidden_states.dtype,
                add_noise=None,
            )
        vstate = inject_depth_group_tokens(
            vstate,
            tokens,
            spec=aux_spec,
            timestep=pi.get("timestep"),
        )
        return driver.prefill_video_aux_kv(vstate, depth_group=aux_spec)

    @torch.no_grad()
    def forward_action_with_kv_cache(
        self,
        noisy_actions: Tensor,
        action_timestep: Tensor,
        kv_cache,
        *,
        proprio: Optional[Tensor] = None,
        context: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        seq_lens: Optional[Tensor] = None,
    ) -> Tensor:
        """Run one action denoising step using prefilled ``[V_0 | Aux]`` KV cache (P07)."""
        ab = self.action_backbone
        if ab is None:
            raise RuntimeError("action_backbone is None.")
        driver = self._mot_driver or self.build_mot_driver()

        pi = self._append_proprio_context_token(
            {"context": context, "context_mask": context_mask, "seq_lens": seq_lens},
            proprio,
        )
        action_context = pi.get("context")
        action_context_mask = pi.get("context_mask")
        if action_context is not None and action_context_mask is None and pi.get("seq_lens") is not None:
            sl = pi["seq_lens"].to(device=action_context.device)
            positions = torch.arange(action_context.shape[1], device=action_context.device)
            action_context_mask = positions.unsqueeze(0) < sl.unsqueeze(1)
        # P07 Batched Best-of-K: broadcast B=1 text/proprio context to match K batched action candidates
        bsz_a = noisy_actions.shape[0]
        if action_context is not None and action_context.shape[0] == 1 and bsz_a > 1:
            action_context = action_context.expand(bsz_a, -1, -1)
        if action_context_mask is not None and action_context_mask.shape[0] == 1 and bsz_a > 1:
            action_context_mask = action_context_mask.expand(bsz_a, -1)
        if action_timestep.shape[0] == 1 and bsz_a > 1:
            action_timestep = action_timestep.expand(bsz_a)

        astate = ab.prepare_state(
            noisy_actions,
            action_timestep,
            context=action_context,
            context_mask=action_context_mask,
            use_gradient_checkpointing=False,
            use_gradient_checkpointing_offload=False,
        )
        aux_spec_kv, aux_stream = self._active_aux_spec_and_stream()
        action_aux_gate_alphas = (
            getattr(aux_stream, "action_aux_gate_alpha", None) if aux_stream is not None else None
        )
        if action_aux_gate_alphas is not None and aux_spec_kv is not None and (not self.training):
            _gate_scale_kv = float(getattr(aux_spec_kv, "action_aux_gate_scale", 1.0))
            if _gate_scale_kv != 1.0:
                action_aux_gate_alphas = action_aux_gate_alphas * _gate_scale_kv
        astate = driver.run_action_with_cached_kv(
            astate,
            kv_cache,
            action_aux_gate_alphas=action_aux_gate_alphas,
        )
        return ab.extract_prediction(astate)


__all__ = ["DualSystemSelfAttnArchitecture"]
