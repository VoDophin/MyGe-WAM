"""Depth-group 3D query stream (v1.1: 480-slot canvas-aligned).

The depth-group arm replaces the video future-prediction stream with a stream
of 3D query tokens that are mixed into the joint attention alongside the
(condensed) video tokens and the action tokens.

Geometry (R-Q1 of the v1.1 design addendum)
-------------------------------------------
The query grid is **canvas-aligned with the video latent grid**:

- video latent spatial grid: ``(24, 20)`` (from the 384x320 robotwin canvas),
- 3D query grid: ``(24, 20)`` -> ``480`` slots,
- slot index ``k`` maps to canvas cell ``(row = k // grid_w, col = k % grid_w)``
  (**row-major over the 24x20 canvas**, never view-major).

The DA3 teacher pools its ``36x36`` patch grid down to the same ``(24, 20)``
canvas grid, so slot ``k`` on the student side and target slot ``k`` on the
teacher side refer to the same canvas region (see
:mod:`openwam.model.video_backbone.da3_teacher_port` and the S2 slot-order
assertion in ``tests/test_depth_group_slot_order.py``).

This module owns the *token construction* side only:

- a learnable query embedding (one row per query slot),
- a slot position embedding (one row per slot; learnable by default, or a
  fixed 2D sinusoidal encoding over the canvas grid),
- optional Gaussian noise on the query, with a fixed scale.

Shapes:
    query / slot_pe : ``(num_query_tokens, dim)``
    forward output   : ``(batch_size, num_query_tokens, dim)``
"""

from __future__ import annotations

import math
from pathlib import Path
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

import torch
from torch import Tensor, nn

from openwam.model.video_backbone.wan.action_tokens import build_sample_t_mod, extend_freqs_with_query_tokens

if TYPE_CHECKING:  # pragma: no cover - typing only
    from openwam.model.video_backbone.base import BlockLoopState


#: Canvas grid the 3D slots are aligned with (== video latent spatial grid).
DEFAULT_QUERY_GRID_HW = (24, 20)
#: Number of 3D query slots (``24 * 20``).
DEFAULT_NUM_QUERY_TOKENS = 480


def canvas_slot_coords(grid_h: int, grid_w: int) -> Tensor:
    """Row-major ``(row, col)`` coordinate of every slot on the canvas grid.

    Args:
        grid_h: Number of canvas rows.
        grid_w: Number of canvas columns.

    Returns:
        ``(grid_h * grid_w, 2)`` int64 tensor; row ``k`` is
        ``(k // grid_w, k % grid_w)``.

    This is the single source of truth for "slot ordering": both the student's
    slot position embedding and the teacher's pooled target flattening must
    agree with it, which is what the S2 slot-order assertion checks.
    """
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"grid_h and grid_w must be positive, got {grid_h}, {grid_w}.")
    rows = torch.arange(grid_h, dtype=torch.int64).repeat_interleave(grid_w)
    cols = torch.arange(grid_w, dtype=torch.int64).repeat(grid_h)
    return torch.stack([rows, cols], dim=1)


class DepthGroupQueryStream(nn.Module):
    """Learnable 3D query tokens with slot position encoding and optional noise.

    Args:
        num_query_tokens: Number of query slots (``num_views * grid_h * grid_w``).
        dim: Token width (matches the video backbone's hidden dim).
        query_init_std: Std of the random query init (WSA's ``future_query_init_std``).
        slot_pe_init_std: Std of the random slot-PE init.
        noise_std: Std of the additive Gaussian noise. ``0`` disables noise.
        slot_pe: When ``True`` the slot position embedding is a *learnable*
            parameter; when ``False`` it is a fixed 2D sinusoidal encoding over
            the canvas grid (row dims then col dims).
        num_views: Number of views the slots are grouped into (view-major order).
            v1 uses ``1``: the robotwin dataloader only yields the single
            L-shaped composite canvas, so the whole 24x20 grid is one view.
        grid_h: Number of canvas rows per view.
        grid_w: Number of canvas columns per view.
    """

    def __init__(
        self,
        num_query_tokens: int = DEFAULT_NUM_QUERY_TOKENS,
        dim: int = 3072,
        *,
        query_init_std: float = 0.02,
        slot_pe_init_std: float = 0.02,
        noise_std: float = 0.5,
        inference_noise_mode: str = "step",
        slot_pe: bool = True,
        num_views: int = 1,
        grid_h: int = DEFAULT_QUERY_GRID_HW[0],
        grid_w: int = DEFAULT_QUERY_GRID_HW[1],
    ) -> None:
        super().__init__()
        if num_query_tokens <= 0:
            raise ValueError(f"num_query_tokens must be positive, got {num_query_tokens}.")
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if num_views <= 0:
            raise ValueError(f"num_views must be positive, got {num_views}.")
        if grid_h <= 0 or grid_w <= 0:
            raise ValueError(f"grid_h and grid_w must be positive, got {grid_h}, {grid_w}.")
        if num_query_tokens % num_views != 0:
            raise ValueError(
                f"num_query_tokens ({num_query_tokens}) must be divisible by num_views ({num_views})."
            )
        tokens_per_view = num_query_tokens // num_views
        if tokens_per_view != grid_h * grid_w:
            raise ValueError(
                f"num_query_tokens={num_query_tokens} with num_views={num_views} implies {tokens_per_view} "
                f"tokens per view, but grid_h*grid_w={grid_h}x{grid_w} implies {grid_h * grid_w}."
            )
        if noise_std < 0:
            raise ValueError(f"noise_std must be non-negative, got {noise_std}.")

        self.num_query_tokens = int(num_query_tokens)
        self.dim = int(dim)
        self.num_views = int(num_views)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.tokens_per_view = int(tokens_per_view)
        self.noise_std = float(noise_std)
        self.inference_noise_mode = str(inference_noise_mode)
        if self.inference_noise_mode in ("False", "false", "none"):
            self.inference_noise_mode = "off"
        if str(self.inference_noise_mode) not in ("step", "fixed", "off", "none", "False", "false"):
            raise ValueError(
                f"inference_noise_mode must be 'step', 'fixed' or 'off', "
                f"got {self.inference_noise_mode!r}."
            )
        _inf_noise = torch.empty(1, self.num_query_tokens, self.dim)
        _inf_noise.normal_(generator=torch.Generator().manual_seed(0))
        self.register_buffer("inference_noise_tokens", _inf_noise, persistent=False)
        self.use_learnable_slot_pe = bool(slot_pe)

        query = torch.randn(1, self.num_query_tokens, self.dim) * float(query_init_std)
        self.query = nn.Parameter(query.squeeze(0).contiguous())

        if self.use_learnable_slot_pe:
            slot = torch.randn(self.num_query_tokens, self.dim) * float(slot_pe_init_std)
            self.slot_pe = nn.Parameter(slot)
        else:
            self.register_buffer(
                "slot_pe",
                _sinusoidal_canvas_slot_encoding(self.grid_h, self.grid_w, self.dim),
                persistent=False,
            )

    @property
    def num_parameters(self) -> int:
        """Total element count of the stream's own parameters."""
        return self.query.numel() + self.slot_pe.numel()

    @property
    def slot_coords(self) -> Tensor:
        """``(num_query_tokens, 2)`` row-major canvas coordinate of each slot."""
        return canvas_slot_coords(self.grid_h, self.grid_w)

    def forward(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        generator: Optional[torch.Generator] = None,
        add_noise: Optional[bool] = None,
    ) -> Tensor:
        """Build the query tokens for one batch.

        Args:
            batch_size: Number of samples in the batch.
            device: Target device.
            dtype: Target dtype.
            generator: Optional RNG for the noise (reproducibility).
            add_noise: Override the module-level noise switch. ``None`` means
                "use :attr:`noise_std`"; ``False`` means no noise.

        Returns:
            ``(batch_size, num_query_tokens, dim)`` query tokens, with slot
            ``k`` corresponding to canvas cell ``(k // grid_w, k % grid_w)``.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

        base = self.query.unsqueeze(0) + self.slot_pe.unsqueeze(0)
        tokens = base.expand(batch_size, -1, -1).to(device=device, dtype=dtype)

        use_noise = self.noise_std > 0.0 if add_noise is None else bool(add_noise)
        if use_noise and self.noise_std > 0.0 and (not self.training) and add_noise is None:
            if self.inference_noise_mode in ("off", "none", "False", "false"):
                use_noise = False
            elif self.inference_noise_mode == "fixed":
                fixed = self.inference_noise_tokens.expand(batch_size, -1, -1).to(
                    device=device, dtype=dtype
                )
                return tokens + fixed * self.noise_std
        if use_noise and self.noise_std > 0.0:
            noise = torch.randn(
                batch_size,
                self.num_query_tokens,
                self.dim,
                device=device,
                dtype=dtype,
                generator=generator,
            )
            tokens = tokens + noise * self.noise_std
        return tokens

    def extra_repr(self) -> str:
        return (
            f"num_query_tokens={self.num_query_tokens}, dim={self.dim}, "
            f"num_views={self.num_views}, grid=({self.grid_h}, {self.grid_w}), "
            f"noise_std={self.noise_std}, learnable_slot_pe={self.use_learnable_slot_pe}"
        )


def _sinusoidal_1d(length: int, dim: int) -> Tensor:
    """Fixed sinusoidal encoding for ``length`` positions, shaped ``(length, dim)``."""
    if dim % 2 != 0:
        raise ValueError(f"sinusoidal encoding needs an even dim, got {dim}.")
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    half_dim = torch.arange(dim // 2, dtype=torch.float32)
    div_term = torch.exp(-math.log(10000.0) * (2.0 * half_dim / dim))
    angle = position * div_term.unsqueeze(0)
    encoding = torch.zeros(length, dim, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(angle)
    encoding[:, 1::2] = torch.cos(angle)
    return encoding


def _sinusoidal_canvas_slot_encoding(grid_h: int, grid_w: int, dim: int) -> Tensor:
    """Fixed 2D sinusoidal slot encoding over the canvas grid.

    The first half of the channels encodes the canvas *row*, the second half
    the canvas *column*; slots are laid out row-major, i.e. slot ``k`` sits at
    ``(k // grid_w, k % grid_w)``.

    Returns:
        ``(grid_h * grid_w, dim)`` float tensor.
    """
    if dim % 4 != 0:
        raise ValueError(
            f"2D sinusoidal slot encoding splits dim into two even halves, so dim must be divisible by 4, got {dim}."
        )
    row_dim = dim // 2
    col_dim = dim - row_dim
    coords = canvas_slot_coords(grid_h, grid_w)
    rows = _sinusoidal_1d(grid_h, row_dim)[coords[:, 0]]
    cols = _sinusoidal_1d(grid_w, col_dim)[coords[:, 1]]
    return torch.cat([rows, cols], dim=1).contiguous()


# ---------------------------------------------------------------------------
# Readout heads, spec and shared-backbone injection (R-P1 path 1)
# ---------------------------------------------------------------------------


#: Backbone layers the teacher is distilled from, and the layer weights of the
#: per-layer loss (WSA's ``_percent_aligned_future_3d_query_layers`` prior).
DA3_LARGE_TEACHER_LAYERS: tuple[int, ...] = (11, 15, 19, 23)
#: Per-layer loss weights, aligned with :data:`DA3_LARGE_TEACHER_LAYERS`.
DEFAULT_LAYER_WEIGHTS: tuple[float, ...] = (1.0, 1.2, 1.4, 1.6)



#: Fallback teacher feature width when the checkpoint config is unreadable.
DEFAULT_TEACHER_DIM = 2048


def _read_teacher_config(teacher_model: Optional[str]) -> Optional[dict]:
    """Read ``net.out_layers`` / ``head.dim_in`` from a DA3 checkpoint's config.

    Both numbers are properties of the *checkpoint*, not of the architecture:
    a DA3 backbone only exposes a strided subset of its blocks, and the head
    width follows the variant (vitl -> 1024, vitg -> 2048). Guessing them cost
    us a run that died with "Requested DA3 layers (11, 15, 19, 23) are not
    available from teacher backbone layers (4, 11, 17, 23)".
    """
    if not teacher_model:
        return None
    config_path = Path(str(teacher_model))
    if config_path.is_dir():
        config_path = config_path / "config.json"
    if not config_path.is_file():
        return None
    try:
        import json

        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    cfg = raw.get("config") if isinstance(raw.get("config"), dict) else raw
    if not isinstance(cfg, dict):
        return None
    net = cfg.get("net") or {}
    head = cfg.get("head") or {}
    out_layers = net.get("out_layers")
    dim_in = head.get("dim_in")
    if not out_layers and not dim_in:
        return None
    return {
        "out_layers": [int(layer) for layer in out_layers] if out_layers else None,
        "dim_in": int(dim_in) if dim_in else None,
    }

def resolve_readout_layers(
    teacher_layers: Sequence[int],
    num_student_layers: int,
    *,
    max_teacher_layer: Optional[int] = None,
) -> tuple[int, ...]:
    """Map teacher layer indices onto student (trunk) layer indices.

    Same relative-depth formula as WSA's
    ``_percent_aligned_future_3d_query_layers``:
    ``round(teacher_layer / max_teacher_layer * (num_student_layers - 1))``.

    For DA3-LARGE ``(11, 15, 19, 23)`` on a 30-layer trunk this yields
    ``(14, 19, 24, 29)``.
    """
    teacher = tuple(int(layer) for layer in teacher_layers)
    if not teacher:
        raise ValueError("teacher_layers must be non-empty.")
    if any(layer < 0 for layer in teacher):
        raise ValueError(f"teacher_layers must be non-negative, got {teacher}.")
    deepest_teacher = int(max_teacher_layer) if max_teacher_layer is not None else max(teacher)
    if deepest_teacher <= 0:
        raise ValueError(f"max_teacher_layer must be positive, got {deepest_teacher}.")
    last_student_layer = int(num_student_layers) - 1
    if last_student_layer <= 0:
        raise ValueError(f"num_student_layers must be >= 2, got {num_student_layers}.")

    mapped = {
        min(last_student_layer, max(0, round(layer / deepest_teacher * last_student_layer)))
        for layer in teacher
    }
    return tuple(sorted(mapped))


@dataclass(frozen=True)
class DepthGroupSpec:
    """Immutable, hashable description of one depth-group configuration.

    Carries geometry only — no tensors, no modules — so it can be threaded
    through the MoT driver without touching its checkpoint-free contract.
    """

    num_query_tokens: int = DEFAULT_NUM_QUERY_TOKENS
    grid_h: int = DEFAULT_QUERY_GRID_HW[0]
    grid_w: int = DEFAULT_QUERY_GRID_HW[1]
    dim: int = 3072
    teacher_dim: int = 2048
    teacher_layers: tuple[int, ...] = DA3_LARGE_TEACHER_LAYERS
    readout_layers: tuple[int, ...] = (14, 19, 24, 29)
    readout: str = "linear"
    #: ``"zero"`` pins the whole trunk (video + 3D) to timestep 0 (R-TS,
    #: depth-group arm); ``"inherit"`` lets the 3D tokens take the sampled
    #: video timestep (R-TS, control arm).
    timestep_mode: str = "zero"
    noise_std: float = 0.5
    #: Inference-time behaviour of the query-token noise.
    #: "step"  = re-draw every forward (legacy default)
    #: "fixed" = one pre-generated, seed-0 noise block reused for the whole
    #:           sampling trajectory (WSA's Future3DExpert behaviour)
    #: "off"   = no noise at inference
    inference_noise_mode: str = "step"
    slot_pe: bool = True
    rope_theta: float = 10000.0
    #: P02 opt-in: "1d" (legacy R-P1) or "spatial_3d" (Wan-aligned 3D spatial-temporal RoPE).
    rope_mode: str = "1d"
    #: Temporal index assigned to query tokens under ``rope_mode="spatial_3d"`` (default 1.0).
    rope_temporal_index: float = 1.0
    #: P02 opt-in: split 3-camera L-canvas before frozen teacher (False = legacy stitched).
    per_view_canvas: bool = False
    #: W6-2 opt-in: zero-init / adaptive gate on aux tokens ('none' | 'scalar' | 'per_view' | 'context_adaptive').
    aux_gate_mode: str = "none"
    aux_gate_init_alpha: float = 0.0
    #: P07 opt-in: whether aux query tokens attend to action tokens (True = legacy; False = causal
    #: observation-only aux preventing training action-leakage & enabling exact 1-pass Aux-KV prefill).
    aux_sees_action: bool = True
    #: WU-4 opt-in (Flamingo-MoT Exact Zero-Shock Gate): decouple Action->Aux attention into
    #: SDPA(Q_a, [K_v, K_a]) + tanh(beta_l) * SDPA(Q_a, K_aux) with beta_l=0 at Step 0,
    #: guaranteeing exact 0.000000 Step-0 B0 perturbation (zero Softmax-denominator dilution)
    #: with full unit gradient sech^2(0)=1.0.
    action_aux_residual_gate: bool = False
    num_trunk_layers: int = 30
    #: P08 opt-in: first MoT layer where ActionDiT attends to aux tokens (0 = legacy all layers;
    #: e.g. 14 = skip unsupervised early layers 0..13 to prevent noisy query pollution).
    aux_injection_start_layer: int = 0
    #: Mutual-GeMo opt-in: when True (and future video frames are present), preserve B0's
    #: mutual Action<->FutureVideo attention edges instead of severing them at Step 0.
    action_sees_future_video: bool = False
    #: Mutual-GeMo opt-in: whether future video frames attend ungated to aux tokens
    #: (True = legacy; False = prevents 480 untrained aux tokens from diluting future
    #: video Softmax at Step 0 when warm-starting from B0).
    future_video_sees_aux: bool = True
    #: Mutual-GeMo v3 opt-in: probability (during training only) of dropping
    #: Action<->FutureVideo attention edges to break modality laziness and force
    #: Flamingo gates + GeMo queries to supply strong 3D/motion cues. Always 0 in eval.
    future_video_drop_prob: float = 0.0
    #: Test-time Flamingo gate calibration multiplier (1.0 = raw trained alpha;
    #: e.g. 0.25 compensates for future_video_drop_prob > 0 over-amplification when
    #: FutureVideo is 100% present at inference, analogous to inverted dropout).
    action_aux_gate_scale: float = 1.0
    #: Mutual-GeMo v4 opt-in: probability (training only) of applying strong
    #: temporally-consistent OOD appearance corruption to the STUDENT video
    #: while keeping frozen DA3/CoTracker3 teachers on 100% CLEAN RGB.
    #: Zero train/test attention-mask mismatch; default 0.0 preserves R1.
    student_ood_aug_prob: float = 0.0
    #: Mutual-GeMo v5 opt-in: conditional probability (within OOD-augmented
    #: student clips) of applying extra Gaussian blur to future frames
    #: ``frames[1:]`` ONLY so ActionDiT cannot cheat off pixel-sharp GT future
    #: silhouettes while keeping attention masks 100% train/test identical.
    student_ood_future_blur_prob: float = 0.0
    #: Mutual-GeMo v6 opt-in: rank of zero-init per-layer cross-modal Aux->Action
    #: translator (K/V residual adapters + zero-init output projection) on layers
    #: [aux_injection_start_layer..num_trunk_layers-1]. 0 = disabled (R1 default).
    action_aux_bridge_rank: int = 0
    #: Mutual-GeMo v6 opt-in: training-only probability of sampling high-noise
    #: future video timesteps (sigma >= high_noise_future_video_min_sigma) so
    #: ActionDiT cannot cheat off clean GT future arm silhouettes while keeping
    #: attention masks 100% identical between train and test. 0.0 = R1 default.
    high_noise_future_video_prob: float = 0.0
    high_noise_future_video_min_sigma: float = 0.85
    #: GeMo-REPA v7 opt-in: align VideoDiT's own first-frame hidden states
    #: ``vstate.hidden_states[:, :tokens_per_frame, :]`` directly to clean
    #: DA3 + CoTracker3 teachers with ZERO extra aux tokens at train or eval
    #: (0 ms inference overhead, native B0 attention mask & speed).
    direct_video_repa: bool = False
    #: GeMo-REPA v7 opt-in: upgrade student OOD augmentation with temporally
    #: consistent RGB color-temperature tint, 2D directional illumination
    #: gradient/shadow, multi-distractor clutter patches, and mild sensor noise.
    student_ood_rich_dr: bool = False
    #: GeMo-REPA v8 opt-in: override opaque clutter/cutout probability
    #: (-1.0 = default behavior; 0.0 = disable rectangles so tiny 1-cm targets
    #: like turn_switch are never occluded).
    student_ood_clutter_prob: float = -1.0
    #: GeMo-REPA v9 opt-in: override Gaussian blur probability (-1.0 = default
    #: 0.25; 0.0 = sharpness-preserving DR so 10-px switch edges stay crisp).
    student_ood_blur_prob: float = -1.0
    #: GeMo-REPA v8 opt-in: zero-extra-VRAM self-anchoring weights that distill
    #: frozen B0's exact clean-frame action/video velocity into the OOD-perturbed
    #: LoRA student via ``disable_lora(self)`` inside ``torch.no_grad()``.
    b0_anchor_action_weight: float = 0.0
    b0_anchor_video_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.num_query_tokens != self.grid_h * self.grid_w:
            raise ValueError(
                f"num_query_tokens ({self.num_query_tokens}) must equal grid_h*grid_w "
                f"({self.grid_h}x{self.grid_w} = {self.grid_h * self.grid_w})."
            )
        if self.readout not in ("linear", "perceiver"):
            raise ValueError(f"readout must be 'linear' or 'perceiver', got {self.readout!r}.")
        if self.timestep_mode not in ("zero", "inherit"):
            raise ValueError(f"timestep_mode must be 'zero' or 'inherit', got {self.timestep_mode!r}.")
        if str(self.inference_noise_mode) not in ("step", "fixed", "off", "none", "False", "false"):
            raise ValueError(
                f"inference_noise_mode must be 'step', 'fixed' or 'off', "
                f"got {self.inference_noise_mode!r}."
            )
        if str(self.rope_mode) not in ("1d", "spatial_3d"):
            raise ValueError(f"rope_mode must be '1d' or 'spatial_3d', got {self.rope_mode!r}.")
        if str(self.aux_gate_mode) not in ("none", "scalar", "per_view", "context_adaptive"):
            raise ValueError(
                f"aux_gate_mode must be 'none', 'scalar', 'per_view' or 'context_adaptive', "
                f"got {self.aux_gate_mode!r}."
            )
        if int(self.aux_injection_start_layer) < 0:
            raise ValueError(
                f"aux_injection_start_layer must be non-negative, got {self.aux_injection_start_layer!r}."
            )

    @property
    def layer_weights(self) -> tuple[float, ...]:
        """Per-readout-layer loss weight, aligned index-wise with :attr:`readout_layers`.

        ``DEFAULT_LAYER_WEIGHTS`` is indexed by *teacher* layer, but the
        teacher -> student mapping (see :func:`resolve_readout_layers`) can
        collapse two teacher layers onto one student layer. The weights are
        therefore pushed through the same mapping and averaged where a student
        layer ends up shared, so this is always exactly as long as
        :attr:`readout_layers`.
        """
        if len(self.teacher_layers) != len(DEFAULT_LAYER_WEIGHTS):
            return tuple(1.0 for _ in self.readout_layers)
        deepest_teacher = max(self.teacher_layers)
        last_readout = max(self.readout_layers)
        if deepest_teacher <= 0 or last_readout <= 0:
            return tuple(1.0 for _ in self.readout_layers)

        buckets: dict[int, list[float]] = {}
        for teacher_layer, weight in zip(self.teacher_layers, DEFAULT_LAYER_WEIGHTS, strict=True):
            mapped = min(last_readout, max(0, round(teacher_layer / deepest_teacher * last_readout)))
            buckets.setdefault(mapped, []).append(weight)
        return tuple(
            float(sum(bucket) / len(bucket)) if (bucket := buckets.get(layer)) else 1.0
            for layer in self.readout_layers
        )


class DepthGroupReadout(nn.Module):
    """One projection head per readout layer (v1: ``Linear(dim -> teacher_dim)``).

    R-Q2: v1 ships the Linear head; ``perceiver`` is a phase-2 switch and is
    rejected here so a mis-set config fails loudly instead of silently running
    an unimplemented path.
    """

    def __init__(
        self,
        readout_layers: Sequence[int],
        dim: int,
        teacher_dim: int,
        *,
        readout: str = "linear",
    ) -> None:
        super().__init__()
        layers = tuple(int(layer) for layer in readout_layers)
        if not layers:
            raise ValueError("readout_layers must be non-empty.")
        if len(set(layers)) != len(layers):
            raise ValueError(f"readout_layers must be unique, got {layers}.")
        if any(layer < 0 for layer in layers):
            raise ValueError(f"readout_layers must be non-negative, got {layers}.")
        if readout != "linear":
            raise ValueError(
                f"readout={readout!r} is not implemented in v1 (R-Q2 defers perceiver to phase 2). "
                "Set depth_group.readout='linear'."
            )

        self.readout_layers = layers
        self.readout = readout
        self.dim = int(dim)
        self.teacher_dim = int(teacher_dim)
        self.heads = nn.ModuleList([nn.Linear(int(dim), int(teacher_dim)) for _ in layers])

    @property
    def layer_to_head(self) -> dict[int, nn.Module]:
        return dict(zip(self.readout_layers, self.heads, strict=True))

    def forward(self, hidden_by_layer: Mapping[int, Tensor]) -> list[Tensor]:
        """Project the collected per-layer 3D hidden states.

        Args:
            hidden_by_layer: ``{layer_index: (B, num_query_tokens, dim)}``.

        Returns:
            One ``(B, num_query_tokens, teacher_dim)`` tensor per readout layer,
            ordered like :attr:`readout_layers`.
        """
        missing = [layer for layer in self.readout_layers if layer not in hidden_by_layer]
        if missing:
            raise KeyError(
                f"DepthGroupReadout expects hidden states for readout layers {self.readout_layers}; "
                f"missing {missing}."
            )
        return [head(hidden_by_layer[layer]) for head, layer in zip(self.heads, self.readout_layers, strict=True)]

    def extra_repr(self) -> str:
        return f"readout_layers={self.readout_layers}, dim={self.dim}, teacher_dim={self.teacher_dim}"


class DepthGroupStream(nn.Module):
    """The whole depth-group student side: query tokens + readout heads.

    Owns every *new* parameter the depth-group arm introduces, so a B0
    checkpoint load leaves exactly these randomly initialised (V5) and a save
    carries them (they are registered submodules of the architecture).
    """

    def __init__(
        self,
        spec: DepthGroupSpec = DepthGroupSpec(),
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
            inference_noise_mode=getattr(spec, "inference_noise_mode", "step"),
            slot_pe=spec.slot_pe,
            num_views=1,
            grid_h=spec.grid_h,
            grid_w=spec.grid_w,
        )
        self.readout = DepthGroupReadout(
            spec.readout_layers,
            dim=spec.dim,
            teacher_dim=spec.teacher_dim,
            readout=spec.readout,
        )
        # W6-2 opt-in zero-init / adaptive gate (None when aux_gate_mode='none' -> R1 0 extra params).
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
        """``(B, num_query_tokens, dim)`` query tokens for one batch."""
        tokens = self.query_stream(batch_size, device, dtype, generator=generator, add_noise=add_noise)
        if self.aux_gate is not None:
            tokens = self.aux_gate(tokens, context=context, context_mask=context_mask)
        return tokens

    def predict(self, hidden_by_layer: Mapping[int, Tensor]) -> list[Tensor]:
        """Run the readout heads on the collected 3D hidden states."""
        return self.readout(hidden_by_layer)


def depth_group_spec_from_config(
    cfg: Optional[Mapping[str, object]],
    *,
    num_trunk_layers: Optional[int] = None,
    trunk_dim: Optional[int] = None,
) -> Optional[DepthGroupSpec]:
    """Build a :class:`DepthGroupSpec` from a config mapping, or ``None``.

    Returns ``None`` (R1: depth-group fully disabled, official path untouched)
    when the ``depth_group`` block is absent or ``enable`` is false.
    """
    if not cfg:
        return None
    block = cfg.get("depth_group")
    if not block:
        return None
    if not bool(block.get("enable", False)):
        return None

    # ``grid_hw`` may be absent entirely, or present as (None, None) when the
    # caller only overrode ``enable`` — a tuple of Nones is *truthy*, so a plain
    # ``if grid else`` would sail past the guard and blow up on int(None).
    grid = block.get("grid_hw")
    if grid is None:
        grid_h_raw, grid_w_raw = block.get("grid_h"), block.get("grid_w")
        grid = (grid_h_raw, grid_w_raw) if (grid_h_raw is not None and grid_w_raw is not None) else None
    if grid is not None and len(tuple(grid)) != 2:
        raise ValueError(f"depth_group.grid_hw must be a (h, w) pair, got {grid!r}.")
    grid_h = int(grid[0]) if grid else DEFAULT_QUERY_GRID_HW[0]
    grid_w = int(grid[1]) if grid else DEFAULT_QUERY_GRID_HW[1]

    num_query_tokens = int(block.get("num_query_tokens", grid_h * grid_w))

    # Teacher geometry must come from the *checkpoint*, not from a guess: a
    # DA3 checkpoint only exposes a strided subset of its blocks, and its head
    # width depends on the variant (vitl -> 1024, vitg -> 2048). Reading the
    # sidecar config keeps the readout layer mapping (which is derived from
    # teacher_layers) consistent with what the port will actually expose.
    teacher_cfg = _read_teacher_config(block.get("teacher_model"))
    if "teacher_layers" in block and block.get("teacher_layers"):
        teacher_layers = tuple(int(layer) for layer in block["teacher_layers"])
    elif teacher_cfg is not None and teacher_cfg.get("out_layers"):
        available = tuple(int(layer) for layer in teacher_cfg["out_layers"])
        teacher_layers = available[-len(DA3_LARGE_TEACHER_LAYERS) :]
    else:
        teacher_layers = DA3_LARGE_TEACHER_LAYERS

    if block.get("teacher_dim"):
        teacher_dim_resolved = int(block["teacher_dim"])
    elif teacher_cfg is not None and teacher_cfg.get("dim_in"):
        teacher_dim_resolved = int(teacher_cfg["dim_in"])
    else:
        teacher_dim_resolved = DEFAULT_TEACHER_DIM

    readout_layers = block.get("readout_layers")
    if readout_layers:
        resolved_readout = tuple(int(layer) for layer in readout_layers)
    elif num_trunk_layers is not None:
        resolved_readout = resolve_readout_layers(teacher_layers, int(num_trunk_layers))
    else:
        resolved_readout = (14, 19, 24, 29)

    dim_cfg = block.get("dim")
    trunk_dim_resolved = int(dim_cfg) if dim_cfg else int(trunk_dim or 3072)
    return DepthGroupSpec(
        num_query_tokens=num_query_tokens,
        grid_h=grid_h,
        grid_w=grid_w,
        dim=trunk_dim_resolved,
        teacher_dim=teacher_dim_resolved,
        teacher_layers=teacher_layers,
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
    )


def _resolve_query_timestep(timestep: Optional[Tensor], spec: DepthGroupSpec) -> Tensor:
    """Timestep used to modulate the 3D block (R-TS)."""
    if timestep is None:
        raise ValueError("inject_depth_group_tokens needs `timestep` when the trunk uses per-token t_mod.")
    if spec.timestep_mode == "zero":
        return torch.zeros_like(timestep)
    return timestep


def inject_depth_group_tokens(
    vstate: "BlockLoopState",
    tokens: Tensor,
    *,
    spec: DepthGroupSpec = DepthGroupSpec(),
    timestep: Optional[Tensor] = None,
) -> "BlockLoopState":
    """Append the 3D query block to a video-backbone state (R-P1 path 1).

    Path 1 means the 3D tokens ride the **shared trunk**: they are appended to
    ``vstate.hidden_states`` so every DiT block's AdaLN / QKV / cross-attn /
    FFN runs over them, exactly like the video tokens.

    Three state fields must grow in lockstep, otherwise the block maths
    broadcasts against the wrong token count:

    - ``hidden_states``: ``[video | 3D]``
    - ``rope_freqs``: video grid frequencies ++ 1D frequencies for the 480 slots
      (R-P1: independent 1D RoPE, theta=10000, inserted after the video grid)
    - ``time_mod``: only when it is per-token 4D ``(B, L, 6, dim)``; the 3D
      block inherits the trunk timestep (0 for the depth-group arm per R-TS)

    ``grid_frames/grid_height/grid_width`` are deliberately left untouched —
    they describe the *video* patch grid and are what ``finalize`` /
    ``compute_video_tokens_per_frame`` read.
    """
    hidden = vstate.hidden_states
    if hidden.dim() != 3:
        raise ValueError(f"vstate.hidden_states must be 3D (B, L, D), got {tuple(hidden.shape)}.")
    if tokens.dim() != 3:
        raise ValueError(f"3D query tokens must be 3D (B, N, D), got {tuple(tokens.shape)}.")
    if tokens.shape[0] != hidden.shape[0]:
        raise ValueError(
            f"3D query token batch ({tokens.shape[0]}) does not match the video batch ({hidden.shape[0]})."
        )
    if tokens.shape[2] != hidden.shape[2]:
        raise ValueError(
            f"3D query token dim ({tokens.shape[2]}) does not match the video dim ({hidden.shape[2]})."
        )

    num_query_tokens = tokens.shape[1]
    vstate.hidden_states = torch.cat([hidden, tokens.to(device=hidden.device, dtype=hidden.dtype)], dim=1)
    rope_mode = str(getattr(spec, "rope_mode", "1d"))
    vstate.rope_freqs = extend_freqs_with_query_tokens(
        vstate.rope_freqs,
        num_query_tokens,
        theta=spec.rope_theta,
        rope_mode=rope_mode,
        grid_hw=(spec.grid_h, spec.grid_w),
        video_grid_hw=(int(vstate.grid_height), int(vstate.grid_width)),
        temporal_index=float(getattr(spec, "rope_temporal_index", 1.0)),
    )

    time_mod = vstate.time_mod
    if time_mod.dim() == 4:  # (B, L, 6, dim) per-token modulation
        dit = (vstate.extras or {}).get("dit")
        if dit is None:
            raise RuntimeError(
                "inject_depth_group_tokens needs `vstate.extras['dit']` to build the 3D block's per-token t_mod."
            )
        query_timestep = _resolve_query_timestep(timestep, spec)
        query_t_mod = build_sample_t_mod(
            query_timestep, num_query_tokens, dit=dit, batch_size=hidden.shape[0]
        )
        vstate.time_mod = torch.cat([time_mod, query_t_mod.to(dtype=time_mod.dtype)], dim=1)
    elif time_mod.dim() == 3:
        # (B, 6, dim) sample-level modulation. It *would* broadcast over the
        # appended tokens, but the DiT block expands it to per-token form using
        # the *video* length — which then collides with the now-longer
        # hidden_states ("size of tensor a (600) must match tensor b (120)").
        # Expand it here so it already covers video + 3D. Under
        # ``timestep_mode="zero"`` the pipeline timestep is already pinned to 0,
        # so the 3D block legitimately shares the (zeroed) video modulation;
        # under "inherit" it shares the sampled timestep by design.
        total_tokens = hidden.shape[1] + num_query_tokens
        vstate.time_mod = time_mod.unsqueeze(1).expand(-1, total_tokens, -1, -1).contiguous()
    else:
        raise ValueError(f"vstate.time_mod must be 3D or 4D, got {tuple(time_mod.shape)}.")

    return vstate


def extract_depth_group_tokens(
    vstate: "BlockLoopState", num_query_tokens: int
) -> tuple["BlockLoopState", Tensor]:
    """Strip the 3D block back out of ``vstate`` before ``finalize``.

    ``finalize`` unpatchifies ``hidden_states`` into ``(B, C, F, H, W)`` using
    the video patch grid, so the 3D block must not survive into it.
    """
    hidden = vstate.hidden_states
    if num_query_tokens <= 0:
        raise ValueError(f"num_query_tokens must be positive, got {num_query_tokens}.")
    num_video_tokens = hidden.shape[1] - num_query_tokens
    if num_video_tokens <= 0:
        raise ValueError(
            f"vstate.hidden_states has {hidden.shape[1]} tokens, cannot extract {num_query_tokens} query tokens."
        )

    query_hidden = hidden[:, num_video_tokens:, :]
    vstate.hidden_states = hidden[:, :num_video_tokens, :]
    vstate.rope_freqs = vstate.rope_freqs[:num_video_tokens]
    if vstate.time_mod.dim() == 4:
        vstate.time_mod = vstate.time_mod[:, :num_video_tokens]
    return vstate, query_hidden


__all__ = [
    "DA3_LARGE_TEACHER_LAYERS",
    "DEFAULT_LAYER_WEIGHTS",
    "DEFAULT_NUM_QUERY_TOKENS",
    "DEFAULT_QUERY_GRID_HW",
    "DepthGroupQueryStream",
    "DepthGroupReadout",
    "DepthGroupSpec",
    "DepthGroupStream",
    "canvas_slot_coords",
    "extract_depth_group_tokens",
    "inject_depth_group_tokens",
    "resolve_readout_layers",
]
