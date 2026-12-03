"""DA3 backbone teacher (ported from WSA) for depth-group distillation.

Ported from ``lerobot/policies/WSA_Base/da3_teacher.py`` (WSA reference
implementation) with two changes:

1. ``spatial_pool_to_queries`` is added: it folds the teacher's per-view
   patch-token grid (36x36) down to the **24x20 canvas grid** the depth-group
   student uses (R-Q1 of the v1.1 design addendum), so a single teacher forward
   produces a target that lines up slot-for-slot with the student's 3D query
   stream. The pool target is *not square* on purpose: it matches the video
   latent's ``(24, 20)`` spatial grid, i.e. the robotwin 384x320 canvas.
2. The teacher is exposed through a thin ``DA3TeacherPort`` wrapper that owns
   the frozen backbone and the pooling, so the architecture only deals with
   ``(B, 480, 2048)`` targets.

Slot-order contract
-------------------
Pooled slot ``k`` on the teacher side must describe the same canvas region as
slot ``k`` on the student side. Both sides flatten **row-major over the 24x20
canvas**: pooled slot ``k`` is the pooled grid cell ``(k // 20, k % 20)``.
:func:`pooled_slot_windows` exposes the exact source patch window behind each
slot so tests can pin this down numerically (S2 slot-order assertion in
``tests/test_depth_group_slot_order.py``).

Nothing in this module touches the training graph: the backbone is frozen
(``requires_grad_(False)``) and forward is wrapped in ``torch.inference_mode``
by the caller.
"""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

logger = logging.getLogger(__name__)

_DA3_REFERENCE_LOG_PATCHED = False

#: Teacher patch grid side for DA3 at ``process_res=504`` (36 * 14 = 504).
DEFAULT_TEACHER_GRID_SIZE = 36
#: Canvas grid the teacher pools down to (== video latent spatial grid).
DEFAULT_QUERY_GRID_HW: Tuple[int, int] = (24, 20)
#: Number of pooled query slots per view (``24 * 20``).
DEFAULT_NUM_QUERY_TOKENS = 480

GridSize = Union[int, Sequence[int], Tuple[int, int]]


def _normalize_grid(query_grid_size: GridSize) -> Tuple[int, int]:
    """Normalize a square or ``(h, w)`` query grid spec into ``(grid_h, grid_w)``."""
    if isinstance(query_grid_size, int):
        grid_h = grid_w = int(query_grid_size)
    else:
        values = tuple(int(v) for v in query_grid_size)
        if len(values) != 2:
            raise ValueError(f"query_grid_size must be an int or a 2-sequence, got {query_grid_size!r}.")
        grid_h, grid_w = values
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"query grid dimensions must be positive, got ({grid_h}, {grid_w}).")
    return grid_h, grid_w


def adaptive_pool_windows(in_size: int, out_size: int) -> list[Tuple[int, int]]:
    """Exact ``[start, end)`` input window used by ``adaptive_avg_pool2d``.

    Mirrors PyTorch's kernel: ``start = floor(j * in / out)``,
    ``end = ceil((j + 1) * in / out)``. When ``in`` is not a multiple of
    ``out`` the windows **overlap by one** element, which is expected.

    Args:
        in_size: Input extent along one spatial axis.
        out_size: Output extent along the same axis.

    Returns:
        ``out_size`` half-open ``(start, end)`` index ranges.
    """
    if in_size <= 0 or out_size <= 0:
        raise ValueError(f"in_size and out_size must be positive, got {in_size}, {out_size}.")
    if out_size > in_size:
        raise ValueError(
            f"out_size ({out_size}) must not exceed in_size ({in_size}); "
            "adaptive_avg_pool2d cannot upsample."
        )
    windows: list[Tuple[int, int]] = []
    for out_idx in range(out_size):
        start = (out_idx * in_size) // out_size
        end = ((out_idx + 1) * in_size + out_size - 1) // out_size  # ceil division
        if end <= start:
            end = start + 1
        windows.append((start, end))
    return windows


def pooled_slot_windows(
    grid_size: int,
    query_grid_size: GridSize = DEFAULT_QUERY_GRID_HW,
) -> list[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Source patch window behind every pooled slot.

    Args:
        grid_size: Side of the teacher patch grid (36).
        query_grid_size: ``(grid_h, grid_w)`` of the pooled canvas grid.

    Returns:
        ``grid_h * grid_w`` entries, one per pooled slot in **row-major** order.
        Entry ``k`` is ``((row_start, row_end), (col_start, col_end))`` into the
        teacher's ``(grid_size, grid_size)`` patch grid.
    """
    grid_h, grid_w = _normalize_grid(query_grid_size)
    row_windows = adaptive_pool_windows(grid_size, grid_h)
    col_windows = adaptive_pool_windows(grid_size, grid_w)
    return [(row_windows[row], col_windows[col]) for row in range(grid_h) for col in range(grid_w)]


def patch_da3_reference_view_logger_once() -> None:
    """Silence DA3's per-reference-view log spam (patched once per process)."""
    global _DA3_REFERENCE_LOG_PATCHED
    if _DA3_REFERENCE_LOG_PATCHED:
        return

    try:
        vision_transformer = importlib.import_module("depth_anything_3.model.dinov2.vision_transformer")
    except ImportError:
        return

    vt_logger = getattr(vision_transformer, "logger", None)
    if vt_logger is None or not hasattr(vt_logger, "info"):
        return

    original_info = vt_logger.info
    seen_reference_log = False

    def info_once(*args, **kwargs):
        nonlocal seen_reference_log
        if args:
            first_arg = str(args[0])
            if first_arg.startswith("Selecting reference view using strategy:"):
                if seen_reference_log:
                    return
                seen_reference_log = True
        return original_info(*args, **kwargs)

    vt_logger.info = info_once
    _DA3_REFERENCE_LOG_PATCHED = True


DA3_BACKBONE_DEFAULTS = {
    "large": {
        "teacher_layers": (11, 15, 19, 23),
        "query_dim": 2048,
    },
    "giant": {
        "teacher_layers": (19, 27, 33, 39),
        "query_dim": 3072,
    },
}


def infer_da3_backbone_profile(model_path_or_name: str) -> str:
    """Map a checkpoint name to its backbone profile ("large" / "giant")."""
    lowered = str(model_path_or_name).lower()
    if "giant" in lowered or "vitg" in lowered:
        return "giant"
    if "large" in lowered or "vitl" in lowered:
        return "large"
    return "giant"


def resolve_da3_backbone_defaults(model_path_or_name: str, variant: str = "auto") -> dict:
    """Resolve the default teacher layers / query dim for a DA3 variant."""
    normalized_variant = variant.lower()
    if normalized_variant == "auto":
        normalized_variant = infer_da3_backbone_profile(model_path_or_name)
    if normalized_variant not in DA3_BACKBONE_DEFAULTS:
        raise ValueError(f"Unsupported DA3 variant {variant!r}. Expected one of: auto, large, giant.")
    return DA3_BACKBONE_DEFAULTS[normalized_variant]


def resolve_da3_import(code_root: Optional[str]) -> type:
    """Import ``DepthAnything3`` from the installed package or a local checkout."""
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as first_exc:
        if code_root is None:
            raise ImportError(
                "Failed to import DepthAnything3. Install the `depth_anything_3` package or set "
                "`policy.da3_code_root` to a standalone DA3 repository root or its `src` directory."
            ) from first_exc

        candidate = Path(code_root).expanduser().resolve()
        candidate_src = candidate / "src" if (candidate / "src").exists() else candidate
        candidate_src_str = str(candidate_src)
        if not candidate_src.exists():
            raise FileNotFoundError(
                f"policy.da3_code_root={code_root!r} does not exist or does not contain a `src` directory"
            )
        if candidate_src_str not in sys.path:
            sys.path.append(candidate_src_str)
        try:
            from depth_anything_3.api import DepthAnything3
        except ImportError as second_exc:
            raise ImportError(
                "Failed to import DepthAnything3 from the configured `policy.da3_code_root`. "
                "Expected a standalone DA3 checkout or installed `depth_anything_3` package."
            ) from second_exc

    return DepthAnything3


@torch.no_grad()
def spatial_pool_to_queries(
    features: Sequence[Tensor],
    *,
    num_views: int = 1,
    grid_size: int = DEFAULT_TEACHER_GRID_SIZE,
    query_grid_size: GridSize = DEFAULT_QUERY_GRID_HW,
) -> list[Tensor]:
    """Pool per-view patch-token grids down to the student's canvas query grid.

    Pure function (no module state) so the geometry can be unit-tested without
    loading the DA3 weights.

    Args:
        features: Per-layer tensors shaped ``(B, V * P, feature_dim)`` as
            returned by :meth:`DA3BackboneTeacher.forward`.
        num_views: Number of views ``V`` packed into each tensor.
        grid_size: Spatial side of the teacher patch grid (``P == grid_size ** 2``).
        query_grid_size: ``(grid_h, grid_w)`` of the student canvas query grid,
            or a single int for a square grid.

    Returns:
        One tensor per layer, each ``(B, V * grid_h * grid_w, feature_dim)``.
        Layout is view-major, and within a view it is **row-major over the
        canvas grid**: slot ``k`` sits at canvas cell ``(k // grid_w, k % grid_w)``.
    """
    grid_h, grid_w = _normalize_grid(query_grid_size)
    if grid_size <= 0:
        raise ValueError(f"grid_size must be positive, got {grid_size}.")
    if grid_h > grid_size or grid_w > grid_size:
        raise ValueError(
            f"query grid ({grid_h}, {grid_w}) must not exceed grid_size ({grid_size}); "
            "adaptive_avg_pool2d cannot upsample the query grid."
        )

    pooled: list[Tensor] = []
    for layer_idx, feat in enumerate(features):
        if feat.dim() != 3:
            raise ValueError(f"teacher feature layer {layer_idx} must be 3D (B, V*P, D), got {tuple(feat.shape)}.")
        batch_size, total_tokens, feature_dim = feat.shape
        expected_tokens = num_views * grid_size * grid_size
        if total_tokens != expected_tokens:
            raise ValueError(
                f"teacher feature layer {layer_idx} has {total_tokens} tokens, expected {expected_tokens} "
                f"(num_views={num_views} * grid_size^2={grid_size * grid_size})."
            )
        # (B, V, P, D) -> (B*V, D, grid, grid) for adaptive pooling.
        # adaptive_avg_pool2d takes 3D/4D input, so the channel dim goes second.
        grid = feat.reshape(batch_size, num_views, grid_size * grid_size, feature_dim)
        grid = grid.reshape(batch_size * num_views, grid_size * grid_size, feature_dim)
        grid = grid.permute(0, 2, 1).reshape(batch_size * num_views, feature_dim, grid_size, grid_size)
        pooled_grid = F.adaptive_avg_pool2d(grid, (grid_h, grid_w))
        pooled_grid = pooled_grid.reshape(batch_size * num_views, feature_dim, -1)
        pooled_grid = pooled_grid.permute(0, 2, 1).contiguous()
        pooled.append(pooled_grid.reshape(batch_size, num_views * grid_h * grid_w, feature_dim))
    return pooled


class DA3BackboneTeacher(nn.Module):
    """Frozen DA3 backbone exposing per-layer patch tokens.

    Args:
        model_path_or_name: Local directory or HF repo id of the DA3 checkpoint.
        process_res: Square resolution the images are resized to before the backbone.
        dtype: Compute dtype for the frozen backbone.
        teacher_layers: Backbone layer indices to read out. ``None`` uses the
            checkpoint's own ``out_layers``.
        code_root: Optional standalone DA3 checkout root (or its ``src`` dir).

    Attributes:
        out_layers: Layer indices the backbone actually produces.
        feature_dim: Channel width of the patch tokens (2048 for DA3-LARGE).
        teacher_layers: Layer indices this teacher reads out.
    """

    def __init__(
        self,
        model_path_or_name: str,
        process_res: int = 504,
        dtype: torch.dtype = torch.bfloat16,
        teacher_layers: Optional[Iterable[int]] = None,
        code_root: Optional[str] = None,
    ) -> None:
        super().__init__()
        DepthAnything3 = resolve_da3_import(code_root)
        patch_da3_reference_view_logger_once()

        wrapper = DepthAnything3.from_pretrained(model_path_or_name)
        self.backbone = wrapper.model.backbone
        self.out_layers = tuple(int(layer_idx) for layer_idx in wrapper.config.net.out_layers)
        self.feature_dim = int(wrapper.config.head.dim_in)
        self.variant = infer_da3_backbone_profile(getattr(wrapper.config.net, "name", model_path_or_name))
        self.teacher_layers = (
            self.out_layers if teacher_layers is None else tuple(int(layer_idx) for layer_idx in teacher_layers)
        )
        missing_layers = [layer_idx for layer_idx in self.teacher_layers if layer_idx not in self.out_layers]
        if missing_layers:
            # The design rule is "take the last N layers the teacher actually
            # produces" — the requested indices were a guess at the teacher's
            # depth, and a checkpoint only exposes a strided subset of its
            # blocks (DA3-LARGE here: 4, 11, 17, 23). Fall back to the last N
            # *available* layers instead of dying, and say so loudly: silently
            # reading different layers than requested would poison the
            # distillation target.
            fallback = self.out_layers[-len(self.teacher_layers) :]
            if len(fallback) < len(self.teacher_layers):
                raise ValueError(
                    f"Requested DA3 layers {self.teacher_layers} are not available from teacher backbone "
                    f"layers {self.out_layers}, and only {len(fallback)} of them are."
                )
            logger.warning(
                "DA3 teacher: requested layers %s are not available (missing %s); "
                "falling back to the last %d available layers %s.",
                self.teacher_layers,
                missing_layers,
                len(fallback),
                fallback,
            )
            self.teacher_layers = fallback
        self.process_res = int(process_res)
        self._dtype = dtype
        self._logged_sdpa_backend = False

        self.backbone.to(dtype=dtype)
        self.backbone.eval()
        self.backbone.requires_grad_(False)
        del wrapper

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=dtype).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=dtype).view(1, 1, 3, 1, 1),
            persistent=False,
        )

    def _log_attention_backend_once(self, x: Tensor) -> None:
        """Log the SDPA backend once so slow-path fallbacks are visible in logs."""
        if self._logged_sdpa_backend:
            return

        attention_modules = [module for module in self.backbone.modules() if hasattr(module, "fused_attn")]
        fused_attn_count = sum(bool(getattr(module, "fused_attn", False)) for module in attention_modules)
        total_attn_count = len(attention_modules)

        flash_enabled = None
        mem_efficient_enabled = None
        math_enabled = None
        if x.device.type == "cuda" and hasattr(torch.backends, "cuda"):
            flash_enabled = getattr(torch.backends.cuda, "flash_sdp_enabled", lambda: None)()
            mem_efficient_enabled = getattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: None)()
            math_enabled = getattr(torch.backends.cuda, "math_sdp_enabled", lambda: None)()

        flash_eligible = (
            x.device.type == "cuda"
            and x.dtype in {torch.float16, torch.bfloat16}
            and total_attn_count > 0
            and fused_attn_count == total_attn_count
            and flash_enabled is True
        )

        logger.info(
            "DA3 teacher attention backend (best-effort): impl=sdpa, "
            f"device={x.device}, dtype={x.dtype}, "
            f"fused_attn_modules={fused_attn_count}/{total_attn_count}, "
            f"flash_enabled={flash_enabled}, "
            f"mem_efficient_enabled={mem_efficient_enabled}, "
            f"math_enabled={math_enabled}, "
            f"flash_eligible={flash_eligible}"
        )
        self._logged_sdpa_backend = True

    @torch.no_grad()
    def forward(self, images: Tensor) -> list[Tensor]:
        """Run the frozen backbone and return the requested layers' patch tokens.

        Args:
            images: ``(B, V, 3, H, W)`` RGB images (float 0-255 or 0-1). v1 feeds
                the single L-shaped composite canvas, so ``V == 1``.

        Returns:
            One tensor per teacher layer, each ``(B, V * P, feature_dim)`` where
            ``P`` is the number of patch tokens per view.
        """
        model_param = next(self.backbone.parameters())
        x = images.to(device=model_param.device, dtype=model_param.dtype)
        if x.max() > 1.0:
            x = x / 255.0
        x = (x - self.mean.to(device=x.device, dtype=x.dtype)) / self.std.to(device=x.device, dtype=x.dtype)

        bsize, num_views, channels, height, width = x.shape
        x = x.view(bsize * num_views, channels, height, width)
        x = F.interpolate(
            x,
            size=(self.process_res, self.process_res),
            mode="bilinear",
            align_corners=False,
        )
        x = x.view(bsize, num_views, channels, self.process_res, self.process_res)

        self._log_attention_backend_once(x)
        features_tuple, _ = self.backbone(x)
        layer_outputs = {
            layer_idx: layer_out for layer_idx, layer_out in zip(self.out_layers, features_tuple, strict=False)
        }
        teacher_features = []
        for layer_idx in self.teacher_layers:
            layer_out = layer_outputs[layer_idx]
            patch_tokens = layer_out[0]
            teacher_features.append(patch_tokens.reshape(bsize, -1, patch_tokens.shape[-1]))
        return teacher_features


class DA3TeacherPort(nn.Module):
    """Frozen DA3 teacher + canvas pooling, producing depth-group targets.

    Wraps :class:`DA3BackboneTeacher` so the architecture can call a single
    method that returns targets already aligned with the student's 3D query
    stream (``(B, num_views * grid_h * grid_w, feature_dim)`` per layer).
    """

    def __init__(
        self,
        model_path_or_name: str,
        *,
        process_res: int = 504,
        dtype: torch.dtype = torch.bfloat16,
        teacher_layers: Optional[Iterable[int]] = None,
        code_root: Optional[str] = None,
        num_views: int = 1,
        grid_size: int = DEFAULT_TEACHER_GRID_SIZE,
        query_grid_size: GridSize = DEFAULT_QUERY_GRID_HW,
        per_view_canvas: bool = False,
        active_views: Sequence[str] = ("head", "left", "right"),
    ) -> None:
        super().__init__()
        self.teacher = DA3BackboneTeacher(
            model_path_or_name,
            process_res=process_res,
            dtype=dtype,
            teacher_layers=teacher_layers,
            code_root=code_root,
        )
        self.grid_h, self.grid_w = _normalize_grid(query_grid_size)
        self.num_views = int(num_views)
        self.grid_size = int(grid_size)
        self.feature_dim = int(self.teacher.feature_dim)
        self.teacher_layers = tuple(self.teacher.teacher_layers)
        self.per_view_canvas = bool(per_view_canvas)
        self.active_views = tuple(str(v) for v in active_views)

    @property
    def query_grid_hw(self) -> Tuple[int, int]:
        """``(grid_h, grid_w)`` of the pooled canvas grid."""
        return (self.grid_h, self.grid_w)

    @property
    def query_num_tokens(self) -> int:
        """Number of pooled query tokens per sample (``V * grid_h * grid_w``)."""
        return self.num_views * self.grid_h * self.grid_w

    @torch.inference_mode()
    def forward(self, images: Tensor) -> list[Tensor]:
        """Compute pooled teacher targets for ``(B, V, 3, H, W)`` images.

        Returns:
            One tensor per teacher layer, each ``(B, V * grid_h * grid_w, D)``;
            slot ``k`` is canvas cell ``(k // grid_w, k % grid_w)``.
        """
        if images.dim() != 5:
            raise ValueError(f"teacher images must be 5D (B, V, 3, H, W), got {tuple(images.shape)}.")
        if images.shape[1] != self.num_views:
            raise ValueError(
                f"teacher images carry {images.shape[1]} views, but this teacher is configured for {self.num_views}."
            )
        if self.per_view_canvas and self.num_views == 1:
            from openwam.model.video_backbone.multiview_canvas import (
                LCanvasLayout,
                reassemble_lcanvas_tokens,
                split_lcanvas_pixels,
            )

            layout = LCanvasLayout(
                canvas_hw=(int(images.shape[-2]), int(images.shape[-1])),
                grid_hw=(self.grid_h, self.grid_w),
                active_views=self.active_views,
            )
            crops = split_lcanvas_pixels(images, layout)  # each (B, 1, 3, h_v, w_v)
            per_layer_views: list[dict[str, Tensor]] | None = None
            inactive_views: list[tuple[str, int]] = []
            for view_name, sl in layout.views.items():
                if view_name not in self.active_views:
                    inactive_views.append((view_name, sl.num_slots))
                    continue
                v_feats = self.teacher(crops[view_name])
                v_pooled = spatial_pool_to_queries(
                    v_feats,
                    num_views=1,
                    grid_size=self.grid_size,
                    query_grid_size=sl.grid_hw,
                )
                if per_layer_views is None:
                    per_layer_views = [{} for _ in v_pooled]
                for layer_idx, tensor in enumerate(v_pooled):
                    per_layer_views[layer_idx][view_name] = tensor
            assert per_layer_views is not None
            for layer_dict in per_layer_views:
                ref = next(iter(layer_dict.values()))
                for v_name, n_slots in inactive_views:
                    layer_dict[v_name] = torch.zeros(
                        (ref.shape[0], n_slots, ref.shape[2]), device=ref.device, dtype=ref.dtype
                    )
            return [reassemble_lcanvas_tokens(layer_dict, layout, slot_dim=1) for layer_dict in per_layer_views]

        features = self.teacher(images)
        return spatial_pool_to_queries(
            features,
            num_views=self.num_views,
            grid_size=self.grid_size,
            query_grid_size=(self.grid_h, self.grid_w),
        )


__all__ = [
    "DA3_BACKBONE_DEFAULTS",
    "DEFAULT_NUM_QUERY_TOKENS",
    "DEFAULT_QUERY_GRID_HW",
    "DEFAULT_TEACHER_GRID_SIZE",
    "DA3BackboneTeacher",
    "DA3TeacherPort",
    "adaptive_pool_windows",
    "infer_da3_backbone_profile",
    "patch_da3_reference_view_logger_once",
    "pooled_slot_windows",
    "resolve_da3_backbone_defaults",
    "resolve_da3_import",
    "spatial_pool_to_queries",
]
