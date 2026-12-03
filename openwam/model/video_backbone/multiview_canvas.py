"""View-decoupled 3-camera L-canvas splitting & row-major 480-slot reassembly (Proposal P02).

Problem solved
--------------
RoboTwin 2.0 packs three physically distinct cameras into a single ``384x320``
L-shaped composite canvas (``configs/dataloader/robotwin.yaml``):

- ``head``  : top ``256x320``     -> grid ``(16, 20)`` = 320 slots (static 3rd-person)
- ``left``  : bottom-left ``128x160``  -> grid ``(8, 10)`` =  80 slots (moving wrist)
- ``right`` : bottom-right ``128x160`` -> grid ``(8, 10)`` =  80 slots (moving wrist)

Feeding the stitched image as a single view into single-camera foundation
teachers (DA3, DINOv3, CoTracker3) introduces three failure modes:
1. Cross-seam global self-attention mixes incompatible camera coordinate frames.
2. Spatial pooling across ``row=16`` and ``col=10`` blurs distinct camera views.
3. In CoTracker3, wrist-camera ego-motion inflates global ``mean_mag``, starving
   head-camera object motion of ``motion_w`` loss weight.

This module splits the composite canvas into authentic single-camera crops,
tracks exact pixel/grid offsets, reassembles per-view predictions back into
exact row-major ``(B, 480, ...)`` slot order (100% compatible with existing
student query slots), and provides per-view flow motion-weight normalization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class ViewSlice:
    name: str
    py0: int
    py1: int
    px0: int
    px1: int
    gy0: int
    gy1: int
    gx0: int
    gx1: int

    @property
    def pixel_hw(self) -> tuple[int, int]:
        return (self.py1 - self.py0, self.px1 - self.px0)

    @property
    def grid_hw(self) -> tuple[int, int]:
        return (self.gy1 - self.gy0, self.gx1 - self.gx0)

    @property
    def num_slots(self) -> int:
        gh, gw = self.grid_hw
        return gh * gw


@dataclass(frozen=True)
class LCanvasLayout:
    """Exact pixel & query-grid partition of a 3-camera L-shaped composite canvas."""

    canvas_hw: tuple[int, int] = (384, 320)
    grid_hw: tuple[int, int] = (24, 20)
    head_height_frac: float = 2.0 / 3.0
    #: Active camera views on the L-canvas. RoboTwin 2.0 uses all 3
    #: ``("head", "left", "right")``; single-arm LIBERO-Plus sets
    #: ``right_wrist_camera_key: null`` (black tile), so ``("head", "left")``
    #: cleanly masks out the empty 80 bottom-right slots!
    active_views: tuple[str, ...] = ("head", "left", "right")

    def __post_init__(self) -> None:
        ch, cw = int(self.canvas_hw[0]), int(self.canvas_hw[1])
        gh, gw = int(self.grid_hw[0]), int(self.grid_hw[1])
        if ch <= 0 or cw <= 0 or gh <= 0 or gw <= 0:
            raise ValueError(f"canvas_hw {self.canvas_hw} and grid_hw {self.grid_hw} must be positive.")
        if cw % 2 != 0 or gw % 2 != 0:
            raise ValueError(
                f"Bottom-left / bottom-right split requires even widths; got canvas_w={cw}, grid_w={gw}."
            )
        py_split = round(ch * float(self.head_height_frac))
        gy_split = round(gh * float(self.head_height_frac))
        if not (0 < py_split < ch) or not (0 < gy_split < gh):
            raise ValueError(f"Invalid head_height_frac={self.head_height_frac!r} for canvas={self.canvas_hw}.")
        valid_names = {"head", "left", "right"}
        if not self.active_views or any(v not in valid_names for v in self.active_views):
            raise ValueError(f"active_views must be a non-empty subset of {sorted(valid_names)}, got {self.active_views!r}.")

    @property
    def total_slots(self) -> int:
        return int(self.grid_hw[0]) * int(self.grid_hw[1])

    @property
    def views(self) -> dict[str, ViewSlice]:
        ch, cw = int(self.canvas_hw[0]), int(self.canvas_hw[1])
        gh, gw = int(self.grid_hw[0]), int(self.grid_hw[1])
        py_split = round(ch * float(self.head_height_frac))
        gy_split = round(gh * float(self.head_height_frac))
        px_mid = cw // 2
        gx_mid = gw // 2
        return {
            "head": ViewSlice("head", 0, py_split, 0, cw, 0, gy_split, 0, gw),
            "left": ViewSlice("left", py_split, ch, 0, px_mid, gy_split, gh, 0, gx_mid),
            "right": ViewSlice("right", py_split, ch, px_mid, cw, gy_split, gh, gx_mid, gw),
        }


DEFAULT_LCANVAS_LAYOUT = LCanvasLayout()


def slot_index_map(layout: LCanvasLayout = DEFAULT_LCANVAS_LAYOUT) -> dict[str, list[int]]:
    """Map each view's local row-major slot indices -> global row-major canvas slot indices.

    Pure Python (no torch dependency), used both as the single source of truth
    for reassembly and for exact bijectivity / zero-leakage unit tests.
    """
    gw = int(layout.grid_hw[1])
    mapping: dict[str, list[int]] = {}
    for name, sl in layout.views.items():
        indices: list[int] = []
        for r in range(sl.gy0, sl.gy1):
            for c in range(sl.gx0, sl.gx1):
                indices.append(r * gw + c)
        mapping[name] = indices
    return mapping


def split_lcanvas_pixels(pixels, layout: LCanvasLayout = DEFAULT_LCANVAS_LAYOUT) -> dict[str, object]:
    """Slice ``(..., 3, H, W)`` Torch tensor into ``{"head", "left", "right"}`` contiguous crops."""
    if pixels.ndim < 4 or pixels.shape[-3] != 3:
        raise ValueError(f"Expected (..., 3, H, W) tensor, got shape {tuple(pixels.shape)}.")
    h, w = int(pixels.shape[-2]), int(pixels.shape[-1])
    if (h, w) != layout.canvas_hw:
        layout = LCanvasLayout(canvas_hw=(h, w), grid_hw=layout.grid_hw, head_height_frac=layout.head_height_frac)
    out = {}
    for name, sl in layout.views.items():
        out[name] = pixels[..., :, sl.py0 : sl.py1, sl.px0 : sl.px1].contiguous()
    return out


def reassemble_lcanvas_tokens(
    view_tokens: Mapping[str, object],
    layout: LCanvasLayout = DEFAULT_LCANVAS_LAYOUT,
    *,
    slot_dim: int = 1,
):
    """Reassemble per-view row-major token tensors back into exact global row-major ``(B, 480, ...)``.

    Supports arbitrary leading/trailing dimensions as long as ``slot_dim`` holds
    each view's local flattened slot axis (e.g. ``(B, N_v, D)`` with ``slot_dim=1``,
    or CoTracker ``(B, T, N_v, 2)`` / ``(B, T, N_v)`` with ``slot_dim=2``).
    """
    import torch

    views = layout.views
    missing = [k for k in ("head", "left", "right") if k not in view_tokens]
    if missing:
        raise KeyError(f"reassemble_lcanvas_tokens missing views: {missing}.")

    ref = view_tokens["head"]
    ndim = ref.ndim
    sdim = slot_dim if slot_dim >= 0 else ndim + slot_dim
    if not (0 <= sdim < ndim):
        raise ValueError(f"slot_dim={slot_dim} out of range for {ndim}D tensor.")

    out_shape = list(ref.shape)
    out_shape[sdim] = layout.total_slots
    assembled = torch.empty(out_shape, device=ref.device, dtype=ref.dtype)

    idx_map = slot_index_map(layout)
    for name, sl in views.items():
        tok = view_tokens[name]
        if tok.shape[sdim] != sl.num_slots:
            raise ValueError(
                f"View {name!r} has {tok.shape[sdim]} slots along dim {sdim}, expected {sl.num_slots} "
                f"(grid {sl.grid_hw})."
            )
        idx = torch.tensor(idx_map[name], device=ref.device, dtype=torch.long)
        assembled.index_copy_(sdim, idx, tok.to(device=ref.device, dtype=ref.dtype))

    return assembled.contiguous()


def compute_per_view_motion_weights(
    mag,
    *,
    layout: LCanvasLayout = DEFAULT_LCANVAS_LAYOUT,
    static_threshold_px: float = 0.5,
    pixel_stride: float = 16.0,
    max_weight: float = 5.0,
):
    """Compute motion weights ``(B, N, K)`` normalized independently per camera view.

    Prevents moving wrist cameras (``left`` / ``right``, whose ego-motion causes
    large displacement across all 160 wrist slots) from inflating ``mean_mag``
    and suppressing ``head``-camera object motion weights.
    """
    import torch

    if mag.ndim != 3:
        raise ValueError(f"Expected mag of shape (B, N, K), got {tuple(mag.shape)}.")
    if mag.shape[1] != layout.total_slots:
        raise ValueError(f"mag has {mag.shape[1]} slots, expected {layout.total_slots}.")

    mag_d = mag.detach()
    weights = torch.ones_like(mag_d)
    idx_map = slot_index_map(layout)
    for name in ("head", "left", "right"):
        idx = torch.tensor(idx_map[name], device=mag.device, dtype=torch.long)
        v_mag = mag_d.index_select(1, idx)
        v_mean = v_mag.mean().clamp(min=1e-6)
        v_w = (v_mag / v_mean).clamp(max=float(max_weight))
        v_static = (v_mag * float(pixel_stride)) < float(static_threshold_px)
        v_w = torch.where(v_static, torch.ones_like(v_w), v_w)
        weights.index_copy_(1, idx, v_w)
    return weights


def compute_per_view_motion_weights_pure(
    mag_per_slot: list[float],
    *,
    layout: LCanvasLayout = DEFAULT_LCANVAS_LAYOUT,
    static_threshold_px: float = 0.5,
    pixel_stride: float = 16.0,
    max_weight: float = 5.0,
) -> list[float]:
    """Pure-Python scalar-per-slot twin of :func:`compute_per_view_motion_weights` for stdlib tests."""
    if len(mag_per_slot) != layout.total_slots:
        raise ValueError(f"Expected {layout.total_slots} slots, got {len(mag_per_slot)}.")
    out = [1.0] * layout.total_slots
    idx_map = slot_index_map(layout)
    for name in ("head", "left", "right"):
        idxs = idx_map[name]
        v_mags = [mag_per_slot[i] for i in idxs]
        v_mean = max(sum(v_mags) / len(v_mags), 1e-6)
        for i, m in zip(idxs, v_mags):
            if m * pixel_stride < static_threshold_px:
                out[i] = 1.0
            else:
                out[i] = min(m / v_mean, max_weight)
    return out


def active_slot_mask_pure(layout: LCanvasLayout = DEFAULT_LCANVAS_LAYOUT) -> list[bool]:
    """Return a length-480 boolean mask marking slots belonging to ``layout.active_views``.

    For RoboTwin 2.0 (3 cameras), all 480 entries are True.
    For LIBERO-Plus (``head`` + ``left`` only, right tile black), 400 are True and
    the 80 bottom-right slots are False.
    """
    mask = [False] * layout.total_slots
    idx_map = slot_index_map(layout)
    for name in layout.active_views:
        for slot in idx_map[name]:
            mask[slot] = True
    return mask


__all__ = [
    "DEFAULT_LCANVAS_LAYOUT",
    "LCanvasLayout",
    "ViewSlice",
    "active_slot_mask_pure",
    "compute_per_view_motion_weights",
    "compute_per_view_motion_weights_pure",
    "reassemble_lcanvas_tokens",
    "slot_index_map",
    "split_lcanvas_pixels",
]
