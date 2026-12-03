"""Frozen DINOv3 teacher for the semantic-group arm.

The semantic arm distils *patch-level semantic features* of the window's last
frame into the same 480 query slots the depth and flow arms use. It is the
third plugin on the ``aux_stream`` skeleton, so it deliberately mirrors the
:class:`~openwam.model.architectures.dual_system.depth_group_loss.DepthGroupDistiller`
interface::

    teacher.query_num_tokens -> int                 # 480
    teacher.feature_dim      -> int                 # 768 for ViT-B/16
    teacher(pixels)          -> list[Tensor]        # one (B, 480, D) per tap

Why the window's *last* frame and not the first: the 480 query tokens are
injected at ``t=0``, so distilling ``t=0`` features would let the student copy
its input instead of predicting anything. The depth arm already reads the last
frame for the same reason ("unlike the flow teacher it only reads the last
frame"), so the two arms stay directly comparable.

Loading notes
-------------
* The official ``facebook/dinov3-*`` repositories are **gated**: an
  unauthenticated ``hf-mirror`` request returns 403, so
  ``transformers.AutoModel.from_pretrained`` cannot fetch them without a token.
* ``timm``'s re-published checkpoints (``timm/vit_base_patch16_dinov3.*``) are
  **not** gated and are therefore the default path. ``timm`` may be installed
  outside the active environment (the training env is shared), so an explicit
  ``timm_path`` is supported and prepended to ``sys.path`` on demand.
* DINOv3 uses ``patch_size=16``, so a 384x320 canvas yields exactly
  ``24x20 = 480`` patch tokens - the same grid the query slots live on, with
  no interpolation. That alignment is asserted rather than silently resampled.
"""

from __future__ import annotations

import sys
from typing import Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

#: Default checkpoint: ViT-B/16 (86M params, 768-d) distilled from the 7B teacher.
DEFAULT_DINOV3_MODEL = "vit_base_patch16_dinov3.lvd1689m"

#: Default layer taps. DINOv3 ViT-B has 12 blocks; early/mid/late keeps some
#: spatial fidelity while still reaching the semantic layers.
DEFAULT_DINOV3_TAPS: tuple[int, ...] = (4, 8, 12)

#: ImageNet statistics - the preprocessing DINOv3 was trained with.
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)

#: Kept identical to the flow arm's canvas so both arms see the same pixels.
DEFAULT_CANVAS_HW: tuple[int, int] = (384, 320)


def _ensure_timm(timm_path: Optional[str]):
    """Import ``timm``, optionally from an out-of-environment install path."""
    if timm_path:
        path = str(timm_path)
        if path not in sys.path:
            sys.path.insert(0, path)
    try:
        import timm  # noqa: PLC0415 - deferred on purpose (heavy import)
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise ImportError(
            "DINOv3 teacher needs `timm`. Install it (e.g. `pip install --no-deps "
            "--target /path/to/timm_pkg timm`) and pass `timm_path`, or add it to "
            "the active environment."
        ) from exc
    return timm


class Dinov3TeacherPort(nn.Module):
    """Frozen DINOv3 ViT that maps canvas pixels to 480-slot semantic targets.

    Args:
        model_name: ``timm`` model name, e.g. ``vit_base_patch16_dinov3.lvd1689m``.
        taps: Block indices (1-based, as ``timm`` reports them) to read out.
            Each becomes one target tensor, one per readout layer.
        grid_hw: Canvas grid the query slots live on, ``(24, 20)``.
        canvas_hw: Pixels the teacher receives, ``(384, 320)``. Must equal
            ``grid_hw * patch_size`` or the port raises instead of resampling.
        timm_path: Optional directory prepended to ``sys.path`` to find ``timm``.
        dtype: Teacher compute dtype (bf16 by default, matching training).
        pretrained: Load pretrained weights (tests pass ``False``).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_DINOV3_MODEL,
        *,
        taps: Iterable[int] = DEFAULT_DINOV3_TAPS,
        grid_hw: tuple[int, int] = (24, 20),
        canvas_hw: tuple[int, int] = DEFAULT_CANVAS_HW,
        timm_path: Optional[str] = None,
        dtype: torch.dtype = torch.bfloat16,
        pretrained: bool = True,
        normalize_targets: bool = False,
        per_view_canvas: bool = False,
        active_views: Sequence[str] = ("head", "left", "right"),
    ) -> None:
        super().__init__()
        timm = _ensure_timm(timm_path)

        self.model_name = str(model_name)
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
        self.canvas_hw = (int(canvas_hw[0]), int(canvas_hw[1]))
        self.dtype = dtype
        self.normalize_targets = bool(normalize_targets)
        self.per_view_canvas = bool(per_view_canvas)
        self.active_views = tuple(str(v) for v in active_views)

        model = timm.create_model(self.model_name, pretrained=bool(pretrained), num_classes=0)
        model.eval()
        # Cast the weights, not just the inputs: a fp32 conv bias with a bf16
        # activation raises "Input type and bias type should be the same".
        model = model.to(dtype=dtype)
        for param in model.parameters():
            param.requires_grad_(False)

        patch = int(model.patch_embed.patch_size[0])
        expected_hw = (self.grid_hw[0] * patch, self.grid_hw[1] * patch)
        if expected_hw != self.canvas_hw:
            raise ValueError(
                f"canvas_hw {self.canvas_hw} does not match grid_hw {self.grid_hw} x patch "
                f"size {patch} -> {expected_hw}. Pick one of the two instead of resampling: "
                "mismatched grids silently misalign every target slot."
            )

        self.patch_size = patch
        self.num_prefix_tokens = int(model.num_prefix_tokens)
        self.embed_dim = int(model.embed_dim)
        self.num_blocks = len(model.blocks)

        taps = tuple(int(t) for t in taps)
        if not taps:
            raise ValueError("DINOv3 teacher needs at least one tap layer.")
        if max(taps) > self.num_blocks:
            raise ValueError(f"taps {taps} exceed the model depth {self.num_blocks}.")
        self.taps = taps

        self.model = model
        self._register_mean_std()

    def _register_mean_std(self) -> None:
        mean = torch.tensor(_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(_STD).view(1, 3, 1, 1)
        self.register_buffer("_mean", mean, persistent=False)
        self.register_buffer("_std", std, persistent=False)

    @property
    def num_query_tokens(self) -> int:
        return self.grid_hw[0] * self.grid_hw[1]

    @property
    def feature_dim(self) -> int:
        """Width of one target tensor (one per tap)."""
        return self.embed_dim

    @property
    def num_taps(self) -> int:
        return len(self.taps)

    def _prepare(self, pixels: torch.Tensor) -> torch.Tensor:
        """``(B, 3, H, W)`` on 0-255 -> normalised tensor at the canvas size."""
        if pixels.dim() != 4 or pixels.shape[1] != 3:
            raise ValueError(f"DINOv3 teacher expects (B, 3, H, W), got {tuple(pixels.shape)}.")

        x = pixels
        if tuple(x.shape[-2:]) != self.canvas_hw:
            # Only reached when the caller hands a differently-sized canvas; the
            # grid is still decided by ``canvas_hw`` so targets stay aligned.
            x = F.interpolate(
                x, size=self.canvas_hw, mode="bilinear", align_corners=False
            )
        if x.dtype != self.dtype:
            x = x.to(self.dtype)
        # The dataloader hands 0-255 floats (same contract as the flow teacher).
        x = x / 255.0
        # Move the buffers with the input: the port is built outside the module
        # tree, so nothing migrates them for us and a CPU buffer against a CUDA
        # activation fails at the first step.
        mean = self._mean.to(device=x.device, dtype=x.dtype)
        std = self._std.to(device=x.device, dtype=x.dtype)
        return (x - mean) / std

    def _ensure_device(self, device: torch.device) -> None:
        """Follow the input's device.

        The teacher is stored outside the module tree (so it never lands in a
        checkpoint), which also means ``accelerate`` never moves it. Lazy
        migration here avoids depending on the caller to do it.
        """
        param = next(self.model.parameters(), None)
        if param is not None and param.device != device:
            self.model.to(device)

    def _forward_single_view(self, x: torch.Tensor, expected_tokens: int) -> list[torch.Tensor]:
        self._ensure_device(x.device)
        captured: dict[int, torch.Tensor] = {}

        def _make_hook(index: int):
            def _hook(_module, _inputs, output):
                tensor = output[0] if isinstance(output, (tuple, list)) else output
                captured[index] = tensor

            return _hook

        handles = [self.model.blocks[t - 1].register_forward_hook(_make_hook(t)) for t in self.taps]
        try:
            with torch.no_grad():
                self.model.forward_features(x)
        finally:
            for handle in handles:
                handle.remove()

        targets: list[torch.Tensor] = []
        for tap in self.taps:
            if tap not in captured:
                raise RuntimeError(f"DINOv3 tap layer {tap} captured nothing; check the model depth.")
            tokens = captured[tap]
            patch_tokens = tokens[:, self.num_prefix_tokens :, :]
            if patch_tokens.shape[1] != expected_tokens:
                raise RuntimeError(
                    f"DINOv3 produced {patch_tokens.shape[1]} patch tokens but the query grid "
                    f"expects {expected_tokens}. canvas_hw={self.canvas_hw}, "
                    f"patch={self.patch_size}. Note num_prefix_tokens={self.num_prefix_tokens} "
                    "(CLS + registers) must be stripped."
                )
            target_feat = patch_tokens.float()
            if self.normalize_targets:
                target_feat = F.layer_norm(target_feat, (self.embed_dim,))
            targets.append(target_feat)
        return targets

    def forward(self, pixels: torch.Tensor) -> list[torch.Tensor]:
        """Return one ``(B, 480, 768)`` target per tap layer."""
        x = self._prepare(pixels)
        if not self.per_view_canvas:
            return self._forward_single_view(x, self.num_query_tokens)

        from openwam.model.video_backbone.multiview_canvas import (
            LCanvasLayout,
            reassemble_lcanvas_tokens,
            split_lcanvas_pixels,
        )

        layout = LCanvasLayout(canvas_hw=self.canvas_hw, grid_hw=self.grid_hw, active_views=self.active_views)
        crops = split_lcanvas_pixels(x, layout)
        per_tap_views: list[dict[str, torch.Tensor]] = [{} for _ in self.taps]
        inactive_views: list[tuple[str, int]] = []
        for view_name, sl in layout.views.items():
            if view_name not in self.active_views:
                inactive_views.append((view_name, sl.num_slots))
                continue
            v_targets = self._forward_single_view(crops[view_name], sl.num_slots)
            for tap_idx, t_feat in enumerate(v_targets):
                per_tap_views[tap_idx][view_name] = t_feat
        if inactive_views:
            for layer_dict in per_tap_views:
                ref = next(iter(layer_dict.values()))
                for v_name, n_slots in inactive_views:
                    layer_dict[v_name] = torch.zeros(
                        (ref.shape[0], n_slots, ref.shape[2]), device=ref.device, dtype=ref.dtype
                    )
        return [reassemble_lcanvas_tokens(d, layout, slot_dim=1) for d in per_tap_views]


def canvas_for_grid(grid_hw: Sequence[int], patch_size: int = 16) -> tuple[int, int]:
    """``(24, 20)`` + patch 16 -> ``(384, 320)``; handy for config validation."""
    return int(grid_hw[0]) * int(patch_size), int(grid_hw[1]) * int(patch_size)


__all__ = [
    "DEFAULT_CANVAS_HW",
    "DEFAULT_DINOV3_MODEL",
    "DEFAULT_DINOV3_TAPS",
    "Dinov3TeacherPort",
    "canvas_for_grid",
]
