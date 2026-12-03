"""Frozen CoTracker3 teacher for the flow auxiliary stream.

Mirrors :mod:`~openwam.model.video_backbone.da3_teacher_port`: lazily loaded,
frozen, ``no_grad``, never stored on the ``nn.Module`` tree so it cannot land in
a training checkpoint.

Why CoTracker3 instead of a dense-flow network (RAFT family):

* **One forward for the whole window.** A dense two-frame estimator needs either
  a long baseline (blows up past ~25 px displacement on 384x320) or a chain of
  7-8 pair inferences plus flow composition.
* **Point queries map 1:1 onto the 480 query tokens** — the tracker is asked
  about exactly the grid centres, so no pooling step exists to get wrong.
* **``visibility`` is the occlusion mask**, instead of a forward-backward
  consistency check that needs a second network pass.
* **Points live inside one camera view.** On the L/T stitched canvas a *dense*
  flow field computes garbage displacement across the seam, where the two
  pixels belong to different cameras; a tracked point simply leaves the view.

Licence caveat: CoTracker3 code and weights are **CC-BY-NC** (non-commercial).
Swap ``flow_group.teacher`` back to a BSD-licensed flow estimator if that matters.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

logger = logging.getLogger(__name__)

_HUB_REPO = "facebookresearch/co-tracker"


def _load_cotracker(*, code_root: Optional[str], ckpt: Optional[str], offline: bool):
    """Instantiate CoTracker, preferring a local checkout over ``torch.hub``.

    A local checkout is tried first because training nodes are often offline and
    ``torch.hub`` would otherwise block on a git clone.
    """
    if code_root:
        code_root = os.path.expanduser(str(code_root))
        if not os.path.isdir(code_root):
            raise FileNotFoundError(f"flow_group.teacher_code_root does not exist: {code_root}")
        if code_root not in sys.path:
            sys.path.insert(0, code_root)

    try:
        from cotracker.predictor import CoTrackerPredictor  # type: ignore
    except Exception:  # pragma: no cover - depends on the host's install
        CoTrackerPredictor = None  # type: ignore

    if CoTrackerPredictor is not None:
        # v3 ships offline/online through the same predictor class; older
        # revisions only accept ``checkpoint``. Try the richer signature first.
        for kwargs in (
            {"checkpoint": ckpt, "offline": offline},
            {"checkpoint": ckpt},
        ):
            try:
                return CoTrackerPredictor(**kwargs)
            except TypeError:
                continue
            except Exception as exc:  # pragma: no cover - surface real load errors
                logger.warning("CoTrackerPredictor(**%s) failed: %s", kwargs, exc)

    entry = "cotracker3_offline" if offline else "cotracker3_online"
    hub_kwargs = {"trust_repo": True}
    if ckpt:
        hub_kwargs["checkpoint"] = ckpt
    logger.info("Loading CoTracker via torch.hub (%s); a local checkout avoids the git clone.", entry)
    return torch.hub.load(_HUB_REPO, entry, **hub_kwargs)


def build_grid_queries(
    grid_hw: Tuple[int, int],
    canvas_hw: Tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """``(1, N, 3)`` = ``[t=0, x, y]`` at every canvas grid centre.

    Keeping this free-standing makes it testable without instantiating
    CoTracker (which would pull in the checkpoint).
    """
    grid_h, grid_w = int(grid_hw[0]), int(grid_hw[1])
    height, width = int(canvas_hw[0]), int(canvas_hw[1])
    step_x = width / float(grid_w)
    step_y = height / float(grid_h)
    xs = (torch.arange(grid_w, device=device, dtype=dtype) + 0.5) * step_x
    ys = (torch.arange(grid_h, device=device, dtype=dtype) + 0.5) * step_y
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    flat_x = grid_x.reshape(-1)
    flat_y = grid_y.reshape(-1)
    zeros = torch.zeros_like(flat_x)
    return torch.stack([zeros, flat_x, flat_y], dim=-1).unsqueeze(0)


class FlowTeacherPort(nn.Module):
    """Frozen CoTracker3 wrapper producing ``(tracks, visibility)``.

    Args:
        ckpt: path to ``scaled_offline.pth`` (or ``None`` to let the hub pick).
        code_root: optional local co-tracker checkout.
        grid_hw: ``(H_grid, W_grid)`` of the query grid; must equal the student's.
        offline: use the single-window (more accurate) model.
        device: where the tracker lives.
    """

    def __init__(
        self,
        ckpt: Optional[str] = None,
        *,
        code_root: Optional[str] = None,
        grid_hw: Tuple[int, int] = (24, 20),
        offline: bool = True,
        device: Optional[torch.device] = None,
        per_view_canvas: bool = False,
        active_views: Sequence[str] = ("head", "left", "right"),
    ) -> None:
        super().__init__()
        self.grid_h = int(grid_hw[0])
        self.grid_w = int(grid_hw[1])
        self.num_query_tokens = self.grid_h * self.grid_w
        self.offline = bool(offline)
        self.ckpt = ckpt
        self.per_view_canvas = bool(per_view_canvas)
        self.active_views = tuple(str(v) for v in active_views)

        model = _load_cotracker(code_root=code_root, ckpt=ckpt, offline=self.offline)
        model.eval()
        model.requires_grad_(False)
        if device is not None:
            model.to(device)
        self.model = model

    def _grid_queries(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """``(1, N, 3)`` = ``[t=0, x, y]`` at every canvas grid centre."""
        return build_grid_queries((self.grid_h, self.grid_w), (height, width), device, dtype)

    @torch.no_grad()
    def forward(self, video: Tensor) -> Tuple[Tensor, Tensor]:
        """Track the query grid through one window.

        Args:
            video: ``(B, T, 3, H, W)`` float RGB on the **0-255** scale, i.e. the
                same canvas the dataloader hands the student.

        Returns:
            ``tracks`` ``(B, T, N, 2)`` in pixel coordinates and
            ``visibility`` ``(B, T, N)``.
        """
        if video.dim() != 5 or video.shape[2] != 3:
            raise ValueError(f"flow_group teacher expects (B, T, 3, H, W), got {tuple(video.shape)}.")
        if video.shape[1] < 2:
            raise ValueError("flow_group teacher needs at least two frames to produce a displacement.")

        height, width = int(video.shape[-2]), int(video.shape[-1])
        if self.per_view_canvas:
            from openwam.model.video_backbone.multiview_canvas import (
                LCanvasLayout,
                reassemble_lcanvas_tokens,
                split_lcanvas_pixels,
            )

            layout = LCanvasLayout(
                canvas_hw=(height, width), grid_hw=(self.grid_h, self.grid_w), active_views=self.active_views
            )
            crops = split_lcanvas_pixels(video, layout)  # each (B, T, 3, h_v, w_v)
            tracks_by_view: dict[str, Tensor] = {}
            vis_by_view: dict[str, Tensor] = {}
            inactive_views: list[tuple[str, object]] = []
            for view_name, sl in layout.views.items():
                if view_name not in self.active_views:
                    inactive_views.append((view_name, sl))
                    continue
                v_vid = crops[view_name]
                vh, vw = sl.pixel_hw
                v_queries = build_grid_queries(sl.grid_hw, (vh, vw), video.device, video.dtype)
                v_queries = v_queries.repeat(video.shape[0], 1, 1)
                preds = self.model(v_vid, queries=v_queries)
                if not isinstance(preds, (tuple, list)) or len(preds) != 2:
                    raise RuntimeError("CoTracker returned unexpected structure in per_view_canvas mode.")
                v_tracks, v_vis = preds
                if v_vis.dim() == 4 and v_vis.shape[-1] == 1:
                    v_vis = v_vis[..., 0]
                # Shift local crop pixel coords back into global canvas coordinates
                offset = torch.tensor([float(sl.px0), float(sl.py0)], device=v_tracks.device, dtype=v_tracks.dtype)
                tracks_by_view[view_name] = v_tracks + offset.view(1, 1, 1, 2)
                vis_by_view[view_name] = v_vis
            if inactive_views:
                ref_t = next(iter(tracks_by_view.values()))
                ref_v = next(iter(vis_by_view.values()))
                for v_name, sl in inactive_views:
                    tracks_by_view[v_name] = torch.zeros(
                        (ref_t.shape[0], ref_t.shape[1], sl.num_slots, 2), device=ref_t.device, dtype=ref_t.dtype
                    )
                    vis_by_view[v_name] = torch.zeros(
                        (ref_v.shape[0], ref_v.shape[1], sl.num_slots), device=ref_v.device, dtype=ref_v.dtype
                    )
            tracks = reassemble_lcanvas_tokens(tracks_by_view, layout, slot_dim=2)
            visibility = reassemble_lcanvas_tokens(vis_by_view, layout, slot_dim=2)
            return tracks, visibility

        queries = self._grid_queries(height, width, video.device, video.dtype)
        # ``repeat`` (not ``expand``): expand leaves a zero stride on the batch
        # axis, which CoTracker's correlation/view code is not written for.
        queries = queries.repeat(video.shape[0], 1, 1)

        preds = self.model(video, queries=queries)
        if not isinstance(preds, (tuple, list)) or len(preds) != 2:
            raise RuntimeError(
                "CoTracker returned an unexpected structure; expected (tracks, visibility). "
                "Check the installed co-tracker revision."
            )
        tracks, visibility = preds
        if visibility.dim() == 4 and visibility.shape[-1] == 1:
            visibility = visibility[..., 0]
        if tracks.shape[1] != video.shape[1]:
            raise RuntimeError(
                f"CoTracker returned {tracks.shape[1]} frames for a {video.shape[1]}-frame window; "
                "horizons index pixel frames, so they must line up."
            )
        if tracks.shape[2] != self.num_query_tokens:
            raise RuntimeError(
                f"CoTracker returned {tracks.shape[2]} tracks but the grid asks for "
                f"{self.num_query_tokens}; the canvas grid and the student disagree."
            )
        return tracks, visibility


__all__ = ["FlowTeacherPort", "build_grid_queries"]
