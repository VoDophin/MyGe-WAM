#!/usr/bin/env python3
"""Flow-group smoke gate (design F1 / F2).

Stages
------
``api``       Print the installed CoTracker signatures. Run this first after a
              new checkout or a version bump; the port tries several call
              shapes and this tells you which one the host actually accepts.
``synthetic`` F2: translate a textured image by a known amount per frame and
              check the tracker recovers it. This validates the port, the grid
              queries and the pixel->grid-unit conversion *without* touching
              a checkpoint's accuracy on real data.
``real``      F1: decode one RoboTwin episode, take the 9 frames the dataloader
              would sample (``num_frames=33``, ``video_stride=4``), run the
              tracker and report ``visible_ratio`` plus the largest tracked
              displacements. This is the domain-shift check: CoTracker3 was
              trained on Kubric rigid bodies + pseudo-labelled real video, not
              on an articulated SAPIEN robot arm.

Usage (on the training node)::

    PYTHONNOUSERSITE=1 PYTHONPATH=$REPO:$COTRACKER_CODE_ROOT \\
        python scripts/flow_smoke_gate.py --stage real --device cuda:0
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys

import numpy as np
import torch

# ``python scripts/flow_smoke_gate.py`` puts ``scripts/`` on sys.path, not the
# repo root, so ``import openwam`` would fail without this.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_CODE_ROOT = os.environ.get("COTRACKER_CODE_ROOT", "/data/ganzhiwen/deps/cotracker3")
DEFAULT_CKPT = os.environ.get("FLOW_GROUP_TEACHER_CKPT", "/data/ganzhiwen/weights/cotracker3/scaled_offline.pth")
DEFAULT_EPISODE = (
    "/data/ganzhiwen/data/robotwin2.0/dataset/adjust_bottle/aloha-agilex_clean_50/data/episode0.hdf5"
)


def stage_api() -> None:
    from cotracker.predictor import CoTrackerPredictor

    print("CoTrackerPredictor.__init__:", inspect.signature(CoTrackerPredictor.__init__))
    print("CoTrackerPredictor.forward:", inspect.signature(CoTrackerPredictor.forward))
    print("torch:", torch.__version__)
    print("cotracker:", os.path.dirname(inspect.getfile(CoTrackerPredictor)))


def _textured(height: int, width: int, seed: int = 0) -> torch.Tensor:
    """Smooth random RGB texture in 0-255; smooth enough to be trackable."""
    gen = torch.Generator().manual_seed(seed)
    coarse = torch.rand(1, 3, 24, 20, generator=gen)
    tex = torch.nn.functional.interpolate(coarse, size=(height, width), mode="bicubic", align_corners=False)
    tex = (tex - tex.mean()) / tex.std().clamp(min=1e-6) * 0.25 + 0.5
    return (tex.clamp(0, 1) * 255.0).squeeze(0).unsqueeze(0)  # (1, 3, H, W)


def stage_synthetic(args) -> int:
    sys.path.insert(0, args.code_root)
    from openwam.model.architectures.dual_system.flow_group import build_flow_targets
    from openwam.model.video_backbone.flow_teacher_port import FlowTeacherPort

    frames, step = args.frames, args.step
    height, width = args.height, args.width
    base = _textured(height, width)  # (1, 3, H, W)

    video = []
    for k in range(frames):
        shifted = torch.roll(base, shifts=(int(step[1] * k), int(step[0] * k)), dims=(2, 3))
        video.append(shifted)
    video = torch.stack(video, dim=1).to(args.device)  # (1, T, 3, H, W)
    if args.batch > 1:
        video = video.repeat(args.batch, 1, 1, 1, 1).contiguous()

    port = FlowTeacherPort(
        args.ckpt, code_root=args.code_root, grid_hw=(args.grid_h, args.grid_w), offline=True, device=torch.device(args.device)
    )
    tracks, vis = port(video)
    print(f"[synthetic] tracks={tuple(tracks.shape)} vis={tuple(vis.shape)} "
          f"visible_ratio={vis.float().mean().item():.3f}")

    targets = build_flow_targets(
        tracks,
        vis,
        horizons=tuple(args.horizons),
        grid_hw=(args.grid_h, args.grid_w),
        canvas_hw=(height, width),
        max_disp_frac=10.0,  # the whole point is a *large* known shift
    )
    inner = torch.zeros(args.frames - 1)
    for index, k in enumerate(args.horizons):
        expect = torch.tensor(
            [step[0] * k / 16.0, step[1] * k / 16.0], device=targets.flow.device
        )
        got = targets.flow[0][:, index, :].median(dim=0).values
        err = (got - expect).abs().max().item()
        inner[index] = err
        print(f"  horizon {k:>2}: expect=({expect[0]:+.2f}, {expect[1]:+.2f}) grid-units  "
              f"got=({got[0]:+.2f}, {got[1]:+.2f})  max|err|={err:.3f}")

    worst = inner.max().item()
    ok = worst <= args.tol
    print(f"[synthetic] worst |error| = {worst:.3f} grid-units (tolerance {args.tol}) -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _decode(jpeg_bytes: bytes) -> np.ndarray:
    import io

    from PIL import Image

    return np.array(Image.open(io.BytesIO(jpeg_bytes)).convert("RGB"))


def stage_real(args) -> int:
    import h5py

    sys.path.insert(0, args.code_root)
    from openwam.model.video_backbone.flow_teacher_port import FlowTeacherPort

    with h5py.File(args.episode, "r") as handle:
        raw = handle[f"observation/{args.camera}/rgb"]
        total = raw.shape[0]
        start = max(0, int(args.start))
        indices = [start + i * 4 for i in range(args.frames)]
        indices = [i for i in indices if i < total][: args.frames]
        frames = [_decode(raw[i]) for i in indices]
    print(f"[real] {args.episode}")
    print(f"[real] {total} frames total, using indices {indices} from {args.camera}")

    from PIL import Image

    if args.resize == "canvas":
        resized = [
            np.array(Image.fromarray(f).resize((args.width, args.height), Image.BILINEAR)) for f in frames
        ]
    else:
        resized = frames
    video = torch.stack(
        [torch.from_numpy(f).permute(2, 0, 1).float() for f in resized], dim=0
    ).unsqueeze(0).to(args.device)

    port = FlowTeacherPort(
        args.ckpt, code_root=args.code_root, grid_hw=(args.grid_h, args.grid_w), offline=True, device=torch.device(args.device)
    )
    tracks, vis = port(video)
    vis_f = vis[0].float()
    print(f"[real] tracks={tuple(tracks.shape)} visible_ratio_all={vis_f.mean().item():.3f}")
    for t in range(vis.shape[1]):
        print(f"  frame {t}: visible={vis_f[t].mean().item():.3f}")

    disp = (tracks[0, -1] - tracks[0, 0])  # (N, 2) px over the whole window
    mag = disp.norm(dim=-1)
    visible_last = vis[0, -1]
    if visible_last.any():
        mag_vis = mag[visible_last]
        print(
            f"[real] end-to-end |disp| px: median={mag_vis.median().item():.1f} "
            f"p90={mag_vis.quantile(0.9).item():.1f} max={mag_vis.max().item():.1f}"
        )
        moving = (mag_vis > 0.5).float().mean().item()
        print(f"[real] fraction of visible points that moved > 0.5 px: {moving:.3f}")
    else:
        print("[real] WARNING: nothing is visible at the last frame")

    ratio = vis_f.mean().item()
    ok = ratio >= args.min_visible
    print(f"[real] visible_ratio {ratio:.3f} vs floor {args.min_visible} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("api", "synthetic", "real"), default="api")
    parser.add_argument("--code-root", default=DEFAULT_CODE_ROOT)
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--grid-h", type=int, default=24)
    parser.add_argument("--grid-w", type=int, default=20)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--horizons", type=int, nargs="+", default=[2, 4, 6, 8])
    parser.add_argument("--step", type=float, nargs=2, default=(6.0, -4.0), help="px per frame (dx dy)")
    parser.add_argument("--tol", type=float, default=0.35, help="grid units")
    parser.add_argument("--episode", default=DEFAULT_EPISODE)
    parser.add_argument("--camera", default="head_camera")
    parser.add_argument("--start", type=int, default=0, help="first raw frame index of the window")
    parser.add_argument("--resize", choices=("canvas", "native"), default="canvas")
    parser.add_argument("--min-visible", type=float, default=0.6)
    args = parser.parse_args()

    stage_sys_path(args.code_root)
    if args.stage == "api":
        stage_api()
        return 0
    if args.stage == "synthetic":
        return stage_synthetic(args)
    return stage_real(args)


def stage_sys_path(code_root: str) -> None:
    if code_root and code_root not in sys.path:
        sys.path.insert(0, code_root)


if __name__ == "__main__":
    raise SystemExit(main())
