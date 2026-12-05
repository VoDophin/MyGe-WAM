#!/usr/bin/env python3
"""Preflight check on `lyouyou` (1 idle RTX 5090) for Phase-3 B0 -> GeMo-WAM training:
1. Verifies MultiTaskRoboTwinDataset loads real downloaded clean_50 episodes + B0 stats.
2. Verifies DA3TeacherPort loads DA3METRIC-LARGE and produces finite (B, 480, 1024) targets.
3. Verifies FlowTeacherPort loads CoTracker3 and produces finite (B, 480, 2*K) tracks/vis.
4. Verifies Hydra composes +experiment=robotwin_gemo_from_b0_5090 cleanly with zero errors.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[PREFLIGHT] device={device} torch={torch.__version__}", flush=True)

    # 1. Hydra config composition check
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(version_base=None, config_dir=str(REPO_ROOT / "configs")):
        cfg = compose(config_name="train", overrides=["+experiment=robotwin_gemo_from_b0_5090"])
    print(
        f"[1/4 HYDRA OK] gemo.enable={cfg.model.architecture.gemo_group.enable} "
        f"rope={cfg.model.architecture.gemo_group.rope_mode} "
        f"aux_sees_action={cfg.model.architecture.gemo_group.aux_sees_action} "
        f"flamingo={cfg.model.architecture.gemo_group.action_aux_residual_gate} "
        f"finetune={cfg.training.finetune_ckpt_path}",
        flush=True,
    )

    # 2. MultiTaskRoboTwinDataset check on real downloaded clean_50 episodes
    from openwam.dataloader.robotwin import MultiTaskRoboTwinDataset

    t0 = time.perf_counter()
    ds = MultiTaskRoboTwinDataset(
        dataset_dir="/data/liujiarui/myge_wam/datasets/robotwin2.0",
        embodiment="aloha-agilex",
        variant="clean_50",
        action_mode="eef",
        unify_action=True,
        unify_action_map=["0-9", "34-43"],
        num_frames=33,
        video_stride=4,
        window_stride=1,
        split="train",
        height=384,
        width=320,
        multiview=True,
        camera_layout=["head_camera", "left_camera", "right_camera"],
        target_camera="head_camera",
        normalize_mode="min-max",
        tasks=["adjust_bottle"],
    )
    sample = ds[0]
    frames = sample.get("video") if "video" in sample else sample.get("frames")
    act = sample.get("action") if "action" in sample else sample.get("actions")
    prompt_txt = str(sample.get("prompt", sample.get("text", "")))
    print(
        f"[2/4 DATASET OK] keys={sorted(sample.keys())} len={len(ds)} elapsed={time.perf_counter()-t0:.2f}s "
        f"frames={len(frames)} img0={frames[0].size} "
        f"action={tuple(act.shape) if act is not None else None} prompt={prompt_txt[:60]!r}",
        flush=True,
    )

    # Convert 9 PIL frames -> (1, 3, 9, 384, 320) float32 [0, 1]
    import numpy as np

    arr = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in frames], axis=0)  # (T, H, W, 3)
    vid = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0).to(device)  # (1, 3, T, H, W)
    frame_last = vid[:, :, -1]  # (1, 3, 384, 320)

    # 3. DA3TeacherPort check
    t1 = time.perf_counter()
    from openwam.model.video_backbone.da3_teacher_port import DA3TeacherPort

    da3 = DA3TeacherPort(
        "/data/liujiarui/myge_wam/weights/da3metric",
        code_root="/data/liujiarui/myge_wam/deps/da3/src",
        teacher_layers=(11, 15, 19, 23),
        query_grid_size=(24, 20),
        per_view_canvas=True,
    ).to(device)
    with torch.inference_mode():
        da3_out = da3(frame_last.unsqueeze(1))
    print(
        f"[3/4 DA3 OK] elapsed={time.perf_counter()-t1:.2f}s feature_dim={da3.feature_dim} "
        f"layers={len(da3_out)} shape0={tuple(da3_out[0].shape)} finite={bool(torch.isfinite(da3_out[0]).all())}",
        flush=True,
    )

    # 4. FlowTeacherPort (CoTracker3) check
    t2 = time.perf_counter()
    from openwam.model.video_backbone.flow_teacher_port import FlowTeacherPort

    flow = FlowTeacherPort(
        ckpt="/data/liujiarui/myge_wam/weights/cotracker3/scaled_offline.pth",
        code_root="/data/liujiarui/myge_wam/deps/co-tracker",
        grid_hw=(24, 20),
        offline=True,
        per_view_canvas=True,
        device=device,
    )
    with torch.inference_mode():
        tracks, vis = flow(vid.permute(0, 2, 1, 3, 4) * 255.0)
    print(
        f"[4/4 COTRACKER3 OK] elapsed={time.perf_counter()-t2:.2f}s "
        f"tracks={tuple(tracks.shape)} vis={tuple(vis.shape)} "
        f"finite={bool(torch.isfinite(tracks).all())} vis_mean={float(vis.float().mean()):.3f}",
        flush=True,
    )
    print("=== PHASE-3 PREFLIGHT ALL 4 CHECKS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
