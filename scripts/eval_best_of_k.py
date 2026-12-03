#!/usr/bin/env python3
"""Standalone Best-of-K Test-Time Representation Verifier CLI (Proposal P04 / W5-1).

Draws ``K`` candidate action chunks under distinct seeds from a trained OpenWAM
checkpoint with an active aux stream (``LV0`` / ``Flow0`` / ``LV1`` / ``GeMo-WAM``),
scores each candidate using cross-layer readout self-consistency (+ kinematic
action-flow coherence when a flow readout is present), and outputs the selected
best candidate action chunk plus a JSON diagnostic summary.

Usage (on a GPU/eval node)::

    python scripts/eval_best_of_k.py \
        --ckpt-dir /path/to/ckpt \
        --image first_frame_canvas.png \
        --prompt "stack the blocks" \
        --num-candidates 4 \
        --output-json research/reports/best_of_k_demo.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openwam.model.architectures.dual_system.aux_verifier import (
    score_cross_layer_consistency_torch,
    score_kinematic_coherence_pure,
    select_best_of_k,
)


def _action_chunk_displacement(actions_np) -> float:
    """Net L2 step-to-step displacement magnitude of a ``(T, D)`` action chunk."""
    import numpy as np

    arr = np.asarray(actions_np, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    diffs = arr[1:] - arr[:-1]
    return float(np.linalg.norm(diffs, axis=-1).mean())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--ckpt-name", type=str, default=None)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--num-inference-steps", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    import torch
    from PIL import Image
    from openwam.deploy.denoise_schedule import make_schedule
    from openwam.deploy.model_loader import load_from_checkpoint_dir

    _, arch = load_from_checkpoint_dir(str(args.ckpt_dir), device=args.device, ckpt_name=args.ckpt_name)
    arch.eval()
    img = Image.open(args.image).convert("RGB")
    schedule = make_schedule(
        "sync",
        video_scheduler=arch.video_scheduler,
        action_scheduler=arch.action_scheduler,
        num_steps=args.num_inference_steps,
    )

    layer_preds_collected: list[list] = []
    flow_mags: list[float] = []
    action_disps: list[float] = []

    for k in range(args.num_candidates):
        out = arch.generate(
            schedule,
            args.prompt,
            first_frame_image=img,
            num_frames=9,
            action_num_frames=33,
            seed=args.base_seed + k,
            num_inference_steps=args.num_inference_steps,
            decode_video=False,
        )
        action_disps.append(_action_chunk_displacement(out["actions"]))

        # Read the last forward's aux readout predictions (already computed during final denoising step!)
        gemo_preds = getattr(arch, "gemo_group_predictions", None)
        if gemo_preds is not None:
            preds = gemo_preds["depth"]
            f_last = gemo_preds["flow"][-1].detach().float()
            flow_mags.append(float(f_last.norm(dim=-1).mean().item()))
        else:
            preds = (
                getattr(arch, "depth_group_predictions", None)
                or getattr(arch, "flow_group_predictions", None)
                or getattr(arch, "dino_group_predictions", None)
                or getattr(arch, "vjepa_group_predictions", None)
            )
            if preds is None:
                raise RuntimeError("No active auxiliary predictions found for Best-of-K verification.")
            if getattr(arch, "flow_group_predictions", None) is not None:
                flow_mags.append(float(preds[-1].detach().float().norm(dim=-1).mean().item()))

        if not layer_preds_collected:
            layer_preds_collected = [[] for _ in preds]
        for l_idx, tensor in enumerate(preds):
            layer_preds_collected[l_idx].append(tensor.detach().cpu())

    stacked_layers = [torch.cat(layer_list, dim=0) for layer_list in layer_preds_collected]
    consistency = score_cross_layer_consistency_torch(stacked_layers).tolist()
    kinematic = (
        score_kinematic_coherence_pure(action_disps, flow_mags)
        if len(flow_mags) == args.num_candidates
        else None
    )
    best_idx, all_scores = select_best_of_k(consistency, kinematic)

    report = {
        "ckpt_dir": str(args.ckpt_dir),
        "prompt": args.prompt,
        "num_candidates": args.num_candidates,
        "best_candidate_index": best_idx,
        "best_seed": args.base_seed + best_idx,
        "scores": [dataclasses.asdict(s) for s in all_scores],
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
