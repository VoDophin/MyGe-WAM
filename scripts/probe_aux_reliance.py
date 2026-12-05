#!/usr/bin/env python3
"""CLI runner for Proposal P01 causal representation probing on a saved checkpoint.

Loads an OpenWAM checkpoint directory (with an active depth / flow / dino / gemo
aux stream), runs deterministic action generation under ``none`` plus requested
test-time causal interventions (``zero``, ``shuffle``, ``view_zero:head``,
``view_zero:left``, ``view_zero:right``), records per-layer ActionDiT → AuxToken
attention masses, and writes JSON + Markdown diagnostic reports.

Usage (on a GPU node with a checkpoint directory)::

    python scripts/probe_aux_reliance.py \
        --ckpt-dir /data/ganzhiwen/openwam_eval/ckpt_lv0_orig \
        --image path/to/first_frame_canvas.png \
        --prompt "stack the blocks" \
        --modes zero shuffle view_zero:head view_zero:left view_zero:right \
        --output-md research/reports/probe_lv0.md \
        --output-json research/reports/probe_lv0.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openwam.model.architectures.dual_system.aux_probe import (
    AuxAttentionRecorder,
    AuxInterventionContext,
    AuxInterventionSpec,
    compute_action_divergence,
    summarize_probe_report,
)


def parse_mode_spec(raw: str, *, seed: int = 0) -> AuxInterventionSpec:
    text = raw.strip()
    if text.startswith("view_zero:"):
        _, view = text.split(":", 1)
        return AuxInterventionSpec(mode="view_zero", target_view=view.strip(), seed=seed)
    return AuxInterventionSpec(mode=text, seed=seed)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="Self-contained OpenWAM checkpoint dir.")
    parser.add_argument("--ckpt-name", type=str, default=None, help="Optional specific checkpoint filename.")
    parser.add_argument("--image", type=Path, required=True, help="Path to first-frame 384x320 RGB canvas image.")
    parser.add_argument("--prompt", type=str, required=True, help="Task language instruction.")
    parser.add_argument("--arm-name", type=str, default=None, help="Label for report header (defaults to ckpt dir name).")
    parser.add_argument("--device", type=str, default="cuda", help="Inference device.")
    parser.add_argument("--seed", type=int, default=42, help="Shared denoising RNG seed across interventions.")
    parser.add_argument("--num-inference-steps", type=int, default=20, help="Denoising steps for probing.")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["zero", "shuffle", "view_zero:head", "view_zero:left", "view_zero:right"],
        help="Causal interventions to evaluate against 'none'.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args(argv)

    from PIL import Image
    from openwam.deploy.denoise_schedule import make_schedule
    from openwam.deploy.model_loader import load_from_checkpoint_dir

    cfg, arch = load_from_checkpoint_dir(str(args.ckpt_dir), device=args.device, ckpt_name=args.ckpt_name)
    arch.eval()

    img = Image.open(args.image).convert("RGB")
    schedule = make_schedule(
        "sync",
        video_scheduler=arch.video_scheduler,
        action_scheduler=arch.action_scheduler,
        num_steps=args.num_inference_steps,
    )

    aux_spec = (
        getattr(arch, "depth_group_spec", None)
        or getattr(arch, "flow_group_spec", None)
        or getattr(arch, "dino_group_spec", None)
        or getattr(arch, "gemo_group_spec", None)
        or getattr(arch, "vjepa_group_spec", None)
    )
    if aux_spec is None:
        raise RuntimeError("Loaded checkpoint has no active auxiliary stream (depth/flow/dino/gemo).")

    # Infer token counts for attention recorder (12x10=120 first-frame video tokens on 384x320 Wan2.2)
    s_aux = int(aux_spec.num_query_tokens)
    s_video_first = 120
    s_video_future = (
        0
        if (
            getattr(aux_spec, "timestep_mode", "zero") == "zero"
            or bool(getattr(aux_spec, "fast_inference_first_frame_only", False))
        )
        else 960
    )
    s_action = 32

    # 1. Clean baseline run + attention mass recording
    recorder = AuxAttentionRecorder(
        arch.mot_driver,
        s_video_first=s_video_first,
        s_video_future=s_video_future,
        s_aux=s_aux,
        s_action=s_action,
    )
    with recorder:
        clean_out = arch.generate(
            schedule,
            args.prompt,
            first_frame_image=img,
            num_frames=9,
            action_num_frames=33,
            seed=args.seed,
            num_inference_steps=args.num_inference_steps,
            decode_video=False,
        )
    clean_actions = clean_out["actions"]

    # Average attention records across denoising steps per layer index
    num_layers = int(arch.mot_driver.num_layers)
    grouped: dict[int, list] = {i: [] for i in range(num_layers)}
    for rec in recorder.records:
        grouped[rec.layer_index % num_layers].append(rec)
    avg_records = []
    for lid in range(num_layers):
        bucket = grouped[lid]
        if not bucket:
            continue
        n_b = len(bucket)
        n_h = len(bucket[0].per_head_action_to_aux)
        avg_heads = [sum(r.per_head_action_to_aux[h] for r in bucket) / n_b for h in range(n_h)]
        avg_records.append(
            dataclasses.replace(
                bucket[0],
                layer_index=lid,
                action_to_video_first=sum(r.action_to_video_first for r in bucket) / n_b,
                action_to_video_future=sum(r.action_to_video_future for r in bucket) / n_b,
                action_to_aux=sum(r.action_to_aux for r in bucket) / n_b,
                action_to_action=sum(r.action_to_action for r in bucket) / n_b,
                per_head_action_to_aux=avg_heads,
                head_specialization_entropy=sum(r.head_specialization_entropy for r in bucket) / n_b,
            )
        )

    # 2. Causal interventions
    divergence_by_mode: dict[str, dict] = {}
    for raw_mode in args.modes:
        spec = parse_mode_spec(raw_mode, seed=args.seed)
        with AuxInterventionContext(arch, spec):
            int_out = arch.generate(
                schedule,
                args.prompt,
                first_frame_image=img,
                num_frames=9,
                action_num_frames=33,
                seed=args.seed,
                num_inference_steps=args.num_inference_steps,
                decode_video=False,
            )
        divergence_by_mode[spec.label] = compute_action_divergence(clean_actions, int_out["actions"])

    arm_label = args.arm_name or args.ckpt_dir.name
    md = summarize_probe_report(avg_records, divergence_by_mode, arm_name=arm_label)

    payload = {
        "arm": arm_label,
        "ckpt_dir": str(args.ckpt_dir),
        "prompt": args.prompt,
        "seed": args.seed,
        "attention_by_layer": [dataclasses.asdict(r) for r in avg_records],
        "divergence_by_mode": divergence_by_mode,
    }
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
