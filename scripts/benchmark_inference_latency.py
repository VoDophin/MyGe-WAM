#!/usr/bin/env python3
"""Closed-Loop Inference Latency, Peak VRAM & MoT Token-Budget Benchmarker (W11-1).

Directly produces the ``latency_ms`` column of Paper Table 1 & Table 2, comparing:
- ``B0`` (9-frame video generation: ``1080 + T_a = 1112`` tokens)
- ``LV1-Full`` (9-frame video + 480 aux: ``1592`` tokens)
- ``LV0 / Flow0 / DINO0 / GeMo-FastInfer`` (1-frame + 480 aux: ``632`` tokens -> **3.10x** lower MoT attention!)

Two modes:
1. ``--theoretical-only`` (zero GPU/torch required): prints exact MoT token counts,
   quadratic attention FLOPs ratio, and linear FFN/QKV ratio across all regimes.
2. Live checkpoint benchmark (``--ckpt-dir``): loads a saved checkpoint via
   ``openwam.deploy.model_loader.load_from_checkpoint_dir``, runs ``--warmup``
   plus ``--iters`` timed ``generate()`` calls with CUDA synchronization, and
   reports ``mean_ms``, ``p50_ms``, ``p90_ms``, ``hz``, and ``peak_vram_mb``.

Usage::

    python scripts/benchmark_inference_latency.py --theoretical-only
    python scripts/benchmark_inference_latency.py \
        --ckpt-dir /path/to/ckpt --image canvas.png --prompt "stack blocks" \
        --warmup 3 --iters 10 --output-json research/reports/latency_gemo.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class MoTTokenBudget:
    mode: str
    video_tokens: int
    aux_tokens: int
    action_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.video_tokens + self.aux_tokens + self.action_tokens

    @property
    def attn_pairs_per_layer(self) -> int:
        return self.total_tokens * self.total_tokens


def compute_mot_token_budgets(
    *,
    tokens_per_frame: int = 120,
    num_video_frames: int = 9,
    aux_tokens: int = 480,
    action_tokens: int = 32,
) -> dict[str, dict]:
    """Compute exact MoT sequence length & attention/FFN cost ratios vs B0 (pure Python)."""
    budgets = [
        MoTTokenBudget("B0_9frame", tokens_per_frame * num_video_frames, 0, action_tokens),
        MoTTokenBudget("LV1_9frame_plus_aux", tokens_per_frame * num_video_frames, aux_tokens, action_tokens),
        MoTTokenBudget("GeMo_FastInfer_1frame", tokens_per_frame, aux_tokens, action_tokens),
        MoTTokenBudget("A0_1frame_no_aux", tokens_per_frame, 0, action_tokens),
    ]
    b0 = budgets[0]
    report: dict[str, dict] = {}
    for b in budgets:
        report[b.mode] = {
            "video_tokens": b.video_tokens,
            "aux_tokens": b.aux_tokens,
            "action_tokens": b.action_tokens,
            "total_tokens": b.total_tokens,
            "attn_pairs_per_layer": b.attn_pairs_per_layer,
            "linear_flops_vs_b0": round(b.total_tokens / b0.total_tokens, 4),
            "attn_flops_vs_b0": round(b.attn_pairs_per_layer / b0.attn_pairs_per_layer, 4),
            "theoretical_attn_speedup_vs_b0": round(b0.attn_pairs_per_layer / b.attn_pairs_per_layer, 3),
        }
    return report


def compute_chunk_kv_prefill_budgets(
    *,
    tokens_per_frame: int = 120,
    num_video_frames: int = 9,
    aux_tokens: int = 480,
    action_tokens: int = 32,
    denoise_steps: int = 10,
) -> dict[str, dict]:
    """Compare full-chunk (10-step) 5B trunk token-forwards & attention pairs including P07 Aux-KV Prefill."""
    s_b0_trunk = tokens_per_frame * num_video_frames
    s_b0_total = s_b0_trunk + action_tokens
    b0_trunk_total = denoise_steps * s_b0_trunk
    b0_attn_total = denoise_steps * (s_b0_total * s_b0_total)

    s_gemo_trunk = tokens_per_frame + aux_tokens
    s_gemo_total = s_gemo_trunk + action_tokens
    gemo_trunk_total = denoise_steps * s_gemo_trunk
    gemo_attn_total = denoise_steps * (s_gemo_total * s_gemo_total)

    # P07: 1 trunk prefill pass over [V_0 | Aux] + K cached action steps (Q_a x [K_v, K_aux, K_a])
    kv_trunk_total = s_gemo_trunk
    kv_attn_total = (s_gemo_trunk * s_gemo_trunk) + denoise_steps * (action_tokens * s_gemo_total)

    entries = [
        ("B0_9frame_10step", b0_trunk_total, b0_attn_total),
        ("GeMo_FastInfer_10step", gemo_trunk_total, gemo_attn_total),
        ("GeMo_FastInfer_KVPrefill_10step", kv_trunk_total, kv_attn_total),
    ]
    out: dict[str, dict] = {}
    for name, trunk_toks, attn_pairs in entries:
        out[name] = {
            "denoise_steps": denoise_steps,
            "trunk_tokens_total": trunk_toks,
            "attn_pairs_per_layer_per_chunk": attn_pairs,
            "trunk_token_reduction_vs_b0": round(b0_trunk_total / trunk_toks, 2),
            "attn_speedup_vs_b0": round(b0_attn_total / attn_pairs, 2),
        }
    return out


def summarize_latencies_ms(samples_ms: Sequence[float]) -> dict[str, float]:
    """Compute mean / p50 / p90 / min / max / Hz summary from millisecond samples."""
    if not samples_ms:
        raise ValueError("samples_ms must be non-empty.")
    ordered = sorted(float(x) for x in samples_ms)
    n = len(ordered)
    mean_v = statistics.fmean(ordered)
    p50_v = statistics.median(ordered)
    p90_idx = min(n - 1, max(0, int(round(0.9 * (n - 1)))))
    p90_v = ordered[p90_idx]
    return {
        "iters": n,
        "mean_ms": mean_v,
        "p50_ms": p50_v,
        "p90_ms": p90_v,
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "chunk_hz": 1000.0 / max(mean_v, 1e-6),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theoretical-only", action="store_true", help="Print MoT token & FLOP budget ratios only.")
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--ckpt-name", type=str, default=None)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--prompt", type=str, default="stack the blocks")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-inference-steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--decode-video", action="store_true", help="Include VAE video decoding in latency.")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    budgets = compute_mot_token_budgets()
    if args.theoretical_only or args.ckpt_dir is None:
        payload = {"theoretical_mot_budgets": budgets}
        text = json.dumps(payload, indent=2)
        print(text)
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(text + "\n", encoding="utf-8")
        return 0

    if args.image is None:
        raise ValueError("--image is required for live checkpoint benchmarking.")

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

    is_cuda = torch.cuda.is_available() and str(args.device).startswith("cuda")
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()

    for _ in range(args.warmup):
        arch.generate(
            schedule,
            args.prompt,
            first_frame_image=img,
            num_frames=9,
            action_num_frames=33,
            seed=42,
            num_inference_steps=args.num_inference_steps,
            decode_video=bool(args.decode_video),
        )
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    samples_ms: list[float] = []
    for i in range(args.iters):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        arch.generate(
            schedule,
            args.prompt,
            first_frame_image=img,
            num_frames=9,
            action_num_frames=33,
            seed=42 + i,
            num_inference_steps=args.num_inference_steps,
            decode_video=bool(args.decode_video),
        )
        if is_cuda:
            torch.cuda.synchronize()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if is_cuda else 0.0
    payload = {
        "ckpt_dir": str(args.ckpt_dir),
        "num_inference_steps": args.num_inference_steps,
        "decode_video": bool(args.decode_video),
        "latency": summarize_latencies_ms(samples_ms),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "theoretical_mot_budgets": budgets,
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
