#!/usr/bin/env python3
"""Zero-GPU CPU inspector for GeMo-WAM safetensors checkpoints (Flamingo gates + NaN audit)."""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def main() -> int:
    pattern = sys.argv[1] if len(sys.argv) > 1 else "/data/liujiarui/myge_wam/outputs/train/gemo_from_b0_4gpu_main/*/checkpoint_step_*.safetensors"
    paths = sorted(glob.glob(pattern))
    if not paths:
        print(f"No checkpoints matched: {pattern}", file=sys.stderr)
        return 1
    for p in paths:
        print(f"=== {Path(p).name} ({Path(p).stat().st_size / 1e9:.2f} GB) ===")
        with safe_open(p, framework="pt", device="cpu") as f:
            all_keys = list(f.keys())
            gemo_keys = [k for k in all_keys if "gemo" in k]
            non_finite = 0
            for k in gemo_keys:
                t = f.get_tensor(k)
                if not torch.isfinite(t).all():
                    non_finite += 1
            print(f"  total_keys={len(all_keys)} gemo_keys={len(gemo_keys)} gemo_non_finite={non_finite}")
            gate_keys = [k for k in gemo_keys if "action_aux_gate_alpha" in k]
            for gk in gate_keys:
                g = f.get_tensor(gk).float()
                tg = torch.tanh(g)
                print(
                    f"  {gk}: shape={tuple(g.shape)} min={g.min().item():.5f} max={g.max().item():.5f} "
                    f"|alpha|_mean={g.abs().mean().item():.5f} |tanh|_mean={tg.abs().mean().item():.5f}"
                )
                print(f"    layers 00-09: {[round(x, 4) for x in g[:10].tolist()]}")
                print(f"    layers 10-19: {[round(x, 4) for x in g[10:20].tolist()]}")
                print(f"    layers 20-29: {[round(x, 4) for x in g[20:30].tolist()]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
