#!/usr/bin/env python3
"""WU-7 Controlled PyTorch & Statistical Experiments (EXP-015 & EXP-016).

- **EXP-015a (Production `JointInferenceEngine` Batched Best-of-4 Speedup & Exactness)**:
  Benchmarks `JointInferenceEngine` with `best_of_k=4, aux_kv_prefill=True` vs
  `best_of_k=4, aux_kv_prefill=False` on 10-step denoising.
- **EXP-015b (200-Trial Multi-Modal Hallucination Outlier-Rejection Benchmark)**:
  Tests `score_action_medoid_consistency_pure` on 200 synthetic 32x20 action-chunk
  batches (`K=4`: 3 valid samples around ground-truth mode + 1 injected outlier at
  shift `r in {1.0, 2.0, 4.0}`), measuring exact outlier-rejection accuracy (%) and
  action L2 error reduction vs random 1-sample baseline.
- **EXP-016 (Async Denoising Schedules `sync` / `async-video` / `async-action` under P07 KV-Prefill)**:
  Verifies exact numerical equivalence (`max_abs_diff`) and wall-clock speedup of
  P07 KV-Prefill across all 3 Latent-Forcing / OpenWAM denoising trajectories.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, Sequence


def _build_arch(num_layers: int = 6):
    import torch

    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from tests.test_depth_group_first_frame import _RecordingBackbone
    from tests.test_depth_group_runtime import _StubDit

    class _DetBackbone(_RecordingBackbone):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._fixed_dit = _StubDit(self.dim)

        def prepare(self, **inputs):
            rng_state = torch.random.get_rng_state()
            torch.manual_seed(777)
            state = super().prepare(**inputs)
            torch.random.set_rng_state(rng_state)
            state.extras = {"dit": self._fixed_dit}
            return state

        def preprocess_input_for_inference(self, **kwargs):
            rng_state = torch.random.get_rng_state()
            torch.manual_seed(888)
            lat = torch.randn(1, 16, 3, 8, 8)
            ff = torch.randn(1, 16, 1, 8, 8)
            ctx = torch.randn(1, 4, self.dim)
            torch.random.set_rng_state(rng_state)
            return {
                "latents": lat,
                "input_latents": lat.clone(),
                "first_frame_latents": ff,
                "context": ctx,
                "height": 64,
                "width": 64,
            }

    class _MiniArch(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _DetBackbone(dim=64, num_layers=num_layers, num_heads=4)

    torch.manual_seed(0)
    cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": 7,
        "bridge_interval": 1,
        "dim": 64,
        "ffn_dim": 256,
        "num_heads": 4,
        "text_dim": 64,
        "gemo_group": {
            "enable": True,
            "grid_hw": [12, 10],
            "dim": 64,
            "teacher_dim": 16,
            "readout_layers": [1, 3, num_layers - 1],
            "timestep_mode": "inherit",
            "inference_noise_mode": "fixed",
            "fast_inference_first_frame_only": True,
            "aux_sees_action": False,
        },
    }
    arch = _MiniArch(cfg=cfg)
    arch.set_dtype_device(torch.float32, torch.device("cpu"))
    arch.init_training_schedulers(1000)
    arch.eval()
    return arch


def run_exp015a_deploy_batched_bestof4() -> dict[str, Any]:
    import numpy as np
    from omegaconf import OmegaConf

    from openwam.deploy.engine import JointInferenceEngine

    arch = _build_arch(num_layers=6)
    inf = {"denoise_steps": 10, "denoise_mode": "sync", "num_frames": 6, "video_num_frames": 3, "height": 64, "width": 64}
    eng_ser = JointInferenceEngine(
        cfg=OmegaConf.create({"inference": inf, "optimization": {"decode_video": False, "aux_kv_prefill": False, "best_of_k": 4, "dit_cache": {"enabled": False}}}),
        architecture=arch,
    )
    eng_bat = JointInferenceEngine(
        cfg=OmegaConf.create({"inference": inf, "optimization": {"decode_video": False, "aux_kv_prefill": True, "best_of_k": 4, "dit_cache": {"enabled": False}}}),
        architecture=arch,
    )
    eng_ser.generate({"prompt": "stack", "seed": 42})
    eng_bat.generate({"prompt": "stack", "seed": 42})

    t0 = time.perf_counter()
    r_ser = eng_ser.generate({"prompt": "stack", "seed": 42})
    ms_ser = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    r_bat = eng_bat.generate({"prompt": "stack", "seed": 42})
    ms_bat = (time.perf_counter() - t1) * 1000.0

    max_diff = float(np.max(np.abs(r_ser["actions"] - r_bat["actions"])))
    return {
        "serial_bestof4_ms": round(ms_ser, 2),
        "batched_kv_bestof4_ms": round(ms_bat, 2),
        "measured_speedup": round(ms_ser / max(ms_bat, 1e-6), 2),
        "best_idx_match": r_ser["best_of_k"]["best_idx"] == r_bat["best_of_k"]["best_idx"],
        "selected_action_max_abs_diff": round(max_diff, 8),
    }


def run_exp015b_outlier_rejection_stress_test() -> dict[str, Any]:
    from openwam.model.architectures.dual_system.aux_verifier import score_action_medoid_consistency_pure

    rng = random.Random(2026)
    dim = 64  # flattened action chunk proxy
    trials = 200
    summary: dict[str, Any] = {}
    for shift_r in (1.0, 2.0, 4.0):
        rejected = 0
        rand_errs: list[float] = []
        medoid_errs: list[float] = []
        for _ in range(trials):
            # 3 inlier candidates around 0 (sigma=0.15) + 1 injected hallucination at random index
            outlier_idx = rng.randrange(4)
            cands = []
            for k in range(4):
                if k == outlier_idx:
                    direction = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                    norm = math.sqrt(sum(v * v for v in direction)) + 1e-9
                    cands.append([v * shift_r / norm + rng.gauss(0.0, 0.15) for v in direction])
                else:
                    cands.append([rng.gauss(0.0, 0.15) for _ in range(dim)])
            scores = score_action_medoid_consistency_pure(cands)
            pick = max(range(4), key=lambda idx: scores[idx])
            if pick != outlier_idx:
                rejected += 1
            rand_pick = rng.randrange(4)
            rand_errs.append(math.sqrt(sum(v * v for v in cands[rand_pick])))
            medoid_errs.append(math.sqrt(sum(v * v for v in cands[pick])))
        summary[f"outlier_shift_{shift_r}"] = {
            "trials": trials,
            "random_baseline_non_outlier_pct": 75.0,
            "medoid_non_outlier_pct": round(100.0 * rejected / trials, 2),
            "random_mean_l2_err": round(statistics.fmean(rand_errs), 4),
            "medoid_mean_l2_err": round(statistics.fmean(medoid_errs), 4),
            "l2_err_reduction_pct": round(100.0 * (1.0 - statistics.fmean(medoid_errs) / statistics.fmean(rand_errs)), 2),
        }
    return summary


def run_exp016_async_schedules_kv_prefill() -> dict[str, Any]:
    import numpy as np
    from omegaconf import OmegaConf

    from openwam.deploy.engine import JointInferenceEngine

    arch = _build_arch(num_layers=6)
    regimes = [
        ("sync", {"denoise_steps": 10, "denoise_mode": "sync", "num_frames": 6, "video_num_frames": 3, "height": 64, "width": 64}),
        ("async_video_lead_a2_off02", {"denoise_steps": 10, "denoise_mode": "async", "lead_modality": "video", "variance_shift_alpha": 2.0, "linear_offset": 0.2, "num_frames": 6, "video_num_frames": 3, "height": 64, "width": 64}),
        ("async_action_lead_a2_off02", {"denoise_steps": 10, "denoise_mode": "async", "lead_modality": "action", "variance_shift_alpha": 2.0, "linear_offset": 0.2, "num_frames": 6, "video_num_frames": 3, "height": 64, "width": 64}),
    ]
    out: dict[str, Any] = {}
    for name, inf in regimes:
        e_full = JointInferenceEngine(
            cfg=OmegaConf.create({"inference": inf, "optimization": {"decode_video": False, "aux_kv_prefill": False, "dit_cache": {"enabled": False}}}),
            architecture=arch,
        )
        e_kv = JointInferenceEngine(
            cfg=OmegaConf.create({"inference": inf, "optimization": {"decode_video": False, "aux_kv_prefill": True, "dit_cache": {"enabled": False}}}),
            architecture=arch,
        )
        e_full.generate({"prompt": "stack", "seed": 42})
        e_kv.generate({"prompt": "stack", "seed": 42})

        t0 = time.perf_counter()
        rf = e_full.generate({"prompt": "stack", "seed": 42})
        ms_f = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        rk = e_kv.generate({"prompt": "stack", "seed": 42})
        ms_k = (time.perf_counter() - t1) * 1000.0
        out[name] = {
            "full_ms": round(ms_f, 2),
            "kv_prefill_ms": round(ms_k, 2),
            "measured_speedup": round(ms_f / max(ms_k, 1e-6), 2),
            "max_abs_diff": round(float(np.max(np.abs(rf["actions"] - rk["actions"]))), 8),
        }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run WU-7 experiments.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    report = {
        "EXP_015a_deploy_batched_bestof4": run_exp015a_deploy_batched_bestof4(),
        "EXP_015b_outlier_rejection_200trials": run_exp015b_outlier_rejection_stress_test(),
        "EXP_016_async_schedules_kv_prefill": run_exp016_async_schedules_kv_prefill(),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
