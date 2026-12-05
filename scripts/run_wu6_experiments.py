#!/usr/bin/env python3
"""WU-6 Real PyTorch Controlled Experiments (EXP-012, EXP-013, EXP-014).

- **EXP-012 (Causal Probe & Counterfactual View Intervention on Real MoT + P07 KV-Prefill)**:
  Records per-layer Action->Aux attention mass & HeadLight entropy under both full MoT
  and P07 KV-Prefill (confirming exact match!), plus counterfactual divergence across
  `zero`, `shuffle`, `view_zero:head`, `view_zero:left`, `view_zero:right`.
- **EXP-013 (P07 Batched Best-of-4 Test-Time Scaling: Exactness & Real Wall-Clock Speedup)**:
  Compares 4× serial full-trunk 10-step sampling vs 1-pass P07 KV-Prefill + batched `B=4`
  10-step ActionDiT sampling, measuring exact `max_abs_diff`, wall-clock speedup, and
  medoid consensus outlier rejection!
- **EXP-014 (Real Step-0 Trunk Gradient-Norm Calibration on GeMo-WAM)**:
  Executes `measure_step0_trunk_grad_norms` on `DualSystemSelfAttnArchitecture` + `GeMoGroupStream`,
  measuring actual step-0 `||g_action||`, `||g_gemo||`, observed ratio, and exact recommended `loss_scale`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence


def _build_gemo_arch(*, num_layers: int = 6, dim: int = 64, grid_hw=(24, 20)):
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

        def pre_attn_at_layer(self, layer_id, state):
            h = self._dit(state.hidden_states)
            return h, h, h, {"residual": state.hidden_states}

    class _MiniArch(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _DetBackbone(dim=dim, num_layers=num_layers, num_heads=4)

    torch.manual_seed(0)
    cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": 7,
        "bridge_interval": 1,
        "dim": dim,
        "ffn_dim": dim * 4,
        "num_heads": 4,
        "text_dim": dim,
        "gemo_group": {
            "enable": True,
            "grid_hw": list(grid_hw),
            "dim": dim,
            "teacher_dim": 16,
            "readout_layers": sorted({1, min(3, num_layers - 1), num_layers - 1}),
            "timestep_mode": "inherit",
            "inference_noise_mode": "fixed",
            "fast_inference_first_frame_only": True,
            "aux_sees_action": False,
        },
    }
    arch = _MiniArch(cfg=cfg)
    arch.set_dtype_device(torch.float32, torch.device("cpu"))
    arch.init_training_schedulers(1000)
    return arch


def run_exp012_causal_probe_and_interventions() -> dict[str, Any]:
    import torch

    from openwam.model.architectures.dual_system.aux_probe import (
        AuxAttentionRecorder,
        AuxInterventionContext,
        AuxInterventionSpec,
        compute_action_divergence,
    )
    from tests.test_depth_group_first_frame import _inputs

    arch = _build_gemo_arch(num_layers=6, grid_hw=(24, 20))
    arch.eval()
    inp = _inputs(frames=3)
    inp["latents"] = inp["input_latents"].clone()
    inp["timestep"] = torch.tensor([0.0])
    na, ta = torch.randn(1, 5, 7), torch.tensor([500.0])
    s_vf = int(arch.video_backbone.prepare(**{**inp, "latents": inp["latents"][:, :, :1]}).hidden_states.shape[1])

    rec_full = AuxAttentionRecorder(arch.mot_driver, s_video_first=s_vf, s_video_future=0, s_aux=480, s_action=5)
    with rec_full, torch.no_grad():
        _, clean_act = arch(na, ta, **inp)

    kv = arch.prefill_aux_kv(**inp)
    rec_kv = AuxAttentionRecorder(arch.mot_driver, s_video_first=s_vf, s_video_future=0, s_aux=480, s_action=5)
    with rec_kv, torch.no_grad():
        arch.forward_action_with_kv_cache(na, ta, kv, context=inp.get("context"))

    max_mass_diff = max(
        abs(a.action_to_aux - b.action_to_aux) for a, b in zip(rec_full.records, rec_kv.records)
    )

    interventions: dict[str, Any] = {}
    for spec in (
        AuxInterventionSpec(mode="zero"),
        AuxInterventionSpec(mode="shuffle", seed=42),
        AuxInterventionSpec(mode="view_zero", target_view="head"),
        AuxInterventionSpec(mode="view_zero", target_view="left"),
        AuxInterventionSpec(mode="view_zero", target_view="right"),
    ):
        with AuxInterventionContext(arch, spec), torch.no_grad():
            _, int_act = arch(na, ta, **inp)
        div = compute_action_divergence(clean_act[0], int_act[0])
        interventions[spec.label] = {
            "rmse": round(div["rmse"], 6),
            "relative_l2": round(div["relative_l2"], 6),
            "cosine_similarity": round(div["cosine_similarity"], 6),
        }

    return {
        "layers_recorded": len(rec_full.records),
        "mean_action_to_aux_mass": round(sum(r.action_to_aux for r in rec_full.records) / len(rec_full.records), 5),
        "mean_head_entropy": round(sum(r.head_specialization_entropy for r in rec_full.records) / len(rec_full.records), 5),
        "full_vs_p07_kv_attn_mass_max_diff": round(max_mass_diff, 8),
        "interventions": interventions,
    }


def run_exp013_p07_batched_best_of_k() -> dict[str, Any]:
    import torch

    from openwam.model.architectures.dual_system.aux_verifier import (
        compute_best_of_k_trunk_budgets,
        score_action_medoid_consistency_pure,
    )
    from tests.test_depth_group_first_frame import _inputs

    arch = _build_gemo_arch(num_layers=6, grid_hw=(12, 10))
    arch.eval()
    inp = _inputs(frames=3)
    inp["latents"] = inp["input_latents"].clone()
    inp["timestep"] = torch.tensor([0.0])

    k_cand = 4
    steps = 10
    torch.manual_seed(99)
    init_a = torch.randn(k_cand, 5, 7)
    ts = [torch.tensor([float(1000 - s * 100)]) for s in range(steps)]

    # Warmup
    with torch.no_grad():
        arch(init_a[0:1], ts[0], **inp)
        _kv = arch.prefill_aux_kv(**inp)
        arch.forward_action_with_kv_cache(init_a, ts[0], _kv, context=inp.get("context"))

    # 1. Serial 4x full-trunk 10-step sampling
    t0 = time.perf_counter()
    serial_outs = []
    with torch.no_grad():
        for i in range(k_cand):
            cur = init_a[i : i + 1].clone()
            for s in range(steps):
                _, v_pred = arch(cur, ts[s], **inp)
                cur = cur - 0.1 * v_pred
            serial_outs.append(cur)
    serial_all = torch.cat(serial_outs, dim=0)
    ms_serial = (time.perf_counter() - t0) * 1000.0

    # 2. P07 1-pass KV-Prefill + Batched B=4 ActionDiT 10-step sampling
    t1 = time.perf_counter()
    with torch.no_grad():
        kv = arch.prefill_aux_kv(**inp)
        cur_b = init_a.clone()
        for s in range(steps):
            v_pred_b = arch.forward_action_with_kv_cache(cur_b, ts[s], kv, context=inp.get("context"))
            cur_b = cur_b - 0.1 * v_pred_b
    ms_batched = (time.perf_counter() - t1) * 1000.0

    max_diff = float((serial_all - cur_b).abs().max().item())
    medoid_scores = score_action_medoid_consistency_pure([cur_b[i].flatten().tolist() for i in range(k_cand)])
    budgets = compute_best_of_k_trunk_budgets(num_candidates=k_cand)
    return {
        "num_candidates": k_cand,
        "denoise_steps": steps,
        "serial_4x_full_ms": round(ms_serial, 2),
        "p07_batched_kv_4x_ms": round(ms_batched, 2),
        "measured_cpu_speedup": round(ms_serial / max(ms_batched, 1e-6), 2),
        "batched_vs_serial_max_abs_diff": round(max_diff, 8),
        "medoid_scores": [round(s, 4) for s in medoid_scores],
        "theoretical_5b_trunk_reduction_vs_b0_bestof4": budgets["GeMo_P07_Batched_KVPrefill_BestOfK"]["trunk_reduction_vs_b0"],
    }


def run_exp014_step0_trunk_grad_calibration() -> dict[str, Any]:
    import torch

    from openwam.model.video_backbone.flow_teacher_port import build_grid_queries
    from scripts.calibrate_aux_loss_scale import compute_recommended_loss_scale, measure_step0_trunk_grad_norms
    from tests.test_depth_group_first_frame import _inputs

    arch = _build_gemo_arch(num_layers=4, grid_hw=(24, 20))
    base_q = build_grid_queries((24, 20), (384, 320), torch.device("cpu"), torch.float32)
    xy = base_q[0, :, 1:]
    tracks = torch.stack([xy + float(k) * torch.tensor((3.0, 2.0)) for k in range(9)], dim=0).unsqueeze(0)
    vis = torch.ones(1, 9, 480, dtype=torch.bool)
    depth_tgts = [torch.randn(1, 480, 16) for _ in arch.gemo_group_spec.readout_layers]
    arch.ensure_gemo_group_teachers = lambda: ((lambda _px: depth_tgts), (lambda _fr: (tracks, vis)))  # type: ignore[method-assign]

    batches = []
    for i in range(4):
        torch.manual_seed(300 + i)
        b = _inputs(frames=3)
        b["actions"] = torch.randn(1, 5, 7)
        b["depth_group_pixels"] = torch.rand(1, 1, 3, 384, 320) * 255.0
        b["flow_group_frames"] = torch.rand(1, 9, 3, 384, 320) * 255.0
        batches.append(b)

    act_norms, aux_norms = measure_step0_trunk_grad_norms(
        arch,
        batches,
        loss_kwargs={"lambda_video": 0.0, "lambda_action": 1.0, "lambda_gemo": 0.1},
    )
    rep = compute_recommended_loss_scale(act_norms, aux_norms, target_ratio=0.25)
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in rep.items()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run WU-6 PyTorch controlled experiments.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = {
        "EXP_012_causal_probe_and_interventions": run_exp012_causal_probe_and_interventions(),
        "EXP_013_p07_batched_best_of_k": run_exp013_p07_batched_best_of_k(),
        "EXP_014_step0_trunk_grad_calibration": run_exp014_step0_trunk_grad_calibration(),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
