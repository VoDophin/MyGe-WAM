#!/usr/bin/env python3
"""WU-5 Controlled PyTorch Experiments (EXP-008 & EXP-009).

- **EXP-008 (P08 Layer-Selective Injection `aux_injection_start_layer` Sweep)**:
  Sweeps `aux_injection_start_layer ∈ {0, 2, 4, 6}` on a 6-layer
  `DualSystemSelfAttnArchitecture` (with identical `B0` weights), measuring:
    - Step-0 action perturbation vs `B0` (demonstrating smooth decay to exact `0.0` at `L_start=6`)
    - End-to-end `JointInferenceEngine` P07 KV-Prefill exactness (`max_abs_diff`) & wall-clock latency!
- **EXP-009 (LIBERO-Plus `active_views=("head","left")` Black-Tile Teacher Skipping)**:
  Measures exact frozen-teacher forward reduction (`3 -> 2`, `33.3%`) and zero
  black-tile contamination on `DA3TeacherPort` & `FlowTeacherPort`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence


def run_exp008_p08_layer_selective_sweep() -> dict[str, Any]:
    import numpy as np
    import torch
    from omegaconf import OmegaConf

    from openwam.deploy.engine import JointInferenceEngine
    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from tests.test_depth_group_first_frame import _RecordingBackbone, _inputs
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
            self.video_backbone = _DetBackbone(dim=64, num_layers=6, num_heads=4)

    base_cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": 7,
        "bridge_interval": 1,
        "dim": 64,
        "ffn_dim": 256,
        "num_heads": 4,
        "text_dim": 64,
    }
    torch.manual_seed(0)
    b0 = _MiniArch(cfg=base_cfg)
    b0.set_dtype_device(torch.float32, torch.device("cpu"))
    b0.init_training_schedulers(1000)
    b0.eval()
    b0_sd = b0.state_dict()

    inp = _inputs(frames=1)
    inp["latents"] = inp["input_latents"].clone()
    inp["timestep"] = torch.tensor([0.0])
    na, ta = torch.randn(1, 5, 7), torch.tensor([500.0])
    with torch.no_grad():
        _, a_b0 = b0(na, ta, **inp)

    deploy_full = OmegaConf.create(
        {
            "inference": {"denoise_steps": 10, "denoise_mode": "sync", "num_frames": 6, "video_num_frames": 3, "height": 64, "width": 64},
            "optimization": {"decode_video": False, "aux_kv_prefill": False, "dit_cache": {"enabled": False}},
        }
    )
    deploy_kv = OmegaConf.create(
        {
            "inference": {"denoise_steps": 10, "denoise_mode": "sync", "num_frames": 6, "video_num_frames": 3, "height": 64, "width": 64},
            "optimization": {"decode_video": False, "aux_kv_prefill": True, "dit_cache": {"enabled": False}},
        }
    )

    sweep: dict[str, Any] = {}
    for start_l in (0, 2, 4, 6):
        cfg = {
            **base_cfg,
            "gemo_group": {
                "enable": True,
                "grid_hw": [12, 10],
                "dim": 64,
                "teacher_dim": 16,
                "readout_layers": [1, 3, 5],
                "timestep_mode": "inherit",
                "inference_noise_mode": "fixed",
                "fast_inference_first_frame_only": True,
                "aux_sees_action": False,
                "aux_injection_start_layer": start_l,
            },
        }
        torch.manual_seed(0)
        arch = _MiniArch(cfg=cfg)
        arch.load_state_dict(b0_sd, strict=False)
        arch.set_dtype_device(torch.float32, torch.device("cpu"))
        arch.init_training_schedulers(1000)
        arch.eval()

        with torch.no_grad():
            _, a_arm = arch(na, ta, **inp)
            delta_l2 = float((a_arm - a_b0).norm().item())

        eng_full = JointInferenceEngine(cfg=deploy_full, architecture=arch)
        eng_kv = JointInferenceEngine(cfg=deploy_kv, architecture=arch)
        eng_full.generate({"prompt": "stack", "seed": 42})
        eng_kv.generate({"prompt": "stack", "seed": 42})

        t0 = time.perf_counter()
        out_full = eng_full.generate({"prompt": "stack", "seed": 42})
        ms_full = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        out_kv = eng_kv.generate({"prompt": "stack", "seed": 42})
        ms_kv = (time.perf_counter() - t1) * 1000.0
        max_diff = float(np.max(np.abs(out_full["actions"] - out_kv["actions"])))

        sweep[f"start_layer_{start_l}"] = {
            "aux_injection_start_layer": start_l,
            "active_aux_layers": f"{start_l}..5" if start_l < 6 else "none",
            "step0_delta_l2_vs_b0": round(delta_l2, 6),
            "engine_kv_vs_full_max_diff": max_diff,
            "engine_full_10step_ms": round(ms_full, 2),
            "engine_kv_10step_ms": round(ms_kv, 2),
            "measured_speedup": round(ms_full / max(ms_kv, 1e-6), 2),
        }
    return sweep


def run_exp009_libero_active_views_skip() -> dict[str, Any]:
    import torch

    from openwam.model.video_backbone.da3_teacher_port import DA3TeacherPort
    from openwam.model.video_backbone.flow_teacher_port import FlowTeacherPort
    from openwam.model.video_backbone.multiview_canvas import LCanvasLayout, slot_index_map

    results: dict[str, Any] = {}
    idx_map = slot_index_map(LCanvasLayout(active_views=("head", "left")))
    for label, views in (("robotwin_3cam", ("head", "left", "right")), ("libero_2cam", ("head", "left"))):
        da3_calls = 0
        da3 = DA3TeacherPort.__new__(DA3TeacherPort)
        torch.nn.Module.__init__(da3)
        da3.grid_h, da3.grid_w, da3.num_views, da3.grid_size, da3.feature_dim = 24, 20, 1, 36, 8
        da3.per_view_canvas = True
        da3.active_views = views

        def _da3_fn(crop):
            nonlocal da3_calls
            da3_calls += 1
            return [torch.ones(crop.shape[0], 36 * 36, 8)]

        da3.teacher = _da3_fn
        da3_out = da3(torch.rand(1, 1, 3, 384, 320))

        flow_calls = 0
        flow = FlowTeacherPort.__new__(FlowTeacherPort)
        torch.nn.Module.__init__(flow)
        flow.grid_h, flow.grid_w, flow.num_query_tokens = 24, 20, 480
        flow.per_view_canvas = True
        flow.active_views = views

        def _flow_fn(v_vid, queries):
            nonlocal flow_calls
            flow_calls += 1
            return torch.ones(v_vid.shape[0], v_vid.shape[1], queries.shape[1], 2), torch.ones(
                v_vid.shape[0], v_vid.shape[1], queries.shape[1], dtype=torch.bool
            )

        flow.model = _flow_fn
        _, vis = flow(torch.rand(1, 5, 3, 384, 320))
        results[label] = {
            "active_views": list(views),
            "da3_teacher_calls": da3_calls,
            "flow_teacher_calls": flow_calls,
            "right_tile_da3_abs_sum": float(da3_out[0][0, idx_map["right"]].abs().sum().item()),
            "right_tile_flow_visible_count": int(vis[0, :, idx_map["right"]].sum().item()),
        }
    results["teacher_call_reduction_pct"] = round(
        100.0 * (results["robotwin_3cam"]["da3_teacher_calls"] - results["libero_2cam"]["da3_teacher_calls"])
        / results["robotwin_3cam"]["da3_teacher_calls"],
        2,
    )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run WU-5 PyTorch controlled experiments.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = {
        "EXP_008_p08_layer_selective_sweep": run_exp008_p08_layer_selective_sweep(),
        "EXP_009_libero_active_views_skip": run_exp009_libero_active_views_skip(),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
