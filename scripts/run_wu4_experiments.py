#!/usr/bin/env python3
"""WU-4 Controlled PyTorch Experiments (EXP-005, EXP-006, EXP-007).

Produces real, reproducible PyTorch measurements for:
- **EXP-005 (M5 — Flamingo-MoT Exact Zero-Shock Gate vs Input-Token Gate)**:
  Directly resolves the EXP-001 finding (`delta_l2 = 0.416` Softmax dilution) by
  comparing `none` vs `per_view` input gate vs `flamingo_mot_exact_residual_gate`.
- **EXP-006 (M2-Real — Genuine Wan2.2 `rope_apply` 3D Spatial RoPE vs 1D RoPE)**:
  Uses the exact `rope_apply` from ``openwam/model/video_backbone/wan/models/dit.py``
  (`head_dim=128`, complex split `(22, 21, 21)`) and `extend_freqs_with_query_tokens`
  with NO `slot_pe` to isolate pure RoPE spatial-correspondence learning!
- **EXP-007 (`BaseWAMArchitecture.generate()` End-to-End P07 Aux-KV Prefill)**:
  Measures exact trajectory max-abs-diff and wall-clock speedup inside full
  10-step `generate()` with both `action_aux_residual_gate=True` and `aux_sees_action=False`.

Usage::

    python scripts/run_wu4_experiments.py --out research/reports/wu4_exp_cpu_verified.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence


def _make_deterministic_arch(extra_cfg: dict[str, Any], *, num_layers: int = 4, dim: int = 64, seed: int = 7):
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
            self.video_backbone = _DetBackbone(dim=dim, num_layers=num_layers, num_heads=4)

    torch.manual_seed(seed)
    cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": 7,
        "bridge_interval": 1,
        "dim": dim,
        "ffn_dim": dim * 4,
        "num_heads": 4,
        "text_dim": dim,
        **extra_cfg,
    }
    arch = _MiniArch(cfg=cfg)
    arch.set_dtype_device(torch.float32, torch.device("cpu"))
    arch.init_training_schedulers(1000)
    return arch


def run_exp005_flamingo_mot_zero_shock() -> dict[str, Any]:
    """EXP-005 (M5): Compare step-0 action perturbation & gradient flow across 3 gating regimes."""
    import torch

    from tests.test_depth_group_first_frame import _inputs

    base_arch = _make_deterministic_arch({}, seed=7)
    base_sd = base_arch.state_dict()
    base_arch.eval()

    torch.manual_seed(123)
    inp_1f = _inputs(frames=1)
    inp_1f["latents"] = inp_1f["input_latents"].clone()
    inp_1f["timestep"] = torch.tensor([0.0])
    noisy_a = torch.randn(1, 5, 7)
    t_a = torch.tensor([500.0])
    with torch.no_grad():
        _, a_base = base_arch(noisy_a, t_a, **inp_1f)

    def _eval_regime(name: str, dg_overrides: dict[str, Any]) -> dict[str, Any]:
        arch = _make_deterministic_arch(
            {
                "depth_group": {
                    "enable": True,
                    "grid_hw": [4, 4],
                    "dim": 64,
                    "teacher_dim": 16,
                    "readout_layers": [1, 3],
                    "timestep_mode": "inherit",
                    "aux_sees_action": False,
                    **dg_overrides,
                }
            },
            seed=7,
        )
        arch.load_state_dict(base_sd, strict=False)
        arch.set_dtype_device(torch.float32, torch.device("cpu"))
        arch.eval()
        with torch.no_grad():
            _, a_arm = arch(noisy_a, t_a, **inp_1f)
            delta_l2 = float((a_arm - a_base).norm().item())
            delta_max = float((a_arm - a_base).abs().max().item())

        # Measure Step-0 gradient into gate + 15-step AdamW opening
        arch.train()
        opt = torch.optim.AdamW(arch.parameters(), lr=5e-3)
        targets = [torch.randn(1, 16, 16) for _ in range(2)]
        arch.ensure_depth_group_teacher = lambda: (lambda _px: targets)  # type: ignore[method-assign]
        inp_tr = _inputs(frames=3)
        inp_tr["depth_group_pixels"] = torch.rand(1, 1, 3, 64, 64) * 255.0

        step0_gate_grad = None
        losses_3d = []
        losses_act = []
        for s in range(15):
            opt.zero_grad()
            out = arch.compute_loss(
                actions=torch.randn(1, 5, 7),
                lambda_video=0.0,
                lambda_action=1.0,
                lambda_3d=0.5,
                **inp_tr,
            )
            out["loss"].backward()
            if s == 0:
                if arch.depth_group_stream.action_aux_gate_alpha is not None:
                    step0_gate_grad = float(arch.depth_group_stream.action_aux_gate_alpha.grad.norm().item())
                elif arch.depth_group_stream.aux_gate is not None:
                    step0_gate_grad = float(arch.depth_group_stream.aux_gate.alpha.grad.norm().item())
            opt.step()
            losses_3d.append(round(float(out["loss_3d"].item()), 4))
            losses_act.append(round(float(out["loss_action"].item()), 4))

        final_gate_abs = None
        if arch.depth_group_stream.action_aux_gate_alpha is not None:
            final_gate_abs = round(
                float(torch.tanh(arch.depth_group_stream.action_aux_gate_alpha.detach()).abs().mean().item()), 4
            )
        elif arch.depth_group_stream.aux_gate is not None:
            final_gate_abs = round(
                float(torch.tanh(arch.depth_group_stream.aux_gate.alpha.detach()).abs().mean().item()), 4
            )
        return {
            "regime": name,
            "step0_action_delta_l2_vs_b0": round(delta_l2, 7),
            "step0_action_delta_max_vs_b0": round(delta_max, 7),
            "step0_gate_grad_norm": round(step0_gate_grad, 6) if step0_gate_grad is not None else None,
            "final_mean_abs_gate_step14": final_gate_abs,
            "loss_3d_start_to_end": [losses_3d[0], losses_3d[-1]],
            "loss_action_start_to_end": [losses_act[0], losses_act[-1]],
        }

    return {
        "none": _eval_regime("none", {"aux_gate_mode": "none", "action_aux_residual_gate": False}),
        "input_token_gate_only": _eval_regime("input_token_gate_only", {"aux_gate_mode": "per_view", "action_aux_residual_gate": False}),
        "flamingo_mot_exact_residual_gate": _eval_regime(
            "flamingo_mot_exact_residual_gate",
            {"aux_gate_mode": "none", "action_aux_residual_gate": True},
        ),
    }


def run_exp006_real_wan_rope_3d_vs_1d() -> dict[str, Any]:
    """EXP-006 (M2-Real): Genuine Wan2.2 `rope_apply` `(22,21,21)` 3D Spatial vs 1D RoPE convergence."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from einops import rearrange

    from openwam.model.video_backbone.wan.action_tokens import extend_freqs_with_query_tokens
    from openwam.model.video_backbone.wan.models.dit import precompute_freqs_cis_3d, rope_apply

    # Exact Wan2.2 head_dim=128 -> (22, 21, 21) complex pairs!
    num_heads = 2
    head_dim = 128
    dim = num_heads * head_dim  # 256
    v_h, v_w = 6, 5             # 30 video patches (1 frame)
    g_h, g_w = 12, 10           # 120 query slots (2x2 per video patch, identical ratio to 24x20 / 12x10!)
    s_vid = v_h * v_w
    s_aux = g_h * g_w

    # Build authentic Wan 3D RoPE freqs via official precompute_freqs_cis_3d (dit.py:103-108)
    f_tab, h_tab, w_tab = precompute_freqs_cis_3d(head_dim, end=64, theta=10000.0)
    vid_freqs = torch.cat(
        [
            f_tab[0:1].view(1, 1, 1, -1).expand(1, v_h, v_w, -1),
            h_tab[:v_h].view(1, v_h, 1, -1).expand(1, v_h, v_w, -1),
            w_tab[:v_w].view(1, 1, v_w, -1).expand(1, v_h, v_w, -1),
        ],
        dim=-1,
    ).reshape(s_vid, 1, -1)

    class _WanRoPEBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.q = nn.Linear(dim, dim)
            self.k = nn.Linear(dim, dim)
            self.v = nn.Linear(dim, dim)
            self.o = nn.Linear(dim, dim)
            self.norm2 = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

        def forward(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
            h = self.norm1(x)
            q = rope_apply(self.q(h), freqs, num_heads)
            k = rope_apply(self.k(h), freqs, num_heads)
            v = self.v(h)
            q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
            k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
            v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
            out = F.scaled_dot_product_attention(q, k, v)
            out = rearrange(out, "b n s d -> b s (n d)", n=num_heads)
            x = x + self.o(out)
            x = x + self.ffn(self.norm2(x))
            return x

    def _run_rope_mode(mode: str) -> dict[str, Any]:
        torch.manual_seed(42)
        freqs = extend_freqs_with_query_tokens(
            vid_freqs,
            s_aux,
            theta=10000.0,
            rope_mode=mode,
            grid_hw=(g_h, g_w),
            video_grid_hw=(v_h, v_w),
            temporal_index=1.0,
        )
        # ZERO slot_pe & shared single base query vector -> ONLY RoPE distinguishes slot positions!
        base_q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        blocks = nn.ModuleList([_WanRoPEBlock(), _WanRoPEBlock()])
        head = nn.Linear(dim, 32)
        opt = torch.optim.AdamW(list(blocks.parameters()) + list(head.parameters()) + [base_q], lr=3e-3)

        torch.manual_seed(999)
        target_proj = torch.randn(dim, 32) * (dim ** -0.5)
        losses: list[float] = []
        cos_hist: list[float] = []

        for step in range(45):
            # Fresh random visual scene EVERY step -> memorization is IMPOSSIBLE; model MUST attend spatially!
            torch.manual_seed(5000 + step)
            v_tok = torch.randn(4, s_vid, dim)
            # Ground truth at slot (r, c) is linear transform of its parent video patch (r//2, c//2)
            v_map = v_tok.transpose(1, 2).reshape(4, dim, v_h, v_w)
            tgt_map = F.interpolate(v_map, size=(g_h, g_w), mode="nearest")
            tgt_feat = tgt_map.flatten(2).transpose(1, 2) @ target_proj  # (4, 120, 32)

            q_tok = base_q.expand(4, s_aux, dim)
            x = torch.cat([v_tok, q_tok], dim=1)
            for blk in blocks:
                x = blk(x, freqs)
            pred = head(x[:, s_vid:])

            loss = F.mse_loss(pred, tgt_feat)
            cos = float(F.cosine_similarity(pred.detach(), tgt_feat, dim=-1).mean().item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(round(float(loss.item()), 4))
            cos_hist.append(round(cos, 4))

        return {
            "rope_mode": mode,
            "mse_step0": losses[0],
            "mse_step20": losses[20],
            "mse_step44": losses[-1],
            "cos_step0": cos_hist[0],
            "cos_step20": cos_hist[20],
            "cos_step44": cos_hist[-1],
        }

    return {
        "wan_rope_1d_zero_slot_pe": _run_rope_mode("1d"),
        "wan_rope_spatial_3d_zero_slot_pe": _run_rope_mode("spatial_3d"),
    }


def run_exp007_generate_kv_prefill_e2e() -> dict[str, Any]:
    """EXP-007: End-to-end BaseWAMArchitecture.generate() 10-step P07 KV-Prefill + Flamingo Gate."""
    import numpy as np
    import torch

    from openwam.deploy.denoise_schedule import make_schedule

    arch = _make_deterministic_arch(
        {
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
                "action_aux_residual_gate": True,
            }
        },
        num_layers=6,
        dim=64,
        seed=5,
    )
    with torch.no_grad():
        arch.gemo_group_stream.action_aux_gate_alpha.copy_(torch.tensor([0.2, -0.1, 0.3, 0.15, -0.25, 0.4]))
    arch.eval()
    sched = make_schedule(
        "sync",
        video_scheduler=arch.video_scheduler,
        action_scheduler=arch.action_scheduler,
        num_steps=10,
    )

    # Warmup
    arch.generate(sched, prompt="stack blocks", num_frames=3, action_num_frames=6, height=64, width=64, seed=42, decode_video=False, use_aux_kv_prefill=False)
    arch.generate(sched, prompt="stack blocks", num_frames=3, action_num_frames=6, height=64, width=64, seed=42, decode_video=False, use_aux_kv_prefill=True)

    t0 = time.perf_counter()
    res_full = arch.generate(sched, prompt="stack blocks", num_frames=3, action_num_frames=6, height=64, width=64, seed=42, decode_video=False, use_aux_kv_prefill=False)
    ms_full = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_kv = arch.generate(sched, prompt="stack blocks", num_frames=3, action_num_frames=6, height=64, width=64, seed=42, decode_video=False, use_aux_kv_prefill=True)
    ms_kv = (time.perf_counter() - t1) * 1000.0

    max_diff = float(np.max(np.abs(res_full["actions"] - res_kv["actions"])))
    return {
        "denoise_steps": 10,
        "aux_tokens": 120,
        "action_aux_residual_gate": True,
        "max_abs_diff": max_diff,
        "exact_match_lt_1e5": max_diff < 1e-5,
        "generate_full_ms": round(ms_full, 2),
        "generate_kv_prefill_ms": round(ms_kv, 2),
        "measured_speedup": round(ms_full / max(ms_kv, 1e-6), 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run WU-4 PyTorch controlled experiments.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    results = {
        "EXP_005_flamingo_mot_zero_shock": run_exp005_flamingo_mot_zero_shock(),
        "EXP_006_real_wan_rope_3d_vs_1d": run_exp006_real_wan_rope_3d_vs_1d(),
        "EXP_007_generate_kv_prefill_e2e": run_exp007_generate_kv_prefill_e2e(),
    }
    text = json.dumps(results, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
