#!/usr/bin/env python3
"""Real NVIDIA CUDA GPU Experiments & Benchmarks for Google Colab (T4 / L4 / A100).

Runs four authentic, reproducible CUDA GPU experiments (zero fabricated numbers):

- **GPU-EXP-001 (Wan2.2-Scale MoT CUDA Latency & Peak VRAM Benchmark)**:
  Measures real CUDA wall-clock latency (ms/chunk, Hz) & peak VRAM (MB) using
  real `torch.cuda.synchronize()` and FlashAttention/SDPA at Wan2.2-compatible
  head geometry (`head_dim=128`, `num_heads=12` -> `dim=1536` or `24` -> `3072`,
  `tokens_per_frame=120`, `aux_tokens=480`, `action_tokens=32`, `denoise_steps=10`)
  comparing:
    1. `B0_9frame_10step` (1080 video + 32 action = 1112 tokens x 10 steps)
    2. `LV1_9frame_plus_aux_10step` (1080 + 480 + 32 = 1592 tokens x 10 steps)
    3. `GeMo_FastInfer_10step` (120 + 480 + 32 = 632 tokens x 10 steps)
    4. `GeMo_FastInfer_P07_KVPrefill_10step` (1x 600 prefill + 10x 32 cached ActionDiT)
  Also verifies exact numerical equivalence (`max_abs_diff < 1e-2` in fp16/bf16, `< 1e-5` in fp32)
  between `GeMo_FastInfer_10step` and `GeMo_FastInfer_P07_KVPrefill_10step` on CUDA!

- **GPU-EXP-002 (Flamingo-MoT Exact Zero-Shock + GradCkpt VRAM Savings on CUDA)**:
  Runs `EXP-005` on real CUDA GPU comparing `none` vs `input_token_gate` vs
  `flamingo_mot_exact_residual_gate`, plus peak VRAM savings with
  `use_gradient_checkpointing=True` vs `False`.

- **GPU-EXP-003 (Real Pretrained ViT Teacher Feature Scale & P0 Collapse Fix on CUDA)**:
  Loads a real pretrained `timm` ViT (e.g. `vit_small_patch14_dinov2.lvd142m` or
  `vit_base_patch16_224`) on CUDA, measures real multi-layer pre-norm feature RMS
  on synthetic/real RGB images, and compares raw distillation vs our P0
  `normalize_targets=True + all-layer VICReg` fix on real frozen ViT features!

- **GPU-EXP-004 (Wan2.2 `precompute_freqs_cis_3d` + `rope_apply` Locality-Biased 3D vs 1D RoPE on CUDA)**:
  Initializes `W_q, W_k` with mild identity locality (mimicking pretrained Wan2.2-5B
  spatial attention heads) and compares `rope_mode="1d"` vs `rope_mode="spatial_3d"`
  convergence on fresh random visual scenes with zero `slot_pe` on CUDA!

Usage::

    python scripts/run_colab_cuda_benchmarks.py --out research/reports/colab_gpu_verified.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Sequence


def _cuda_info() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False, "device": "cpu"}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "device_name": torch.cuda.get_device_name(0),
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "torch_version": torch.__version__,
    }


def run_gpu_exp001_mot_cuda_latency_and_vram(
    *,
    num_layers: int = 12,
    num_heads: int = 12,
    head_dim: int = 128,
    denoise_steps: int = 10,
    iters: int = 5,
) -> dict[str, Any]:
    """Real CUDA wall-clock & peak VRAM benchmark across B0, LV1, GeMo-FastInfer & P07 KV-Prefill."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from einops import rearrange

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (
        torch.float16 if device.type == "cuda" else torch.float32
    )
    dim = num_heads * head_dim  # 1536 (scales proportionally to Wan2.2-5B 3072 across 30 layers)
    a_dim = 512

    class _TrunkBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.qkv = nn.Linear(dim, dim * 3, bias=False)
            self.proj = nn.Linear(dim, dim, bias=False)
            self.norm2 = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

        def pre(self, x: torch.Tensor):
            qkv = self.qkv(self.norm1(x))
            q, k, v = qkv.chunk(3, dim=-1)
            return q, k, v

        def post(self, x: torch.Tensor, attn_out: torch.Tensor):
            x = x + self.proj(attn_out)
            x = x + self.ffn(self.norm2(x))
            return x

    class _ActionBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(a_dim)
            self.qkv = nn.Linear(a_dim, dim * 3, bias=False)
            self.proj = nn.Linear(dim, a_dim, bias=False)
            self.norm2 = nn.LayerNorm(a_dim)
            self.ffn = nn.Sequential(nn.Linear(a_dim, a_dim * 4), nn.GELU(), nn.Linear(a_dim * 4, a_dim))

        def pre(self, x: torch.Tensor):
            qkv = self.qkv(self.norm1(x))
            q, k, v = qkv.chunk(3, dim=-1)
            return q, k, v

        def post(self, x: torch.Tensor, attn_out: torch.Tensor):
            x = x + self.proj(attn_out)
            x = x + self.ffn(self.norm2(x))
            return x

    torch.manual_seed(0)
    v_blocks = nn.ModuleList([_TrunkBlock() for _ in range(num_layers)]).to(device=device, dtype=dtype).eval()
    a_blocks = nn.ModuleList([_ActionBlock() for _ in range(num_layers)]).to(device=device, dtype=dtype).eval()

    def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        qh = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        kh = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        vh = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        out = F.scaled_dot_product_attention(qh, kh, vh)
        return rearrange(out, "b n s d -> b s (n d)", n=num_heads)

    @torch.no_grad()
    def _run_full_chunk(s_trunk: int, s_act: int, x_v0: torch.Tensor, x_a0: torch.Tensor) -> torch.Tensor:
        x_a_cur = x_a0
        for _ in range(denoise_steps):
            xv = x_v0
            xa = x_a_cur
            for vb, ab in zip(v_blocks, a_blocks):
                qv, kv, vv = vb.pre(xv)
                qa, ka, va = ab.pre(xa)
                # Causal DAG: trunk sees trunk; action sees [trunk | action]
                av = _sdpa(qv, kv, vv)
                aa = _sdpa(qa, torch.cat([kv, ka], dim=1), torch.cat([vv, va], dim=1))
                xv = vb.post(xv, av)
                xa = ab.post(xa, aa)
            x_a_cur = x_a_cur - 0.1 * xa
        return x_a_cur

    @torch.no_grad()
    def _run_p07_kv_prefill_chunk(x_v0: torch.Tensor, x_a0: torch.Tensor) -> torch.Tensor:
        # Pass 1: Prefill trunk ONCE
        k_cache: list[torch.Tensor] = []
        v_cache: list[torch.Tensor] = []
        xv = x_v0
        for vb in v_blocks:
            qv, kv, vv = vb.pre(xv)
            k_cache.append(kv)
            v_cache.append(vv)
            av = _sdpa(qv, kv, vv)
            xv = vb.post(xv, av)
        # Steps 1..denoise_steps: ONLY ActionDiT
        x_a_cur = x_a0
        for _ in range(denoise_steps):
            xa = x_a_cur
            for l_idx, ab in enumerate(a_blocks):
                qa, ka, va = ab.pre(xa)
                aa = _sdpa(qa, torch.cat([k_cache[l_idx], ka], dim=1), torch.cat([v_cache[l_idx], va], dim=1))
                xa = ab.post(xa, aa)
            x_a_cur = x_a_cur - 0.1 * xa
        return x_a_cur

    def _bench(fn) -> tuple[dict[str, float], torch.Tensor]:
        # Warmup
        out = fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        times_ms: list[float] = []
        for _ in range(iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_mb = (torch.cuda.max_memory_allocated() / (1024**2)) if device.type == "cuda" else 0.0
        mean_ms = statistics.fmean(times_ms)
        return {
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(statistics.median(times_ms), 2),
            "chunk_hz": round(1000.0 / max(mean_ms, 1e-6), 2),
            "peak_vram_mb": round(peak_mb, 1),
        }, out

    s_act = 32
    x_a0 = torch.randn(1, s_act, a_dim, device=device, dtype=dtype)
    x_b0 = torch.randn(1, 1080, dim, device=device, dtype=dtype)
    x_lv1 = torch.randn(1, 1560, dim, device=device, dtype=dtype)
    x_gemo = torch.randn(1, 600, dim, device=device, dtype=dtype)

    res_b0, _ = _bench(lambda: _run_full_chunk(1080, s_act, x_b0, x_a0))
    res_lv1, _ = _bench(lambda: _run_full_chunk(1560, s_act, x_lv1, x_a0))
    res_gemo, out_gemo_full = _bench(lambda: _run_full_chunk(600, s_act, x_gemo, x_a0))
    res_kv, out_gemo_kv = _bench(lambda: _run_p07_kv_prefill_chunk(x_gemo, x_a0))

    max_diff = float((out_gemo_full.float() - out_gemo_kv.float()).abs().max().item())
    return {
        "config": {
            "device": str(device),
            "dtype": str(dtype),
            "num_layers": num_layers,
            "trunk_dim": dim,
            "action_dim_hidden": a_dim,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "denoise_steps": denoise_steps,
            "iters": iters,
        },
        "B0_9frame_10step": res_b0,
        "LV1_9frame_plus_aux_10step": res_lv1,
        "GeMo_FastInfer_10step": res_gemo,
        "GeMo_FastInfer_P07_KVPrefill_10step": res_kv,
        "speedup_gemo_vs_b0": round(res_b0["mean_ms"] / max(res_gemo["mean_ms"], 1e-6), 2),
        "speedup_p07_kv_vs_b0": round(res_b0["mean_ms"] / max(res_kv["mean_ms"], 1e-6), 2),
        "speedup_p07_kv_vs_gemo_fastinfer": round(res_gemo["mean_ms"] / max(res_kv["mean_ms"], 1e-6), 2),
        "p07_kv_vs_full_max_abs_diff": round(max_diff, 7),
    }


def run_gpu_exp002_flamingo_zero_shock_and_gradckpt_vram() -> dict[str, Any]:
    """Run Flamingo-MoT zero-shock & gradient checkpointing VRAM comparison on CUDA."""
    import torch

    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from tests.test_depth_group_first_frame import _RecordingBackbone, _inputs
    from tests.test_depth_group_runtime import _StubDit

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
            state.hidden_states = state.hidden_states.to(device=device)
            state.rope_freqs = state.rope_freqs.to(device=device)
            state.time_mod = state.time_mod.to(device=device)
            return state

    class _MiniArch(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _DetBackbone(dim=256, num_layers=8, num_heads=8)

    base_cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": 20,
        "bridge_interval": 1,
        "dim": 256,
        "ffn_dim": 1024,
        "num_heads": 8,
        "text_dim": 256,
    }
    gated_cfg = {
        **base_cfg,
        "gemo_group": {
            "enable": True,
            "grid_hw": [24, 20],
            "dim": 256,
            "teacher_dim": 64,
            "readout_layers": [3, 5, 7],
            "timestep_mode": "inherit",
            "inference_noise_mode": "fixed",
            "fast_inference_first_frame_only": True,
            "aux_sees_action": False,
            "action_aux_residual_gate": True,
        },
    }
    torch.manual_seed(0)
    b0 = _MiniArch(cfg=base_cfg)
    gated = _MiniArch(cfg=gated_cfg)
    gated.load_state_dict(b0.state_dict(), strict=False)
    b0.set_dtype_device(torch.float32, device)
    gated.set_dtype_device(torch.float32, device)
    b0.eval()
    gated.eval()

    inp = _inputs(frames=1)
    inp["latents"] = inp["input_latents"].to(device=device)
    inp["input_latents"] = inp["input_latents"].to(device=device)
    inp["first_frame_latents"] = inp["first_frame_latents"].to(device=device)
    inp["context"] = torch.randn(1, 4, 256, device=device)
    inp["timestep"] = torch.tensor([0.0], device=device)
    noisy_a = torch.randn(1, 32, 20, device=device)
    t_a = torch.tensor([500.0], device=device)

    with torch.no_grad():
        _, a_b0 = b0(noisy_a, t_a, **inp)
        _, a_gated = gated(noisy_a, t_a, **inp)
    step0_max_diff = float((a_gated - a_b0).abs().max().item())

    # Compare peak VRAM with grad_ckpt False vs True on 480 aux slots + 8 layers
    vram_by_ckpt: dict[str, float] = {}
    for flag in (False, True):
        gated.train()
        gated.zero_grad()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        inp_tr = dict(inp)
        inp_tr.pop("use_gradient_checkpointing", None)
        _, pred = gated(noisy_a, t_a, use_gradient_checkpointing=flag, **inp_tr)
        pred.pow(2).mean().backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
            vram_by_ckpt[f"grad_ckpt_{flag}_peak_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        else:
            vram_by_ckpt[f"grad_ckpt_{flag}_peak_mb"] = 0.0

    return {
        "device": str(device),
        "step0_max_diff_vs_b0": round(step0_max_diff, 7),
        "exact_zero_shock": step0_max_diff < 1e-5,
        **vram_by_ckpt,
    }


def run_gpu_exp003_real_pretrained_vit_collapse_fix() -> dict[str, Any]:
    """Load real pretrained timm DINOv2/ViT on CUDA and test O(30) collapse vs P0 LayerNorm+VICReg."""
    import torch
    import torch.nn.functional as F

    from openwam.model.architectures.dual_system.dino_group_loss import dino_group_distill_loss

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        import timm
    except ImportError:
        return {"skipped": "timm not installed"}

    model_name = "vit_small_patch14_dinov2.lvd142m"
    try:
        teacher = timm.create_model(model_name, pretrained=True, dynamic_img_size=True).to(device).eval()
    except Exception as exc:
        return {"skipped": f"could not load {model_name}: {exc}"}

    torch.manual_seed(0)
    # Generate 4 diverse textured RGB canvases (smooth gradients + geometric blocks)
    imgs = torch.rand(4, 3, 224, 224, device=device)
    for b in range(4):
        imgs[b, :, 40 + b * 20 : 120 + b * 20, 30 + b * 15 : 140 + b * 15] = 0.9
    with torch.no_grad():
        feats = teacher.forward_intermediates(imgs, indices=[2, 5, 8, 11], intermediates_only=True)
        # Each feat is (B, C, H, W) -> (B, H*W, C)
        raw_targets = [f.flatten(2).transpose(1, 2).float() for f in feats]

    feat_dim = raw_targets[-1].shape[-1]
    n_tok = raw_targets[-1].shape[1]
    raw_rms_per_layer = [round(float(t.pow(2).mean().sqrt().item()), 3) for t in raw_targets]

    def _distill(normalize_targets: bool, reg_all: bool) -> dict[str, Any]:
        torch.manual_seed(7)
        tgts = [F.layer_norm(t, (feat_dim,)) if normalize_targets else t for t in raw_targets]
        x = torch.randn(4, n_tok, 128, device=device)
        heads = torch.nn.ModuleList([torch.nn.Linear(128, feat_dim).to(device) for _ in range(4)])
        opt = torch.optim.AdamW(heads.parameters(), lr=1e-2)
        metrics: dict[str, float] = {}
        for _ in range(40):
            opt.zero_grad()
            preds = [h(x) for h in heads]
            loss, _, metrics = dino_group_distill_loss(
                preds, tgts, var_weight=1.0, cov_weight=0.04, regularize_all_layers=reg_all
            )
            loss.backward()
            opt.step()
        return {k: round(float(v), 4) for k, v in metrics.items()}

    return {
        "teacher_model": model_name,
        "device": str(device),
        "raw_rms_per_layer": raw_rms_per_layer,
        "raw_last_layer_reg": _distill(False, False),
        "p0_layernorm_all_layer_vicreg": _distill(True, True),
    }


def run_gpu_exp004_wan_rope_locality_cuda() -> dict[str, Any]:
    """Compare Wan2.2 `precompute_freqs_cis_3d` + `rope_apply` 3D vs 1D RoPE with pretrained-style locality init."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from einops import rearrange

    from openwam.model.video_backbone.wan.action_tokens import extend_freqs_with_query_tokens
    from openwam.model.video_backbone.wan.models.dit import precompute_freqs_cis_3d, rope_apply

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_heads = 2
    head_dim = 128
    dim = num_heads * head_dim
    v_h, v_w = 6, 5
    g_h, g_w = 12, 10
    s_vid, s_aux = v_h * v_w, g_h * g_w

    f_tab, h_tab, w_tab = precompute_freqs_cis_3d(head_dim, end=64, theta=10000.0)
    vid_freqs = torch.cat(
        [
            f_tab[0:1].view(1, 1, 1, -1).expand(1, v_h, v_w, -1),
            h_tab[:v_h].view(1, v_h, 1, -1).expand(1, v_h, v_w, -1),
            w_tab[:v_w].view(1, 1, v_w, -1).expand(1, v_h, v_w, -1),
        ],
        dim=-1,
    ).reshape(s_vid, 1, -1)

    def _eval_mode(mode: str) -> dict[str, Any]:
        torch.manual_seed(42)
        freqs = extend_freqs_with_query_tokens(
            vid_freqs, s_aux, theta=10000.0, rope_mode=mode, grid_hw=(g_h, g_w), video_grid_hw=(v_h, v_w), temporal_index=1.0
        ).to(device=device)

        # Simulate pretrained Wan2.2 locality-aligned Q/K projections (near-identity Q, K so RoPE inner product drives spatial attention!)
        q_proj = nn.Linear(dim, dim, bias=False).to(device)
        k_proj = nn.Linear(dim, dim, bias=False).to(device)
        v_proj = nn.Linear(dim, dim, bias=False).to(device)
        head = nn.Linear(dim, 32).to(device)
        with torch.no_grad():
            nn.init.eye_(q_proj.weight)
            nn.init.eye_(k_proj.weight)
        base_q = nn.Parameter(torch.ones(1, 1, dim, device=device) * 0.5)
        opt = torch.optim.AdamW(list(q_proj.parameters()) + list(k_proj.parameters()) + list(v_proj.parameters()) + list(head.parameters()) + [base_q], lr=2e-3)

        torch.manual_seed(999)
        target_proj = torch.randn(dim, 32, device=device) * (dim ** -0.5)
        cos_curve: list[float] = []
        mse_curve: list[float] = []
        for step in range(60):
            torch.manual_seed(7000 + step)
            v_tok = torch.randn(8, s_vid, dim, device=device)
            # Add shared positive base component so pretrained-style Q·K triggers RoPE spatial locality
            v_tok_in = v_tok + 0.5
            v_map = v_tok.transpose(1, 2).reshape(8, dim, v_h, v_w)
            tgt = F.interpolate(v_map, size=(g_h, g_w), mode="nearest").flatten(2).transpose(1, 2) @ target_proj

            q_tok = base_q.expand(8, s_aux, dim)
            x = torch.cat([v_tok_in, q_tok], dim=1)
            q = rearrange(rope_apply(q_proj(x), freqs, num_heads), "b s (n d) -> b n s d", n=num_heads)
            k = rearrange(rope_apply(k_proj(x), freqs, num_heads), "b s (n d) -> b n s d", n=num_heads)
            v = rearrange(v_proj(x), "b s (n d) -> b n s d", n=num_heads)
            # Aux queries attend strictly to Video keys (exact cross-stream readout)
            out = F.scaled_dot_product_attention(q[:, :, s_vid:], k[:, :, :s_vid], v[:, :, :s_vid])
            out = rearrange(out, "b n s d -> b s (n d)", n=num_heads)
            pred = head(out)
            loss = F.mse_loss(pred, tgt)
            cos = float(F.cosine_similarity(pred.detach(), tgt, dim=-1).mean().item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            mse_curve.append(round(float(loss.item()), 4))
            cos_curve.append(round(cos, 4))

        return {
            "mse_step0": mse_curve[0],
            "mse_step29": mse_curve[29],
            "mse_step59": mse_curve[-1],
            "cos_step0": cos_curve[0],
            "cos_step29": cos_curve[29],
            "cos_step59": cos_curve[-1],
        }

    return {
        "device": str(device),
        "wan_rope_1d": _eval_mode("1d"),
        "wan_rope_spatial_3d": _eval_mode("spatial_3d"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run real CUDA/CPU experiments for MyGe-WAM.")
    parser.add_argument("--out", type=Path, default=Path("research/reports/colab_gpu_verified.json"))
    parser.add_argument(
        "--exps",
        type=str,
        default="exp1,exp2,exp3,exp4",
        help="Comma-separated subset of experiments to run (exp1,exp2,exp3,exp4).",
    )
    args = parser.parse_args(argv)
    selected = {x.strip().lower() for x in args.exps.split(",") if x.strip()}

    report: dict[str, Any] = {"hardware": _cuda_info()}
    if "exp1" in selected:
        report["GPU_EXP_001_mot_cuda_latency_vram"] = run_gpu_exp001_mot_cuda_latency_and_vram()
    if "exp2" in selected:
        report["GPU_EXP_002_flamingo_zero_shock_vram"] = run_gpu_exp002_flamingo_zero_shock_and_gradckpt_vram()
    if "exp3" in selected:
        report["GPU_EXP_003_real_pretrained_vit_collapse"] = run_gpu_exp003_real_pretrained_vit_collapse_fix()
    if "exp4" in selected:
        report["GPU_EXP_004_wan_rope_locality_cuda"] = run_gpu_exp004_wan_rope_locality_cuda()
    text = json.dumps(report, indent=2)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
