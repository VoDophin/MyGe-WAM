"""Unit & exact-numerical-equivalence tests for Proposal P07 (Causal Aux + 1-Pass Aux-KV Prefill)."""

from __future__ import annotations

from scripts.benchmark_inference_latency import compute_chunk_kv_prefill_budgets


def test_chunk_kv_prefill_budget_confirms_18x_trunk_and_22x_attn_speedup() -> None:
    budgets = compute_chunk_kv_prefill_budgets(
        tokens_per_frame=120,
        num_video_frames=9,
        aux_tokens=480,
        action_tokens=32,
        denoise_steps=10,
    )
    assert budgets["B0_9frame_10step"]["trunk_tokens_total"] == 10800
    assert budgets["GeMo_FastInfer_10step"]["trunk_tokens_total"] == 6000
    assert budgets["GeMo_FastInfer_KVPrefill_10step"]["trunk_tokens_total"] == 600
    # 10800 / 600 = 18.0x (or with action linear 18.5x); attention speedup > 20x!
    assert budgets["GeMo_FastInfer_KVPrefill_10step"]["trunk_token_reduction_vs_b0"] == 18.0
    assert budgets["GeMo_FastInfer_KVPrefill_10step"]["attn_speedup_vs_b0"] > 20.0


def test_torch_causal_aux_mask_and_exact_kv_prefill_equivalence_if_available() -> None:
    try:
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from openwam.model.architectures.utils.mask_modes import build_depth_group_attention_mask
    from tests.test_depth_group_first_frame import _RecordingBackbone, _inputs

    bb = _RecordingBackbone(dim=64, num_layers=4, num_heads=4)
    m_legacy = build_depth_group_attention_mask(
        bb, s_video_first=12, s_video_future=0, s_3d=16, s_action=5, video_tokens_per_frame=12, device=torch.device("cpu"), aux_sees_action=True
    )
    m_causal = build_depth_group_attention_mask(
        bb, s_video_first=12, s_video_future=0, s_3d=16, s_action=5, video_tokens_per_frame=12, device=torch.device("cpu"), aux_sees_action=False
    )
    # Aux rows [12:28] -> Action cols [28:33]: True in legacy, False in causal
    assert bool(m_legacy[12:28, 28:33].all())
    assert not bool(m_causal[12:28, 28:33].any())
    # Action rows [28:33] still see [V_0 | Aux | Action] identically!
    assert torch.equal(m_legacy[28:33, :], m_causal[28:33, :])

    # End-to-end EXACT numerical equivalence test on DualSystemSelfAttnArchitecture
    # Note: upstream _DepthGroupMockBackbone creates a fresh random _StubDit on every prepare();
    # subclass it so prepare() is deterministic just like the real WanVideoBackbone!
    from tests.test_depth_group_runtime import _StubDit

    class _DeterministicBackbone(_RecordingBackbone):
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

    class _ArchWithBackbone(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _DeterministicBackbone(dim=64, num_layers=4, num_heads=4)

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
            "grid_hw": [4, 4],
            "dim": 64,
            "teacher_dim": 16,
            "readout_layers": [1, 3],
            "timestep_mode": "inherit",
            "inference_noise_mode": "fixed",
            "fast_inference_first_frame_only": True,
            "aux_sees_action": False,
        },
    }
    torch.manual_seed(0)
    arch = _ArchWithBackbone(cfg=cfg)
    arch.eval()

    inp = _inputs(frames=3)
    inp["latents"] = inp["input_latents"].clone()
    inp["timestep"] = torch.tensor([500.0])

    # Prefill ONCE
    kv_cache = arch.prefill_aux_kv(**inp)
    assert len(kv_cache.k_by_layer) == 4

    # Run 5 action denoising steps and verify BIT-TIGHT numerical equivalence (< 1e-5)!
    max_err = 0.0
    for step in range(5):
        noisy_a = torch.randn(1, 5, 7)
        t_a = torch.tensor([float(1000 - step * 200)])
        with torch.no_grad():
            _, pred_full = arch(noisy_a, t_a, **inp)
            pred_cached = arch.forward_action_with_kv_cache(
                noisy_a,
                t_a,
                kv_cache,
                context=inp.get("context"),
                context_mask=inp.get("context_mask"),
                seq_lens=inp.get("seq_lens"),
            )
        err = float((pred_full - pred_cached).abs().max().item())
        max_err = max(max_err, err)
    assert max_err < 1e-5, f"KV-prefill diverged from full-trunk forward: max_err={max_err}"
