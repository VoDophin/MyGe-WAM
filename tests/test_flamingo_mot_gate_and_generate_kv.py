"""Tests for WU-4 Flamingo-MoT Exact Zero-Shock Gate & BaseWAMArchitecture.generate() P07 KV-Prefill."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_source_wiring_for_flamingo_mot_gate_and_generate_kv_prefill() -> None:
    mot_txt = (REPO_ROOT / "openwam/model/architectures/dual_system/mot_driver.py").read_text(encoding="utf-8")
    base_txt = (REPO_ROOT / "openwam/model/architectures/base.py").read_text(encoding="utf-8")
    assert "Flamingo-MoT Exact Zero-Shock Residual Gate" in mot_txt
    assert "action_aux_gate_alphas" in mot_txt
    assert "use_aux_kv_prefill: bool = False" in base_txt
    assert "self.prefill_aux_kv" in base_txt


def test_torch_flamingo_mot_exact_zero_shock_gradckpt_and_generate_kv_if_available() -> None:
    try:
        import numpy as np
        import torch
    except ImportError:
        return

    from openwam.deploy.denoise_schedule import make_schedule
    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from tests.test_depth_group_first_frame import _RecordingBackbone, _inputs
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

    class _ArchWithBackbone(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _DeterministicBackbone(dim=64, num_layers=4, num_heads=4)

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
    gated_cfg = {
        **base_cfg,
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
            "action_aux_residual_gate": True,
        },
    }

    torch.manual_seed(0)
    arch_b0 = _ArchWithBackbone(cfg=base_cfg)
    arch_gated = _ArchWithBackbone(cfg=gated_cfg)
    arch_gated.load_state_dict(arch_b0.state_dict(), strict=False)
    arch_b0.set_dtype_device(torch.float32, torch.device("cpu"))
    arch_gated.set_dtype_device(torch.float32, torch.device("cpu"))
    arch_b0.eval()
    arch_gated.eval()

    # 1. EXACT Step-0 Zero-Shock Theorem: with 1-frame conditioning, gated arch at beta=0
    #    must match B0 action prediction to < 1e-6 (ZERO Softmax denominator dilution!).
    inp_1f = _inputs(frames=1)
    inp_1f["latents"] = inp_1f["input_latents"].clone()
    inp_1f["timestep"] = torch.tensor([0.0])
    noisy_a = torch.randn(1, 5, 7)
    t_a = torch.tensor([500.0])
    with torch.no_grad():
        _, pred_b0 = arch_b0(noisy_a, t_a, **inp_1f)
        _, pred_gated = arch_gated(noisy_a, t_a, **inp_1f)
    step0_err = float((pred_gated - pred_b0).abs().max().item())
    assert step0_err < 1e-6, f"Expected exact zero step-0 shock, got max_err={step0_err}"

    # 2. Full unit gradient at beta=0 BOTH with and without activation checkpointing!
    for use_ckpt in (False, True):
        arch_gated.train()
        arch_gated.zero_grad()
        inp_tr = _inputs(frames=3)
        inp_tr.pop("use_gradient_checkpointing", None)
        inp_tr["latents"] = inp_tr["input_latents"].clone()
        inp_tr["timestep"] = torch.tensor([250.0])
        _, a_pred = arch_gated(
            noisy_a,
            t_a,
            use_gradient_checkpointing=use_ckpt,
            **inp_tr,
        )
        a_pred.pow(2).mean().backward()
        g = arch_gated.gemo_group_stream.action_aux_gate_alpha.grad
        assert g is not None and torch.isfinite(g).all()
        assert float(g.abs().sum().item()) > 0.0, f"Gate grad vanished (use_ckpt={use_ckpt})"

    # 3. End-to-end BaseWAMArchitecture.generate() P07 KV-Prefill exactness WITH non-zero beta_l!
    with torch.no_grad():
        arch_gated.gemo_group_stream.action_aux_gate_alpha.copy_(torch.tensor([0.25, -0.30, 0.45, 0.15]))
    arch_gated.init_training_schedulers(1000)
    arch_gated.eval()
    sched = make_schedule(
        "sync",
        video_scheduler=arch_gated.video_scheduler,
        action_scheduler=arch_gated.action_scheduler,
        num_steps=4,
    )
    res_full = arch_gated.generate(
        sched,
        prompt="pick cube",
        num_frames=3,
        action_num_frames=6,
        height=64,
        width=64,
        seed=42,
        decode_video=False,
        use_aux_kv_prefill=False,
    )
    res_kv = arch_gated.generate(
        sched,
        prompt="pick cube",
        num_frames=3,
        action_num_frames=6,
        height=64,
        width=64,
        seed=42,
        decode_video=False,
        use_aux_kv_prefill=True,
    )
    gen_err = float(np.max(np.abs(res_full["actions"] - res_kv["actions"])))
    assert gen_err < 1e-5, f"generate() P07 KV-prefill diverged: max_err={gen_err}"
