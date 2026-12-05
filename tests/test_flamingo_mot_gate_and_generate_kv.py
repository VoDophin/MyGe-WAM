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


def test_action_sees_future_video_mutual_mask_preservation() -> None:
    mask_txt = (REPO_ROOT / "openwam/model/architectures/utils/mask_modes.py").read_text(encoding="utf-8")
    assert "action_sees_future_video: bool = False" in mask_txt
    assert "mask[a_start:a_end, first:s_video] = True" in mask_txt
    assert "mask[first:s_video, a_start:a_end] = True" in mask_txt
    try:
        import torch
    except ImportError:
        return
    from openwam.model.architectures.utils.mask_modes import build_depth_group_attention_mask
    from tests.test_depth_group_first_frame import _RecordingBackbone

    vb = _RecordingBackbone(dim=64, num_layers=2, num_heads=4)
    m_iso = build_depth_group_attention_mask(
        vb,
        s_video_first=12,
        s_video_future=24,
        s_3d=8,
        s_action=6,
        video_tokens_per_frame=12,
        device=torch.device("cpu"),
        aux_sees_action=False,
        action_sees_future_video=False,
    )
    m_mut = build_depth_group_attention_mask(
        vb,
        s_video_first=12,
        s_video_future=24,
        s_3d=8,
        s_action=6,
        video_tokens_per_frame=12,
        device=torch.device("cpu"),
        aux_sees_action=False,
        action_sees_future_video=True,
    )
    a_start = 12 + 24 + 8
    assert not bool(m_iso[a_start:, 12:36].any())
    assert not bool(m_iso[12:36, a_start:].any())
    assert bool(m_mut[a_start:, 12:36].all())
    assert bool(m_mut[12:36, a_start:].all())
    assert not bool(m_mut[:12, a_start:].any())  # first frame stays causal!


def test_eval_aux_compile_opt_in_and_no_collector_parity() -> None:
    """Opt-in allow_aux_eval_compile preserves R1 default-off and bit-exact eval parity."""
    mot_txt = (REPO_ROOT / "openwam/model/architectures/dual_system/mot_driver.py").read_text(encoding="utf-8")
    jsa_txt = (REPO_ROOT / "openwam/model/architectures/dual_system/joint_self_attn.py").read_text(encoding="utf-8")
    assert "collect_aux_readouts: bool = True" in mot_txt
    assert "allow_aux_eval_compile" in jsa_txt
    assert "_compiled_mot_run_joint_loop_aux" in jsa_txt
    try:
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.depth_group import DepthGroupSpec, inject_depth_group_tokens
    from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
    from tests.test_depth_group_first_frame import _RecordingBackbone

    torch.manual_seed(7)
    vb = _RecordingBackbone(dim=64, num_layers=2, num_heads=4)
    ab = _TinyActionDiT(dim=64, num_layers=2, num_heads=4)
    driver = DualSystemMoTDriver(vb, ab)
    spec = DepthGroupSpec(
        enable=True,
        num_query_tokens=8,
        readout_layers=(1,),
        timestep_mode="inherit",
        aux_sees_action=False,
        action_sees_future_video=True,
        future_video_sees_aux=False,
    )
    latents = torch.randn(1, 4, 2, 3, 4)
    timestep = torch.tensor([500.0])
    aux_tokens = torch.randn(1, 8, 64)
    noisy_actions = torch.randn(1, 6, 14)
    gate_alphas = torch.tensor([0.05, 0.12])

    v1 = inject_depth_group_tokens(vb.prepare(latents=latents, timestep=timestep), aux_tokens, spec=spec, timestep=timestep)
    a1 = ab.prepare_state(noisy_actions, timestep)
    collector = {}
    v1_out, a1_out = driver.run_joint_loop(
        v1, a1, depth_group=spec, depth_group_collector=collector, collect_aux_readouts=True, action_aux_gate_alphas=gate_alphas
    )
    assert 1 in collector

    v2 = inject_depth_group_tokens(vb.prepare(latents=latents, timestep=timestep), aux_tokens, spec=spec, timestep=timestep)
    a2 = ab.prepare_state(noisy_actions, timestep)
    v2_out, a2_out = driver.run_joint_loop(
        v2, a2, depth_group=spec, depth_group_collector=None, collect_aux_readouts=False, action_aux_gate_alphas=gate_alphas
    )
    assert torch.allclose(v1_out.hidden_states, v2_out.hidden_states, atol=0.0, rtol=0.0)
    assert torch.allclose(a1_out.payload.x_action, a2_out.payload.x_action, atol=0.0, rtol=0.0)


def test_v3_plug_and_play_frozen_backbones_and_future_video_drop() -> None:
    """Verify frozen Video+Action backbones still route non-zero grads to GeMo queries & Flamingo gates."""
    trainer_txt = (REPO_ROOT / "openwam/train/openwam_trainer.py").read_text(encoding="utf-8")
    assert "freeze_action_dit_weights_only" in trainer_txt
    try:
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.depth_group import DepthGroupSpec, inject_depth_group_tokens
    from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
    from tests.test_depth_group_first_frame import _RecordingBackbone

    torch.manual_seed(11)
    vb = _RecordingBackbone(dim=64, num_layers=2, num_heads=4)
    ab = _TinyActionDiT(dim=64, num_layers=2, num_heads=4)
    vb.requires_grad_(False)
    ab.requires_grad_(False)
    driver = DualSystemMoTDriver(vb, ab)
    spec = DepthGroupSpec(
        enable=True,
        num_query_tokens=8,
        readout_layers=(1,),
        timestep_mode="inherit",
        aux_sees_action=False,
        action_sees_future_video=True,
        future_video_sees_aux=False,
        future_video_drop_prob=0.35,
    )
    latents = torch.randn(1, 4, 2, 3, 4)
    timestep = torch.tensor([500.0])
    aux_tokens = torch.nn.Parameter(torch.randn(1, 8, 64))
    gate_alphas = torch.nn.Parameter(torch.tensor([0.05, 0.05]))
    noisy_actions = torch.randn(1, 6, 14)

    v = inject_depth_group_tokens(vb.prepare(latents=latents, timestep=timestep), aux_tokens, spec=spec, timestep=timestep)
    a = ab.prepare_state(noisy_actions, timestep)
    _, a_out = driver.run_joint_loop(
        v,
        a,
        depth_group=spec,
        depth_group_collector={},
        action_aux_gate_alphas=gate_alphas,
        drop_future_video_for_action=True,
    )
    loss = a_out.payload.x_action.pow(2).mean()
    loss.backward()
    assert aux_tokens.grad is not None and float(aux_tokens.grad.abs().sum()) > 0.0
    assert gate_alphas.grad is not None and float(gate_alphas.grad.abs().sum()) > 0.0
    assert all(p.grad is None for p in vb.parameters())
    assert all(p.grad is None for p in ab.parameters())
