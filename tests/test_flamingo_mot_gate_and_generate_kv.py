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

    from openwam.model.architectures.dual_system.depth_group import DepthGroupSpec
    from tests.test_depth_group_runtime import _make_driver, _make_joint_states

    torch.manual_seed(7)
    driver, vb, ab = _make_driver(num_layers=4, dim=32)
    spec = DepthGroupSpec(
        dim=32,
        teacher_dim=16,
        readout_layers=(1, 3),
        timestep_mode="inherit",
        aux_sees_action=False,
        action_sees_future_video=True,
        future_video_sees_aux=False,
    )
    v1, a1 = _make_joint_states(vb, ab, frames=2, num_query=spec.num_query_tokens)
    v2, a2 = _make_joint_states(vb, ab, frames=2, num_query=spec.num_query_tokens)
    v2.hidden_states = v1.hidden_states.clone()
    v2.context = v1.context.clone()
    a2.payload.x_action = a1.payload.x_action.clone()
    a2.payload.context = a1.payload.context.clone()
    gate_alphas = torch.tensor([0.05, 0.08, 0.10, 0.12])

    collector: dict = {}
    with torch.no_grad():
        v1_out, a1_out = driver.run_joint_loop(
            v1, a1, depth_group=spec, depth_group_collector=collector, collect_aux_readouts=True, action_aux_gate_alphas=gate_alphas
        )
        assert sorted(collector) == [1, 3]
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

    from openwam.model.architectures.dual_system.depth_group import DepthGroupSpec
    from tests.test_depth_group_runtime import _make_driver, _make_joint_states

    torch.manual_seed(11)
    driver, vb, ab = _make_driver(num_layers=4, dim=32)
    vb.requires_grad_(False)
    ab.requires_grad_(False)
    spec = DepthGroupSpec(
        dim=32,
        teacher_dim=16,
        readout_layers=(1, 3),
        timestep_mode="inherit",
        aux_sees_action=False,
        action_sees_future_video=True,
        future_video_sees_aux=False,
        future_video_drop_prob=0.35,
    )
    v, a = _make_joint_states(vb, ab, frames=2, num_query=spec.num_query_tokens)
    s_video = int(v.grid_frames) * v.grid_height * v.grid_width
    aux_tokens = torch.nn.Parameter(v.hidden_states[:, s_video:, :].detach().clone())
    v.hidden_states = torch.cat([v.hidden_states[:, :s_video, :].detach(), aux_tokens], dim=1)
    gate_alphas = torch.nn.Parameter(torch.tensor([0.05, 0.05, 0.05, 0.05]))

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


def test_v4_asymmetric_clean_teacher_ood_student_aug() -> None:
    """Verify v4 asymmetric OOD augmentation never mutates clean teacher frames and preserves shape/mode."""
    base_txt = (REPO_ROOT / "openwam/model/architectures/base.py").read_text(encoding="utf-8")
    assert "student_ood_aug_prob" in base_txt
    assert "apply_asymmetric_ood_student_aug" in base_txt
    try:
        import random
        from PIL import Image
    except ImportError:
        return

    from openwam.dataloader.transforms.video import apply_asymmetric_ood_student_aug

    clean = [Image.new("RGB", (64, 48), (120, 80, 200)) for _ in range(3)]
    clean_bytes_before = [im.tobytes() for im in clean]
    aug = apply_asymmetric_ood_student_aug(
        clean,
        brightness=0.45,
        contrast=0.45,
        saturation=0.45,
        grayscale_prob=0.0,
        blur_prob=1.0,
        cutout_prob=1.0,
        rng=random.Random(42),
    )
    assert len(aug) == len(clean)
    assert all(im.size == (64, 48) and im.mode == "RGB" for im in aug)
    # Clean teacher frames must be 100% untouched!
    assert [im.tobytes() for im in clean] == clean_bytes_before
    # Student frames must be perturbed and temporally consistent across identical clean frames
    assert aug[0].tobytes() != clean_bytes_before[0]
    assert aug[0].tobytes() == aug[1].tobytes() == aug[2].tobytes()

    # v5 opt-in future_blur_prob=1.0: frame 0 stays sharp-OOD while frames[1:] get extra blur
    # (use checkerboard pattern so GaussianBlur visibly changes future frames!)
    checker = Image.new("RGB", (64, 48), (20, 20, 20))
    px = checker.load()
    for y in range(48):
        for x in range(64):
            if (x // 4 + y // 4) % 2 == 0:
                px[x, y] = (230, 180, 90)
    clean_chk = [checker.copy() for _ in range(3)]
    clean_chk_bytes = [im.tobytes() for im in clean_chk]
    aug_fb = apply_asymmetric_ood_student_aug(
        clean_chk,
        blur_prob=0.0,
        cutout_prob=0.0,
        future_blur_prob=1.0,
        rng=random.Random(7),
    )
    assert [im.tobytes() for im in clean_chk] == clean_chk_bytes
    assert aug_fb[0].tobytes() != aug_fb[1].tobytes()
    assert aug_fb[1].tobytes() == aug_fb[2].tobytes()


def test_nodistill_control_freezes_unused_readouts_and_clears_preds() -> None:
    """When lambda_aux == 0.0, unused aux readout heads are frozen and stale pred graphs cleared (prevents ZeRO-2 OOM)."""
    trainer_txt = (REPO_ROOT / "openwam/train/openwam_trainer.py").read_text(encoding="utf-8")
    base_txt = (REPO_ROOT / "openwam/model/architectures/base.py").read_text(encoding="utf-8")
    assert "Frozen unused %s.%s" in trainer_txt
    assert "depth_readout" in trainer_txt and "flow_readout" in trainer_txt
    assert "Release unused aux readout graphs immediately" in base_txt
    assert "_gemo_group_predictions" in base_txt
    assert "0.0 * video_noise_pred.sum()" in base_txt


def test_v6_aux_action_bridge_zero_shock_grad_and_hnfv() -> None:
    """Verify v6 GeMoActionBridge: exact Step-0 B0 identity, non-zero grads under checkpointing, and high-noise FV hook."""
    base_txt = (REPO_ROOT / "openwam/model/architectures/base.py").read_text(encoding="utf-8")
    assert "high_noise_future_video_prob" in base_txt
    assert "high_noise_future_video_min_sigma" in base_txt
    try:
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.aux_action_bridge import AuxActionBridgeStack
    from openwam.model.architectures.dual_system.depth_group import DepthGroupSpec
    from tests.test_depth_group_runtime import _make_driver, _make_joint_states

    torch.manual_seed(19)
    driver, vb, ab = _make_driver(num_layers=4, dim=32)
    driver.attention_mask_mode = "mutual"
    vb.requires_grad_(False)
    ab.requires_grad_(False)
    spec = DepthGroupSpec(
        dim=32,
        teacher_dim=16,
        readout_layers=(2, 3),
        timestep_mode="inherit",
        aux_sees_action=False,
        action_sees_future_video=True,
        future_video_sees_aux=False,
        aux_injection_start_layer=2,
        action_aux_bridge_rank=16,
    )
    bridges = AuxActionBridgeStack(num_layers=4, start_layer=2, dim=32, rank=16)

    # 1. Exact Step-0 bit-identical B0 parity (zero-init o_up -> 0.000000 delta)
    v_b0, a_b0 = _make_joint_states(vb, ab, frames=2, num_query=0)
    v_v6, a_v6 = _make_joint_states(vb, ab, frames=2, num_query=spec.num_query_tokens)
    s_vid = int(v_b0.grid_frames) * v_b0.grid_height * v_b0.grid_width
    v_v6.hidden_states[:, :s_vid] = v_b0.hidden_states.clone()
    v_v6.context = v_b0.context.clone()
    a_v6.payload.x_action = a_b0.payload.x_action.clone()
    a_v6.payload.context = a_b0.payload.context.clone()

    with torch.no_grad():
        vb0_out, ab0_out = driver.run_joint_loop(v_b0, a_b0)
        vv6_out, av6_out = driver.run_joint_loop(
            v_v6, a_v6, depth_group=spec, depth_group_collector={}, aux_action_bridges=bridges, aux_bridge_scale=1.0
        )
    assert torch.allclose(ab0_out.payload.x_action, av6_out.payload.x_action, atol=1e-5, rtol=1e-5)
    assert torch.allclose(vb0_out.hidden_states, vv6_out.hidden_states[:, :s_vid], atol=1e-5, rtol=1e-5)

    # 2. Step-0 backward under gradient checkpointing flows non-zero grad into o_up; Step-1 flows into k_up/v_up/aux!
    v_tr, a_tr = _make_joint_states(vb, ab, frames=2, num_query=spec.num_query_tokens)
    aux_tokens = torch.nn.Parameter(v_tr.hidden_states[:, s_vid:, :].detach().clone())
    v_tr.hidden_states = torch.cat([v_tr.hidden_states[:, :s_vid, :].detach(), aux_tokens], dim=1)
    ab.train()
    _, a_out0 = driver.run_joint_loop(
        v_tr, a_tr, use_gradient_checkpointing=True, depth_group=spec, depth_group_collector={}, aux_action_bridges=bridges
    )
    a_out0.payload.x_action.pow(2).mean().backward()
    assert all(b.o_up.weight.grad is not None and float(b.o_up.weight.grad.abs().sum()) > 0.0 for b in bridges.bridges)
    assert all(p.grad is None for p in vb.parameters())
    assert all(p.grad is None for p in ab.parameters())

    # Simulate one tiny SGD step on o_up -> verify k_up, v_up, and aux_tokens receive non-zero grads on Step 1!
    with torch.no_grad():
        for b in bridges.bridges:
            b.o_up.weight.sub_(0.1 * b.o_up.weight.grad)
    bridges.zero_grad()
    aux_tokens.grad = None
    v_tr2, a_tr2 = _make_joint_states(vb, ab, frames=2, num_query=spec.num_query_tokens)
    v_tr2.hidden_states = torch.cat([v_tr2.hidden_states[:, :s_vid, :].detach(), aux_tokens], dim=1)
    _, a_out1 = driver.run_joint_loop(
        v_tr2, a_tr2, use_gradient_checkpointing=True, depth_group=spec, depth_group_collector={}, aux_action_bridges=bridges
    )
    a_out1.payload.x_action.pow(2).mean().backward()
    assert all(b.k_up.weight.grad is not None and float(b.k_up.weight.grad.abs().sum()) > 0.0 for b in bridges.bridges)
    assert all(b.v_up.weight.grad is not None and float(b.v_up.weight.grad.abs().sum()) > 0.0 for b in bridges.bridges)
    assert aux_tokens.grad is not None and float(aux_tokens.grad.abs().sum()) > 0.0


def test_v7_lora_zero_init_key_parity_grad_and_merge() -> None:
    """Verify v7 LoRALinear: exact B0 state-dict key parity, 0.0 Step-0 delta, isolated LoRA grads, and exact merge."""
    lora_txt = (REPO_ROOT / "openwam/model/architectures/utils/lora.py").read_text(encoding="utf-8")
    assert "class LoRALinear(nn.Linear):" in lora_txt
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return

    from openwam.model.architectures.utils.lora import (
        LoRALinear,
        inject_lora,
        is_lora_param_key,
        merge_lora_weights,
        unfreeze_lora_params,
    )

    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q = nn.Linear(32, 32)
            self.self_attn.k = nn.Linear(32, 32)
            self.self_attn.v = nn.Linear(32, 32)
            self.self_attn.o = nn.Linear(32, 32)
            self.mlp = nn.Linear(32, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp(self.self_attn.o(self.self_attn.q(x) + self.self_attn.k(x) + self.self_attn.v(x)))

    torch.manual_seed(7)
    base_model = _ToyBlock()
    base_sd = {k: v.clone() for k, v in base_model.state_dict().items()}
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        y_base = base_model(x)

    lora_model = _ToyBlock()
    n_wrapped = inject_lora(lora_model, rank=4, alpha=8.0)
    assert n_wrapped == 4
    assert isinstance(lora_model.self_attn.q, LoRALinear)
    assert not isinstance(lora_model.mlp, LoRALinear)

    # Exact B0 key parity: loading base_sd leaves ONLY *.lora_{A,B}.weight missing and zero unexpected
    missing, unexpected = lora_model.load_state_dict(base_sd, strict=False)
    assert not unexpected
    assert len(missing) == 8 and all(is_lora_param_key(k) for k in missing)

    # Step 0 must be bit-identical to base model
    with torch.no_grad():
        y_step0 = lora_model(x)
    assert torch.allclose(y_base, y_step0, atol=0.0, rtol=0.0)

    # Freeze all then unfreeze_lora_params -> ONLY lora_A/lora_B receive grads
    lora_model.requires_grad_(False)
    assert unfreeze_lora_params(lora_model) == 8
    y_tr = lora_model(x)
    y_tr.pow(2).mean().backward()
    for name, p in lora_model.named_parameters():
        if is_lora_param_key(name):
            assert p.requires_grad
            if name.endswith(".lora_B.weight"):
                assert p.grad is not None and float(p.grad.abs().sum()) > 0.0
        else:
            assert not p.requires_grad and p.grad is None

    # After non-zero LoRA update, merge_lora_weights must match unmerged forward identically
    with torch.no_grad():
        lora_model.self_attn.q.lora_B.weight.fill_(0.05)
        y_unmerged = lora_model(x)
        assert merge_lora_weights(lora_model) == 4
        y_merged = lora_model(x)
    assert torch.allclose(y_unmerged, y_merged, atol=1e-5, rtol=1e-5)


def test_v7_direct_video_repa_and_rich_dr() -> None:
    """Verify v7 direct_video_repa taps VideoDiT first-frame states with 0 aux tokens, and rich_dr preserves clean frames."""
    try:
        import random
        from PIL import Image
    except ImportError:
        return

    from openwam.dataloader.transforms.video import apply_asymmetric_ood_student_aug

    clean = [Image.new("RGB", (64, 48), (110, 90, 170)) for _ in range(3)]
    clean_bytes = [im.tobytes() for im in clean]
    aug = apply_asymmetric_ood_student_aug(clean, rich_dr=True, blur_prob=0.0, rng=random.Random(123))
    assert [im.tobytes() for im in clean] == clean_bytes
    assert len(aug) == 3 and all(im.size == (64, 48) and im.mode == "RGB" for im in aug)
    assert aug[0].tobytes() != clean_bytes[0]

    try:
        import torch
    except ImportError:
        return

    from tests.test_depth_group_runtime import _make_driver, _make_joint_states

    torch.manual_seed(23)
    driver, vb, ab = _make_driver(num_layers=4, dim=32)
    driver.attention_mask_mode = "mutual"
    vstate, astate = _make_joint_states(vb, ab, frames=2, num_query=0)
    v_in = vstate.hidden_states.detach().clone().requires_grad_(True)
    vstate.hidden_states = v_in
    tokens_per_frame = vstate.grid_height * vstate.grid_width
    collector: dict[int, torch.Tensor] = {}
    v_out, a_out = driver.run_joint_loop(
        vstate,
        astate,
        depth_group=None,
        repa_readout_layers=frozenset({1, 3}),
        repa_collector=collector,
    )
    assert sorted(collector.keys()) == [1, 3]
    assert all(tuple(t.shape) == (vstate.hidden_states.shape[0], tokens_per_frame, 32) for t in collector.values())
    assert v_out.hidden_states.shape[1] == 2 * tokens_per_frame  # zero aux tokens!
    loss = sum(t.pow(2).mean() for t in collector.values()) + a_out.payload.x_action.pow(2).mean()
    loss.backward()
    assert v_in.grad is not None and float(v_in.grad[:, :tokens_per_frame, :].abs().sum()) > 0.0


def test_v8_b0_anchor_disable_lora_and_no_occlusion_dr() -> None:
    """Verify v8 disable_lora context manager, clutter_prob=0.0 no-occlusion DR, and spec fields."""
    from openwam.model.architectures.dual_system.gemo_group import gemo_group_spec_from_config

    spec = gemo_group_spec_from_config(
        {
            "gemo_group": {
                "enable": True,
                "direct_video_repa": True,
                "grid_hw": [12, 10],
                "student_ood_rich_dr": True,
                "student_ood_clutter_prob": 0.0,
                "b0_anchor_action_weight": 1.0,
                "b0_anchor_video_weight": 0.05,
            }
        }
    )
    assert spec is not None
    assert spec.student_ood_clutter_prob == 0.0
    assert spec.b0_anchor_action_weight == 1.0
    assert spec.b0_anchor_video_weight == 0.05

    base_txt = (REPO_ROOT / "openwam/model/architectures/base.py").read_text(encoding="utf-8")
    assert "_b0_anchor_clean_input_latents" in base_txt
    assert "loss_b0_anchor_act" in base_txt and "loss_b0_anchor_vid" in base_txt

    try:
        import random
        import numpy as np
        from PIL import Image
        import torch
        import torch.nn as nn
    except ImportError:
        return

    from openwam.dataloader.transforms.video import apply_asymmetric_ood_student_aug
    from openwam.model.architectures.utils.lora import disable_lora, inject_lora

    # 1. clutter_prob=0.0 guarantees uniform image stays spatially smooth (no opaque patches)
    clean = [Image.new("RGB", (64, 48), (120, 120, 120)) for _ in range(2)]
    aug = apply_asymmetric_ood_student_aug(
        clean,
        rich_dr=True,
        blur_prob=0.0,
        clutter_prob=0.0,
        rng=random.Random(99),
    )
    arr = np.asarray(aug[0], dtype=np.float32)
    # With no opaque rectangles, max adjacent pixel jump is tiny (only smooth gradient + mild sensor noise)
    dx = np.abs(np.diff(arr, axis=1)).mean()
    assert dx < 12.0, f"Unexpected sharp clutter edges with clutter_prob=0.0: mean dx={dx}"

    # 2. disable_lora bypasses active LoRA weights identically to base linear and restores state cleanly
    torch.manual_seed(31)
    lin = nn.Linear(16, 16)
    x = torch.randn(2, 16)
    with torch.no_grad():
        y_base = lin(x)
    wrap = nn.Sequential(lin)
    assert inject_lora(wrap, target_suffixes=("0",), rank=4, alpha=4.0) == 1
    with torch.no_grad():
        wrap[0].lora_B.weight.fill_(0.25)
        y_lora = wrap(x)
        assert not torch.allclose(y_lora, y_base, atol=1e-4)
        with disable_lora(wrap):
            y_disabled = wrap(x)
        assert torch.allclose(y_disabled, y_base, atol=0.0, rtol=0.0)
        y_restored = wrap(x)
        assert torch.allclose(y_restored, y_lora, atol=0.0, rtol=0.0)


def test_v9_late_layer_lora_and_blur_free_spec() -> None:
    """Verify v9 min_layer_idx freezes early blocks 0..min-1 and parses student_ood_blur_prob."""
    from openwam.model.architectures.dual_system.gemo_group import gemo_group_spec_from_config
    from openwam.model.architectures.utils.lora import lora_spec_from_config

    lspec = lora_spec_from_config({"lora": {"enable": True, "rank": 16, "alpha": 16.0, "video_min_layer": 14}})
    assert lspec is not None and lspec.video_min_layer == 14 and lspec.action_min_layer == 0

    gspec = gemo_group_spec_from_config(
        {"gemo_group": {"enable": True, "direct_video_repa": True, "grid_hw": [12, 10], "student_ood_blur_prob": 0.0}}
    )
    assert gspec is not None and gspec.student_ood_blur_prob == 0.0

    try:
        import torch.nn as nn
    except ImportError:
        return

    from openwam.model.architectures.utils.lora import LoRALinear, inject_lora

    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q = nn.Linear(8, 8)
            self.self_attn.k = nn.Linear(8, 8)

    class _MiniTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_MiniBlock() for _ in range(4)])

    trunk = _MiniTrunk()
    n_wrapped = inject_lora(trunk, target_suffixes=("self_attn.q", "self_attn.k"), rank=4, alpha=4.0, min_layer_idx=2)
    assert n_wrapped == 4  # Only blocks 2 and 3 (2 layers x 2 linears)
    assert not isinstance(trunk.blocks[0].self_attn.q, LoRALinear)
    assert not isinstance(trunk.blocks[1].self_attn.k, LoRALinear)
    assert isinstance(trunk.blocks[2].self_attn.q, LoRALinear)
    assert isinstance(trunk.blocks[3].self_attn.k, LoRALinear)
