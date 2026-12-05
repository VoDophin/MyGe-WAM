"""Tests for WU-6: Causal Probe under P07 KV-Prefill, P07 Batched Best-of-K (72x trunk), & Step-0 Calibrator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_direct(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(REPO_ROOT / rel))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_p07_batched_best_of_4_achieves_72x_trunk_reduction_and_medoid_rejects_outlier() -> None:
    ver = _load_direct("_wu6_aux_verifier", "openwam/model/architectures/dual_system/aux_verifier.py")
    budgets = ver.compute_best_of_k_trunk_budgets(num_candidates=4, tokens_per_frame=120, num_video_frames=9, aux_tokens=480, denoise_steps=10)
    assert budgets["B0_BestOfK"]["trunk_tokens_total"] == 43200
    assert budgets["GeMo_P07_Batched_KVPrefill_BestOfK"]["trunk_tokens_total"] == 600
    assert budgets["GeMo_P07_Batched_KVPrefill_BestOfK"]["trunk_reduction_vs_b0"] == 72.0

    # 3 tightly clustered trajectories + 1 wild outlier at index 2
    scores = ver.score_action_medoid_consistency_pure(
        [
            [1.0, 1.0, 1.0],
            [1.05, 0.98, 1.02],
            [9.5, -8.0, 7.0],  # outlier hallucination!
            [0.97, 1.03, 0.99],
        ]
    )
    assert scores[2] < min(scores[0], scores[1], scores[3]) * 0.1


def test_torch_probe_p07_batched_bestofk_and_step0_calibrator_if_available() -> None:
    try:
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.aux_probe import (
        AuxAttentionRecorder,
        AuxInterventionContext,
        AuxInterventionSpec,
        compute_action_divergence,
    )
    from openwam.model.architectures.dual_system.flow_group import build_flow_targets
    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from openwam.model.video_backbone.flow_teacher_port import build_grid_queries
    from scripts.calibrate_aux_loss_scale import compute_recommended_loss_scale, measure_step0_trunk_grad_norms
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

        def pre_attn_at_layer(self, layer_id, state):
            # Mirror real WanVideoBackbone: project hidden_states through trunk weights so trunk params get grad!
            h = self._dit(state.hidden_states)
            return h, h, h, {"residual": state.hidden_states}

    class _MiniArch(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _DetBackbone(dim=64, num_layers=4, num_heads=4)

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
            "grid_hw": [24, 20],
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
    arch = _MiniArch(cfg=cfg)
    arch.set_dtype_device(torch.float32, torch.device("cpu"))
    arch.init_training_schedulers(1000)
    arch.eval()

    inp = _inputs(frames=3)
    inp["latents"] = inp["input_latents"].clone()
    inp["timestep"] = torch.tensor([0.0])

    # 1. AuxAttentionRecorder works under BOTH full MoT AND P07 KV-Prefill!
    na = torch.randn(1, 5, 7)
    ta = torch.tensor([500.0])
    s_vf = int(arch.video_backbone.prepare(**{**inp, "latents": inp["latents"][:, :, :1]}).hidden_states.shape[1])

    rec_full = AuxAttentionRecorder(arch.mot_driver, s_video_first=s_vf, s_video_future=0, s_aux=480, s_action=5)
    with rec_full, torch.no_grad():
        _, clean_act = arch(na, ta, **inp)
    assert len(rec_full.records) == 4
    assert all(0.0 < r.action_to_aux < 1.0 for r in rec_full.records)

    kv_cache = arch.prefill_aux_kv(**inp)
    rec_kv = AuxAttentionRecorder(arch.mot_driver, s_video_first=s_vf, s_video_future=0, s_aux=480, s_action=5)
    with rec_kv, torch.no_grad():
        cached_act = arch.forward_action_with_kv_cache(na, ta, kv_cache, context=inp.get("context"))
    assert len(rec_kv.records) == 4
    assert abs(rec_full.records[0].action_to_aux - rec_kv.records[0].action_to_aux) < 1e-5
    assert float((clean_act - cached_act).abs().max().item()) < 1e-5

    # 2. Causal intervention (zero) produces measurable divergence vs clean_act
    with AuxInterventionContext(arch, AuxInterventionSpec(mode="zero")), torch.no_grad():
        _, zero_act = arch(na, ta, **inp)
    div = compute_action_divergence(clean_act[0], zero_act[0])
    assert div["rmse"] > 0.0

    # 3. P07 Batched Best-of-4 (B=4 in one call) matches 4 serial calls to < 1e-5!
    na_batch = torch.randn(4, 5, 7)
    with torch.no_grad():
        pred_batched = arch.forward_action_with_kv_cache(na_batch, ta, kv_cache, context=inp.get("context"))
        pred_serial = torch.cat(
            [arch.forward_action_with_kv_cache(na_batch[i : i + 1], ta, kv_cache, context=inp.get("context")) for i in range(4)],
            dim=0,
        )
    assert pred_batched.shape == (4, 5, 7)
    assert float((pred_batched - pred_serial).abs().max().item()) < 1e-5

    # 4. Step-0 gradient calibrator works end-to-end on GeMo-WAM without crashing!
    base_q = build_grid_queries((24, 20), (384, 320), torch.device("cpu"), torch.float32)
    xy = base_q[0, :, 1:]
    tracks = torch.stack([xy + float(k) * torch.tensor((3.0, 2.0)) for k in range(9)], dim=0).unsqueeze(0)
    vis = torch.ones(1, 9, 480, dtype=torch.bool)
    depth_tgts = [torch.randn(1, 480, 16) for _ in range(2)]
    arch.ensure_gemo_group_teachers = lambda: ((lambda _px: depth_tgts), (lambda _fr: (tracks, vis)))  # type: ignore[method-assign]

    cal_batch = _inputs(frames=3)
    cal_batch["actions"] = torch.randn(1, 5, 7)
    cal_batch["depth_group_pixels"] = torch.rand(1, 1, 3, 384, 320) * 255.0
    cal_batch["flow_group_frames"] = torch.rand(1, 9, 3, 384, 320) * 255.0
    act_norms, aux_norms = measure_step0_trunk_grad_norms(
        arch,
        [cal_batch, cal_batch],
        loss_kwargs={"lambda_video": 0.0, "lambda_action": 1.0, "lambda_gemo": 0.1},
    )
    assert len(act_norms) == 2 and all(n > 0 for n in act_norms)
    assert len(aux_norms) == 2 and all(n > 0 for n in aux_norms)
    cal_rep = compute_recommended_loss_scale(act_norms, aux_norms, target_ratio=0.25)
    assert cal_rep["recommended_loss_scale"] > 0.0
