"""Tests for WU-7: Deploy Engine Batched Best-of-K (P04+P07) & Async Denoise Schedule KV-Prefill."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deploy_config_and_server_expose_best_of_k() -> None:
    yaml_txt = (REPO_ROOT / "configs/deploy.yaml").read_text(encoding="utf-8")
    srv_txt = (REPO_ROOT / "openwam/deploy/server.py").read_text(encoding="utf-8")
    eng_txt = (REPO_ROOT / "openwam/deploy/engine.py").read_text(encoding="utf-8")
    assert "best_of_k: 1" in yaml_txt
    assert "--best-of-k" in srv_txt
    assert "generate_best_of_k" in eng_txt


def test_torch_deploy_batched_bestofk_and_async_schedule_kv_prefill_if_available() -> None:
    try:
        import numpy as np
        import torch
        from omegaconf import OmegaConf
    except ImportError:
        return

    from openwam.deploy.engine import JointInferenceEngine
    from openwam.deploy.server import _build_argparser, resolve_deploy_args
    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from tests.test_depth_group_first_frame import _RecordingBackbone
    from tests.test_depth_group_runtime import _StubDit

    # 1. CLI --best-of-k 4 --aux-kv-prefill true parses cleanly
    parser = _build_argparser()
    args = parser.parse_args(["--ckpt-dir", "/tmp/dummy", "--best-of-k", "4", "--aux-kv-prefill", "true"])
    cfg_cli, _ = resolve_deploy_args(args)
    assert int(OmegaConf.select(cfg_cli, "optimization.best_of_k")) == 4
    assert bool(OmegaConf.select(cfg_cli, "optimization.aux_kv_prefill")) is True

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
    arch = _MiniArch(cfg=cfg)
    arch.set_dtype_device(torch.float32, torch.device("cpu"))
    arch.init_training_schedulers(1000)
    arch.eval()

    # 2. Batched Best-of-4 via JointInferenceEngine matches Serial Best-of-4 to < 1e-5!
    cfg_serial = OmegaConf.create(
        {
            "inference": {"denoise_steps": 4, "denoise_mode": "sync", "num_frames": 6, "video_num_frames": 3, "height": 64, "width": 64},
            "optimization": {"decode_video": False, "aux_kv_prefill": False, "best_of_k": 4, "dit_cache": {"enabled": False}},
        }
    )
    cfg_batched = OmegaConf.create(
        {
            "inference": {"denoise_steps": 4, "denoise_mode": "sync", "num_frames": 6, "video_num_frames": 3, "height": 64, "width": 64},
            "optimization": {"decode_video": False, "aux_kv_prefill": True, "best_of_k": 4, "dit_cache": {"enabled": False}},
        }
    )
    out_ser = JointInferenceEngine(cfg=cfg_serial, architecture=arch).generate({"prompt": "pick cube", "seed": 42})
    out_bat = JointInferenceEngine(cfg=cfg_batched, architecture=arch).generate({"prompt": "pick cube", "seed": 42})
    assert out_ser["best_of_k"]["batched_kv_prefill"] is False
    assert out_bat["best_of_k"]["batched_kv_prefill"] is True
    assert out_ser["best_of_k"]["best_idx"] == out_bat["best_of_k"]["best_idx"]
    assert float(np.max(np.abs(out_ser["actions"] - out_bat["actions"]))) < 1e-5

    # 3. Async denoise schedules (both video-lead and action-lead) match full-trunk to < 1e-5 under P07 KV-Prefill!
    for lead in ("video", "action"):
        inf_block = {
            "denoise_steps": 5,
            "denoise_mode": "async",
            "lead_modality": lead,
            "variance_shift_alpha": 2.0,
            "linear_offset": 0.2,
            "num_frames": 6,
            "video_num_frames": 3,
            "height": 64,
            "width": 64,
        }
        e_full = JointInferenceEngine(
            cfg=OmegaConf.create({"inference": inf_block, "optimization": {"decode_video": False, "aux_kv_prefill": False, "dit_cache": {"enabled": False}}}),
            architecture=arch,
        )
        e_kv = JointInferenceEngine(
            cfg=OmegaConf.create({"inference": inf_block, "optimization": {"decode_video": False, "aux_kv_prefill": True, "dit_cache": {"enabled": False}}}),
            architecture=arch,
        )
        r_full = e_full.generate({"prompt": "pick cube", "seed": 42})
        r_kv = e_kv.generate({"prompt": "pick cube", "seed": 42})
        err = float(np.max(np.abs(r_full["actions"] - r_kv["actions"])))
        assert err < 1e-5, f"Async schedule ({lead}) KV-prefill diverged: err={err}"


def test_offload_text_encoder_cli_and_encode_text_device_bridge():
    """Verify --offload-text-encoder CLI wiring, engine CPU offload, and wan encode_text bridge."""
    from types import SimpleNamespace

    import torch

    from openwam.deploy.engine import JointInferenceEngine
    from openwam.deploy.server import _build_argparser, resolve_deploy_args
    from openwam.model.video_backbone.wan.encode import encode_text

    parser = _build_argparser()
    args = parser.parse_args(["--ckpt-dir", "/tmp/fake", "--offload-text-encoder", "true"])
    cfg, _ = resolve_deploy_args(args)
    assert cfg.optimization.offload_text_encoder is True

    # Verify engine offloads text_encoder to CPU without error
    class _DummyTE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(32, 16)

        def forward(self, ids, mask):
            return self.emb(ids)

    te = _DummyTE()
    arch = SimpleNamespace(
        video_backbone=SimpleNamespace(text_encoder=te),
        apply_compile_optimizations=lambda *a, **k: None,
        generate=lambda **kw: {"actions": torch.zeros(1, 4, 8), "video": None},
    )
    eng = JointInferenceEngine(cfg=cfg, architecture=arch)
    assert eng._offload_text_encoder is True
    assert next(te.parameters()).device.type == "cpu"

    # Verify encode_text bridges te_device -> target device cleanly
    def _tok(prompts, **kw):
        ids = torch.tensor([[1, 2, 3, 0, 0]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.long)
        return ids, mask

    ctx, seq_lens = encode_text(["pick up bottle"], tokenizer=_tok, text_encoder=te, device=torch.device("cpu"))
    assert ctx.shape == (1, 5, 16)
    assert int(seq_lens.item()) == 3
    assert float(ctx[0, 3:].abs().sum().item()) == 0.0
