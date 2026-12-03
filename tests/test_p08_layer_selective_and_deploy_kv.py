"""Tests for WU-5: Deploy Engine P07 aux_kv_prefill, P08 aux_injection_start_layer & LIBERO active_views skipping."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deploy_yaml_and_server_expose_aux_kv_prefill() -> None:
    yaml_txt = (REPO_ROOT / "configs/deploy.yaml").read_text(encoding="utf-8")
    srv_txt = (REPO_ROOT / "openwam/deploy/server.py").read_text(encoding="utf-8")
    eng_txt = (REPO_ROOT / "openwam/deploy/engine.py").read_text(encoding="utf-8")
    assert "aux_kv_prefill: false" in yaml_txt
    assert "--aux-kv-prefill" in srv_txt
    assert "use_aux_kv_prefill" in eng_txt


def test_torch_p08_layer_selective_deploy_engine_and_active_views_skip_if_available() -> None:
    try:
        import numpy as np
        import torch
        from omegaconf import OmegaConf
    except ImportError:
        return

    from openwam.deploy.denoise_schedule import make_schedule
    from openwam.deploy.engine import JointInferenceEngine
    from openwam.deploy.server import _build_argparser, resolve_deploy_args
    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from openwam.model.video_backbone.da3_teacher_port import DA3TeacherPort
    from openwam.model.video_backbone.flow_teacher_port import FlowTeacherPort
    from openwam.model.video_backbone.multiview_canvas import LCanvasLayout, slot_index_map
    from tests.test_depth_group_first_frame import _RecordingBackbone, _inputs
    from tests.test_depth_group_runtime import _StubDit

    # 1. Server CLI flag --aux-kv-prefill true wires cleanly into cfg.optimization.aux_kv_prefill
    parser = _build_argparser()
    args = parser.parse_args(["--ckpt-dir", "/tmp/dummy", "--aux-kv-prefill", "true"])
    cfg_cli, _ = resolve_deploy_args(args)
    assert bool(OmegaConf.select(cfg_cli, "optimization.aux_kv_prefill")) is True

    # 2. P08 aux_injection_start_layer + P07 KV-Prefill exactness + JointInferenceEngine forwarding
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
    p08_all_skip = {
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
            "aux_injection_start_layer": 4,  # skips aux at ALL 4 layers -> must match B0 bit-for-bit!
        },
    }
    p08_mid = {
        **base_cfg,
        "gemo_group": {
            **p08_all_skip["gemo_group"],
            "aux_injection_start_layer": 2,  # layers 0..1 skip aux; layers 2..3 inject aux
        },
    }

    torch.manual_seed(0)
    arch_b0 = _MiniArch(cfg=base_cfg)
    arch_skip = _MiniArch(cfg=p08_all_skip)
    arch_mid = _MiniArch(cfg=p08_mid)
    arch_skip.load_state_dict(arch_b0.state_dict(), strict=False)
    arch_mid.load_state_dict(arch_b0.state_dict(), strict=False)
    for m in (arch_b0, arch_skip, arch_mid):
        m.set_dtype_device(torch.float32, torch.device("cpu"))
        m.init_training_schedulers(1000)
        m.eval()

    inp = _inputs(frames=1)
    inp["latents"] = inp["input_latents"].clone()
    inp["timestep"] = torch.tensor([0.0])
    na, ta = torch.randn(1, 5, 7), torch.tensor([500.0])
    with torch.no_grad():
        _, a_b0 = arch_b0(na, ta, **inp)
        _, a_skip = arch_skip(na, ta, **inp)
    assert float((a_b0 - a_skip).abs().max().item()) < 1e-6

    # Verify P08 (start_layer=2) + P07 KV-Prefill exactness through JointInferenceEngine!
    deploy_cfg_full = OmegaConf.create(
        {
            "inference": {"denoise_steps": 4, "denoise_mode": "sync", "num_frames": 6, "video_num_frames": 3, "height": 64, "width": 64},
            "optimization": {"decode_video": False, "aux_kv_prefill": False, "dit_cache": {"enabled": False}},
        }
    )
    deploy_cfg_kv = OmegaConf.create(
        {
            "inference": {"denoise_steps": 4, "denoise_mode": "sync", "num_frames": 6, "video_num_frames": 3, "height": 64, "width": 64},
            "optimization": {"decode_video": False, "aux_kv_prefill": True, "dit_cache": {"enabled": False}},
        }
    )
    eng_full = JointInferenceEngine(cfg=deploy_cfg_full, architecture=arch_mid)
    eng_kv = JointInferenceEngine(cfg=deploy_cfg_kv, architecture=arch_mid)
    out_full = eng_full.generate({"prompt": "pick cube", "seed": 42})
    out_kv = eng_kv.generate({"prompt": "pick cube", "seed": 42})
    assert float(np.max(np.abs(out_full["actions"] - out_kv["actions"]))) < 1e-5

    # 3. LIBERO-Plus active_views=("head", "left") skips right-wrist frozen teacher call completely!
    da3_calls = []
    da3_port = DA3TeacherPort.__new__(DA3TeacherPort)
    torch.nn.Module.__init__(da3_port)
    da3_port.grid_h, da3_port.grid_w = 24, 20
    da3_port.num_views = 1
    da3_port.grid_size = 36
    da3_port.feature_dim = 8
    da3_port.per_view_canvas = True
    da3_port.active_views = ("head", "left")
    da3_port.teacher = lambda crop: (da3_calls.append(tuple(crop.shape)), [torch.ones(crop.shape[0], 36 * 36, 8)])[1]
    da3_out = da3_port(torch.rand(1, 1, 3, 384, 320))
    assert len(da3_calls) == 2, f"Expected 2 teacher calls (head, left), got {len(da3_calls)}"
    idx_map = slot_index_map(LCanvasLayout(active_views=("head", "left")))
    assert float(da3_out[0][0, idx_map["right"]].abs().sum().item()) == 0.0
    assert float(da3_out[0][0, idx_map["head"]].abs().mean().item()) > 0.9

    flow_calls = []
    flow_port = FlowTeacherPort.__new__(FlowTeacherPort)
    torch.nn.Module.__init__(flow_port)
    flow_port.grid_h, flow_port.grid_w = 24, 20
    flow_port.num_query_tokens = 480
    flow_port.per_view_canvas = True
    flow_port.active_views = ("head", "left")

    def _stub_ct(v_vid, queries):
        flow_calls.append(tuple(v_vid.shape))
        b, t = v_vid.shape[0], v_vid.shape[1]
        n = queries.shape[1]
        return torch.ones(b, t, n, 2), torch.ones(b, t, n, dtype=torch.bool)

    flow_port.model = _stub_ct
    tracks, vis = flow_port(torch.rand(1, 5, 3, 384, 320))
    assert len(flow_calls) == 2
    assert bool(vis[0, :, idx_map["right"]].any()) is False
    assert bool(vis[0, :, idx_map["head"]].all()) is True
