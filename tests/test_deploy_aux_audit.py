"""Regression tests for W7-3 deploy & multi-GPU audit findings."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_probe_and_best_of_k_use_canonical_make_schedule() -> None:
    for rel in ("scripts/probe_aux_reliance.py", "scripts/eval_best_of_k.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "openwam.model.schedules" not in text, f"Broken schedule import in {rel}"
        assert "from openwam.deploy.denoise_schedule import make_schedule" in text


def test_base_set_dtype_device_covers_all_five_aux_streams() -> None:
    text = (REPO_ROOT / "openwam/model/architectures/base.py").read_text(encoding="utf-8")
    for stream_name in (
        "depth_group_stream",
        "flow_group_stream",
        "dino_group_stream",
        "gemo_group_stream",
        "vjepa_group_stream",
    ):
        assert f'"{stream_name}"' in text, f"{stream_name} missing from set_dtype_device!"


def test_colab_notebook_is_valid_nbformat_json() -> None:
    nb_path = REPO_ROOT / "research/notebooks/myge_wam_gate1_colab.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 4
    all_src = "\n".join("".join(c["source"]) for c in data["cells"])
    assert "VoDophin/MyGe-WAM" in all_src
    assert "test_gemo_group.py" in all_src
    assert "test_vjepa_group.py" in all_src
    assert "test_repr_gate.py" in all_src


def test_torch_vjepa_and_aux_gate_end_to_end_if_available() -> None:
    try:
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from tests.test_depth_group_first_frame import _RecordingBackbone, _inputs

    class _ArchWithBackbone(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _RecordingBackbone(dim=64, num_layers=4, num_heads=4)

    # 1. Verify aux_gate_mode="per_view" wires cleanly & starts at exact zero output
    cfg_gate = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": 7,
        "bridge_interval": 1,
        "dim": 64,
        "ffn_dim": 256,
        "num_heads": 4,
        "text_dim": 64,
        "depth_group": {
            "enable": True,
            "grid_hw": [24, 20],
            "dim": 64,
            "teacher_dim": 16,
            "readout_layers": [1, 3],
            "aux_gate_mode": "per_view",
            "aux_gate_init_alpha": 0.0,
        },
    }
    arch_g = _ArchWithBackbone(cfg=cfg_gate)
    assert arch_g.depth_group_stream is not None
    assert arch_g.depth_group_stream.aux_gate is not None
    arch_g.set_dtype_device(torch.float32, torch.device("cpu"))
    toks = arch_g.depth_group_stream.build_tokens(1, torch.device("cpu"), torch.float32)
    assert torch.equal(toks, torch.zeros_like(toks))

    # 2. Verify vjepa_group end-to-end compute_loss + set_dtype_device
    cfg_vj = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": 7,
        "bridge_interval": 1,
        "dim": 64,
        "ffn_dim": 256,
        "num_heads": 4,
        "text_dim": 64,
        "vjepa_group": {
            "enable": True,
            "grid_hw": [24, 20],
            "canvas_hw": [384, 320],
            "dim": 64,
            "teacher_dim": 16,
            "readout_layers": [1, 3],
        },
    }
    arch_v = _ArchWithBackbone(cfg=cfg_vj)
    arch_v.set_dtype_device(torch.float32, torch.device("cpu"))
    arch_v.init_training_schedulers(1000)

    class _StubVjepa:
        def __call__(self, frames):
            return torch.randn(frames.shape[0], 16, 3, 24, 20) * 30.0

    arch_v.ensure_vjepa_group_teacher = lambda: _StubVjepa()  # type: ignore[method-assign]
    inp = _inputs(frames=3)
    inp["vjepa_group_frames"] = torch.rand(1, 9, 3, 384, 320) * 255.0
    out = arch_v.compute_loss(
        actions=torch.randn(1, 5, 7),
        lambda_video=0.0,
        lambda_action=1.0,
        lambda_vjepa=0.1,
        **inp,
    )
    assert "loss_vjepa" in out and torch.isfinite(out["loss_vjepa"])
    assert "vjepa_ln_collapse_ratio" in out

    # 3. Verify apply_compile_optimizations skips MoT compile cleanly for aux streams (no per-step warning spam)
    arch_v.apply_compile_optimizations({"enabled": True, "self_attn": {"enabled": True}})
    assert arch_v._compiled_mot_run_joint_loop is None


def test_joint_self_attn_skips_mot_compile_for_aux_streams_source_check() -> None:
    text = (REPO_ROOT / "openwam/model/architectures/dual_system/joint_self_attn.py").read_text(encoding="utf-8")
    assert "skipping MoT joint-loop torch.compile" in text
    assert "self._compiled_mot_run_joint_loop = None" in text
