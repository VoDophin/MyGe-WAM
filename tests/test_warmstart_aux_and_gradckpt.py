"""Regression tests for W10-1 (B0->Aux warm-start) & W10-2 (Gradient Checkpointing)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ckpt_loader_enables_warmstart_missing_aux_keys_only_on_finetune() -> None:
    base_txt = (REPO_ROOT / "openwam/model/architectures/base.py").read_text(encoding="utf-8")
    loader_txt = (REPO_ROOT / "openwam/train/utils/ckpt_model_loader.py").read_text(encoding="utf-8")
    deploy_txt = (REPO_ROOT / "openwam/deploy/model_loader.py").read_text(encoding="utf-8")

    assert "allow_missing_aux_stream: bool = False" in base_txt
    assert "allow_missing_aux_stream=(override_cfg is not None)" in loader_txt
    # Deploy loader must NEVER bypass strict aux-key checks!
    assert "allow_missing_aux_stream" not in deploy_txt


def test_torch_warmstart_from_b0_and_grad_checkpointing_if_available(tmp_path: Path) -> None:
    try:
        import pytest
        import torch
        from safetensors.torch import save_file
    except ImportError:
        return

    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from tests.test_depth_group_first_frame import _RecordingBackbone

    class _ArchWithBackbone(DualSystemSelfAttnArchitecture):
        def _init_video_backbone(self, _cfg):
            self.video_backbone = _RecordingBackbone(dim=64, num_layers=4, num_heads=4)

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
    b0 = _ArchWithBackbone(cfg=base_cfg)
    ckpt_file = tmp_path / "checkpoint_step_30000.safetensors"
    save_file(b0.state_dict(), str(ckpt_file))

    # Build GeMo-WAM with zero-init per-view gate + 3D spatial RoPE
    gemo_cfg = dict(
        base_cfg,
        gemo_group={
            "enable": True,
            "grid_hw": [24, 20],
            "dim": 64,
            "teacher_dim": 16,
            "readout_layers": [1, 3],
            "timestep_mode": "inherit",
            "rope_mode": "spatial_3d",
            "aux_gate_mode": "per_view",
            "aux_gate_init_alpha": 0.0,
        },
    )
    gemo = _ArchWithBackbone(cfg=gemo_cfg)

    # 1. Strict deploy load MUST still reject missing gemo_group_stream keys!
    with pytest.raises(RuntimeError, match="Strict load failed"):
        gemo.load_checkpoint(str(ckpt_file), strict=True, allow_missing_aux_stream=False)

    # 2. Finetune warm-start (allow_missing_aux_stream=True) MUST succeed and copy B0 weights exactly!
    gemo.load_checkpoint(str(ckpt_file), strict=True, allow_missing_aux_stream=True)
    for k, v in b0.action_backbone.state_dict().items():
        torch.testing.assert_close(gemo.action_backbone.state_dict()[k], v)

    # 3. Activation checkpointing (use_gradient_checkpointing=True) on lv1 multi-frame + spatial_3d RoPE + aux_gate
    gemo.train()
    gemo._device = torch.device("cpu")
    gemo._dtype = torch.float32
    _, act_pred = gemo(
        torch.randn(1, 5, 7, requires_grad=True),
        torch.zeros(1),
        latents=torch.randn(1, 16, 3, 3, 2),
        timestep=torch.full((1,), 0.4),
        context=torch.randn(1, 4, 64),
        use_gradient_checkpointing=True,
    )
    preds = gemo.gemo_group_predictions
    assert preds is not None
    loss = act_pred.pow(2).mean() + preds["depth"][-1].pow(2).mean() + preds["flow"][-1].pow(2).mean()
    loss.backward()
    assert gemo.gemo_group_stream.aux_gate.alpha.grad is not None
    assert gemo.gemo_group_stream.depth_readout.heads[-1].weight.grad.abs().sum() > 0
    assert gemo.gemo_group_stream.flow_readout.heads[-1].weight.grad.abs().sum() > 0


def test_build_training_pipeline_components_warmstart_fastpath(monkeypatch, tmp_path):
    """Verify build_training_pipeline uses config components directly when finetune_ckpt_path is set."""
    from omegaconf import OmegaConf

    from openwam.model.video_backbone.wan import loader as wan_loader
    from openwam.model.video_backbone.wan import pipeline_builder

    ckpt_dir = tmp_path / "B0"
    ckpt_dir.mkdir()
    ckpt_file = ckpt_dir / "checkpoint_step_14000.safetensors"
    ckpt_file.write_bytes(b"stub")

    captured = {}

    def _fake_build_holder(components, *, tokenizer=None, device="cpu", ckpt_dir=None, model_path=None, skip_native_vae=False):
        captured["components"] = components
        captured["tokenizer"] = tokenizer
        captured["device"] = device
        captured["ckpt_dir"] = ckpt_dir
        return wan_loader.new_components(device=device)

    monkeypatch.setattr(wan_loader, "build_holder_from_components", _fake_build_holder)

    cfg = OmegaConf.create(
        {
            "training": {
                "initialize_model_on_cpu": True,
                "use_gradient_checkpointing": False,
                "finetune_ckpt_path": str(ckpt_file),
            },
            "model": {
                "video_backbone": {
                    "name": "wan22_ti2v_5b",
                    "model_path": str(tmp_path),
                    "components": [{"attr": "dit", "model_class": "fake.WanModel", "extra_kwargs": {}}],
                    "tokenizer": {"class": "fake.Tok", "subdir": "tokenizer/google/umt5-xxl"},
                }
            },
        }
    )

    pipe = pipeline_builder.build_training_pipeline(cfg)
    assert pipe is not None
    assert captured["device"] == "cpu"
    assert captured["ckpt_dir"] == str(ckpt_dir)
    assert captured["components"][0]["attr"] == "dit"
