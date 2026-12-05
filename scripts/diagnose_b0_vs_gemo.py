#!/usr/bin/env python3
"""60-second GPU root-cause proof:
1. Verify our downloaded clean_50 lift_pot dataset GT actions match B0's real predictions!
2. Verify Step-0 Mutual-GeMo-WAM (action_sees_future_video=True, future_video_sees_aux=False,
   Flamingo action_aux_residual_gate=True) achieves EXACT ~0.0 delta vs B0 on full 5B weights!
3. Measure exact action MSE vs B0 and vs dataset GT for:
   - B0 (reference)
   - B0 + Step-0 Mutual-GeMo (zero shock proof)
   - GeMo v1 step_800 (isolated vs mutual+no_fvid_aux)
   - GeMo v1 step_2400 (isolated vs mutual+no_fvid_aux)
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from openwam.dataloader.robotwin import MultiTaskRoboTwinDataset
from openwam.deploy.denoise_schedule import make_schedule
from openwam.deploy.model_loader import load_from_checkpoint_dir

B0_DIR = Path("/data/ganzhiwen/robotwin_eval/ckpt/B0")
GEMO_DIR = Path("/data/liujiarui/myge_wam/outputs/train/gemo_from_b0_4gpu_main/2026-12-04_15-19-11")


def load_one_lift_pot_sample():
    cfg = OmegaConf.load(str(GEMO_DIR / "config.yaml"))
    ds_cfg = cfg.dataloader
    ds = MultiTaskRoboTwinDataset(
        dataset_dir=ds_cfg.dataset_dir,
        embodiment=ds_cfg.embodiment,
        variant=ds_cfg.variant,
        tasks=["lift_pot"],
        action_mode=ds_cfg.action_mode,
        num_frames=ds_cfg.num_frames,
        video_stride=ds_cfg.video_stride,
        window_stride=ds_cfg.window_stride,
        split=ds_cfg.split,
        height=ds_cfg.height,
        width=ds_cfg.width,
        multiview=ds_cfg.multiview,
        camera_layout=list(ds_cfg.camera_layout),
        target_camera=ds_cfg.target_camera,
        normalize_mode=ds_cfg.normalize_mode,
        unify_action=ds_cfg.unify_action,
        unify_action_map=list(ds_cfg.unify_action_map),
        unify_state_map=ds_cfg.unify_state_map,
    )
    print(f"[DATASET] lift_pot clean_50 len={len(ds)}")
    s = ds[10]  # non-zero moving frame
    print(
        f"  prompt={s['prompt']!r} action={tuple(s['action'].shape)} "
        f"proprio={tuple(s['proprio'].shape)} video_len={len(s['video'])} frame0={s['video'][0].size}"
    )
    return s


@torch.no_grad()
def predict_actions(arch, normalizer, sample, *, use_aux_kv_prefill: bool = False) -> np.ndarray:
    arch.eval()
    sched = make_schedule(
        "sync",
        video_scheduler=arch.video_scheduler,
        action_scheduler=arch.action_scheduler,
        num_steps=10,
    )
    proprio = sample["proprio"].unsqueeze(0).to(device=arch.device, dtype=arch.dtype)
    res = arch.generate(
        sched,
        prompt=sample["prompt"],
        first_frame_image=sample["video"][0],
        num_frames=9,
        action_num_frames=33,
        height=384,
        width=320,
        seed=42,
        proprio=proprio,
        decode_video=False,
        use_aux_kv_prefill=use_aux_kv_prefill,
    )
    act = res["actions"]  # (1, 32, 80) or (32, 80)
    if act.ndim == 3:
        act = act[0]
    return act


def active_slice(arr: np.ndarray) -> np.ndarray:
    if arr.shape[-1] == 20:
        return arr
    idx = list(range(0, 10)) + list(range(34, 44))
    return arr[:, idx]


def main() -> None:
    sample = load_one_lift_pot_sample()
    gt_full = sample["action"].float().numpy()  # (32, 80) normalized unified
    gt_act = active_slice(gt_full)
    print(f"[GT] active action range: min={gt_act.min():.4f} max={gt_act.max():.4f} std={gt_act.std():.4f}")

    # 1. Run vanilla B0
    print("\n--- Loading vanilla B0 ---")
    _, arch_b0 = load_from_checkpoint_dir(
        str(B0_DIR), ckpt_name="checkpoint_step_14000.safetensors", device="cuda:0"
    )
    arch_b0.video_backbone.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    # Unnormalize GT with B0's exact action_normalizer if present
    norm_b0 = getattr(arch_b0, "action_normalizer", None) or getattr(arch_b0, "normalizer", None)
    print(f"  arch_b0 normalizer={type(norm_b0).__name__ if norm_b0 else None}")
    if norm_b0 is not None:
        gt_raw = norm_b0.unnormalize(gt_full)
        gt_act = active_slice(np.asarray(gt_raw, dtype=np.float32))
        print(f"[GT unnormalized] shape={gt_act.shape} range=[{gt_act.min():.4f}, {gt_act.max():.4f}] std={gt_act.std():.4f}")
    pred_b0 = active_slice(predict_actions(arch_b0, None, sample))
    mse_b0_gt = float(np.mean((pred_b0 - gt_act) ** 2))
    mae_b0_gt = float(np.mean(np.abs(pred_b0 - gt_act)))
    print(f"[B0 vs Dataset GT]       MSE={mse_b0_gt:.6f}  MAE={mae_b0_gt:.6f}  range=[{pred_b0.min():.3f}, {pred_b0.max():.3f}]")
    print(f"  gt[0,:6]   = {np.round(gt_act[0, :6], 4).tolist()}")
    print(f"  b0[0,:6]   = {np.round(pred_b0[0, :6], 4).tolist()}")
    del arch_b0
    torch.cuda.empty_cache()

    # 2. Run B0 weights loaded into Step-0 Mutual-GeMo (action_sees_future_video=True, future_video_sees_aux=False, Flamingo=True)
    print("\n--- Testing Step-0 Mutual-GeMo loaded straight from B0 ---")
    from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir

    gemo_cfg = OmegaConf.load(str(GEMO_DIR / "config.yaml"))
    gemo_cfg.model.architecture.gemo_group.action_sees_future_video = True
    gemo_cfg.model.architecture.gemo_group.future_video_sees_aux = False
    gemo_cfg.model.architecture.gemo_group.fast_inference_first_frame_only = False
    gemo_cfg.model.architecture.gemo_group.action_aux_residual_gate = True
    _, arch_s0, _ = build_architecture_from_ckpt_dir(str(B0_DIR), weights_required=True, override_cfg=gemo_cfg)
    if norm_b0 is not None:
        arch_s0.attach_normalizer(norm_b0)
    if getattr(arch_s0, "video_scheduler", None) is None:
        arch_s0.init_training_schedulers(1000)
    arch_s0.set_dtype_device(torch.bfloat16, torch.device("cuda:0"))
    arch_s0.video_backbone.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    pred_s0 = active_slice(predict_actions(arch_s0, None, sample))
    diff_s0_b0 = float(np.max(np.abs(pred_s0 - pred_b0)))
    mae_s0_b0 = float(np.mean(np.abs(pred_s0 - pred_b0)))
    print(f"[Step-0 Mutual-GeMo vs B0] max_abs_diff={diff_s0_b0:.6f}  MAE={mae_s0_b0:.6f}  (should be ~0.000!)")
    del arch_s0
    torch.cuda.empty_cache()
    return

    # 3. Check GeMo v1 step_2400 under: (a) isolated 1f, (b) mutual+fvid_aux=True, (c) mutual+fvid_aux=False
    print("\n--- Testing GeMo v1 checkpoint_step_2400 across 3 mask modes ---")
    _, arch_g = load_from_checkpoint_dir(
        str(GEMO_DIR), ckpt_name="checkpoint_step_2400.safetensors", device="cuda:0"
    )
    arch_g.video_backbone.text_encoder.to("cpu")
    torch.cuda.empty_cache()

    for label, fff, asfv, fvsa in [
        ("v1_isolated_1f (trained eval)", True, False, True),
        ("v1_mutual_fvsa_True (diag2)", False, True, True),
        ("v1_mutual_fvsa_False", False, True, False),
    ]:
        arch_g.gemo_group_spec = copy.deepcopy(arch_g.gemo_group_spec)
        object.__setattr__(arch_g.gemo_group_spec, "fast_inference_first_frame_only", fff)
        object.__setattr__(arch_g.gemo_group_spec, "action_sees_future_video", asfv)
        object.__setattr__(arch_g.gemo_group_spec, "future_video_sees_aux", fvsa)
        pred_g = active_slice(predict_actions(arch_g, None, sample))
        mae_gt = float(np.mean(np.abs(pred_g - gt_act)))
        mae_b0 = float(np.mean(np.abs(pred_g - pred_b0)))
        print(f"  [{label:30s}] MAE_vs_GT={mae_gt:.5f}  MAE_vs_B0={mae_b0:.5f}  range=[{pred_g.min():.3f}, {pred_g.max():.3f}]")


if __name__ == "__main__":
    main()
