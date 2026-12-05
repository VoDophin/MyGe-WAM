#!/usr/bin/env python3
"""Step-0 trunk gradient-norm calibrator for auxiliary representation arms.

Problem
-------
``depth_group`` (DA3 cos+LN-MSE), ``flow_group`` (CoTracker3 motion-weighted L1),
and ``dino_group`` (DINOv3 cos+LN-MSE+VICReg) have very different raw loss scales
and gradient magnitudes on the shared Wan2.2 DiT trunk. Leaving ``loss_scale=1.0``
across all three means ``lambda_aux=0.1`` applies unequal supervision strength to
the shared trunk, confounding cross-representation comparisons.

What this script does
---------------------
Given a Hydra training config (identical to ``scripts/train.py``) and ``N`` real
dataloader batches at step 0 (before any optimizer step), it measures:

    g_action = || d(lambda_action * loss_action) / d(theta_trunk) ||_2
    g_aux    = || d(lambda_aux    * loss_aux)    / d(theta_trunk) ||_2

and computes the recommended ``loss_scale`` so that:
- ``g_aux / g_action`` matches a chosen target ratio (default: ``0.25``), OR
- ``g_aux`` matches a measured reference trunk grad norm from the Depth (LV0) arm.

Usage (on a GPU node with weights & dataset available)::

    python scripts/calibrate_aux_loss_scale.py \
        model=dual_system dataloader=robotwin \
        +model.architecture.flow_group.enable=true \
        training.lambda_video=0.0 training.lambda_action=1.0 training.lambda_flow=0.1 \
        --num-batches 8 --target-ratio 0.25
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def compute_recommended_loss_scale(
    action_grad_norms: Sequence[float],
    aux_grad_norms: Sequence[float],
    *,
    current_loss_scale: float = 1.0,
    target_ratio: float | None = 0.25,
    reference_aux_grad_norm: float | None = None,
) -> dict:
    """Compute scale factor from measured step-0 trunk gradient norms (pure math)."""
    if not action_grad_norms or not aux_grad_norms:
        raise ValueError("Need at least one non-empty measurement for both action and aux grad norms.")
    if len(action_grad_norms) != len(aux_grad_norms):
        raise ValueError("action_grad_norms and aux_grad_norms must have equal length.")
    if current_loss_scale <= 0.0:
        raise ValueError(f"current_loss_scale must be positive, got {current_loss_scale}.")

    mean_action = statistics.fmean(action_grad_norms)
    mean_aux = statistics.fmean(aux_grad_norms)
    if mean_aux <= 1e-12:
        raise ValueError("Measured aux trunk gradient norm is zero; check lambda_aux and readout wiring.")

    observed_ratio = mean_aux / max(mean_action, 1e-12)
    if reference_aux_grad_norm is not None:
        if reference_aux_grad_norm <= 0.0:
            raise ValueError("reference_aux_grad_norm must be positive.")
        multiplier = reference_aux_grad_norm / mean_aux
        mode = "reference_aux_grad_norm"
    else:
        if target_ratio is None or target_ratio <= 0.0:
            raise ValueError("target_ratio must be positive when reference_aux_grad_norm is omitted.")
        multiplier = (target_ratio * mean_action) / mean_aux
        mode = "target_aux_to_action_ratio"

    return {
        "mode": mode,
        "num_batches": len(action_grad_norms),
        "mean_action_trunk_grad_norm": mean_action,
        "mean_aux_trunk_grad_norm": mean_aux,
        "observed_aux_to_action_ratio": observed_ratio,
        "current_loss_scale": current_loss_scale,
        "multiplier": multiplier,
        "recommended_loss_scale": current_loss_scale * multiplier,
    }


def _l2_grad_norm(grads: Iterable) -> float:
    import torch

    total_sq = 0.0
    for g in grads:
        if g is not None:
            total_sq += float(g.detach().float().pow(2).sum().item())
    return math.sqrt(total_sq)


def measure_step0_trunk_grad_norms(architecture, batches: Sequence[dict], *, loss_kwargs: dict) -> tuple[list[float], list[float]]:
    """Measure per-batch trunk L2 grad norm separately for action loss vs aux loss.

    Uses identical per-batch RNG seeding on ``L_action`` vs ``L_action + L_aux``
    and computes exact gradient difference ``g_aux = g_total - g_action``. This
    keeps ``noisy_actions`` active in the MoT joint forward (required by all 5
    aux streams in ``DualSystemSelfAttnArchitecture``) while isolating the exact
    auxiliary gradient vector to machine precision.
    """
    import torch

    trunk_params = [p for p in architecture.video_backbone.parameters() if p.requires_grad]
    if not trunk_params:
        raise RuntimeError("No trainable parameters found on video_backbone trunk.")

    action_norms: list[float] = []
    aux_norms: list[float] = []

    architecture.train()
    for batch_idx, raw_batch in enumerate(batches):
        inputs = architecture.prepare_inputs(raw_batch) if not isinstance(raw_batch, dict) or "input_latents" not in raw_batch else raw_batch
        step_seed = 10000 + batch_idx

        # Pass 1: action-only loss on the shared MoT forward (all aux & video lambdas zeroed)
        architecture.zero_grad(set_to_none=True)
        torch.manual_seed(step_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(step_seed)
        action_only_kw = dict(loss_kwargs)
        action_only_kw.update(
            lambda_video=0.0,
            lambda_3d=0.0,
            lambda_flow=0.0,
            lambda_dino=0.0,
            lambda_gemo=0.0,
            lambda_vjepa=0.0,
        )
        res_action = architecture.compute_loss(**dict(inputs), **action_only_kw)
        g_act = torch.autograd.grad(res_action["loss"], trunk_params, allow_unused=True)
        action_norms.append(_l2_grad_norm(g_act))

        # Pass 2: action + aux loss under identical RNG seed -> exact g_aux = g_total - g_act
        architecture.zero_grad(set_to_none=True)
        torch.manual_seed(step_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(step_seed)
        joint_kw = dict(loss_kwargs)
        joint_kw["lambda_video"] = 0.0
        res_joint = architecture.compute_loss(**dict(inputs), **joint_kw)
        g_joint = torch.autograd.grad(res_joint["loss"], trunk_params, allow_unused=True)
        g_aux = [
            (gj - ga) if (gj is not None and ga is not None) else (gj if gj is not None else None)
            for gj, ga in zip(g_joint, g_act)
        ]
        aux_norms.append(_l2_grad_norm(g_aux))

    return action_norms, aux_norms


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-batches", type=int, default=4, help="Number of real batches to average at step 0.")
    parser.add_argument("--target-ratio", type=float, default=0.25, help="Desired ||g_aux|| / ||g_action|| on trunk.")
    parser.add_argument(
        "--reference-aux-norm",
        type=float,
        default=None,
        help="Optional measured ||g_aux|| from reference arm (e.g. Depth LV0) to match directly.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Save calibration report JSON.")
    args, hydra_overrides = parser.parse_known_args(argv)

    from hydra import compose, initialize_config_dir
    from openwam.dataloader import build_dataset
    from openwam.model import build_architecture, resolve_architecture_config

    with initialize_config_dir(version_base=None, config_dir=str(REPO_ROOT / "configs")):
        cfg = compose(config_name="train", overrides=hydra_overrides)

    resolved = resolve_architecture_config(cfg.model)
    arch = build_architecture(resolved.registry_name, resolved.params)
    arch.set_dtype_device(arch.dtype, arch.device)
    arch.freeze_modules(list(getattr(cfg.model, "freeze", [])))
    arch.init_training_schedulers(1000)

    dataset = build_dataset(cfg.dataloader)
    bs = min(int(cfg.training.batch_size), 2)
    batches = [[dataset[i * bs + j] for j in range(bs)] for i in range(args.num_batches)]

    t = cfg.training
    loss_kwargs = dict(
        lambda_video=float(t.lambda_video),
        lambda_action=float(t.lambda_action),
        lambda_3d=float(getattr(t, "lambda_3d", 0.0) or 0.0),
        lambda_flow=float(getattr(t, "lambda_flow", 0.0) or 0.0),
        lambda_dino=float(getattr(t, "lambda_dino", 0.0) or 0.0),
        lambda_gemo=float(getattr(t, "lambda_gemo", 0.0) or 0.0),
        lambda_vjepa=float(getattr(t, "lambda_vjepa", 0.0) or 0.0),
    )

    current_scale = 1.0
    for attr in ("flow_group_spec", "dino_group_spec", "gemo_group_spec", "vjepa_group_spec"):
        spec = getattr(arch, attr, None)
        if spec is not None:
            current_scale = float(getattr(spec, "loss_scale", 1.0))

    act_norms, aux_norms = measure_step0_trunk_grad_norms(arch, batches, loss_kwargs=loss_kwargs)
    report = compute_recommended_loss_scale(
        act_norms,
        aux_norms,
        current_loss_scale=current_scale,
        target_ratio=args.target_ratio,
        reference_aux_grad_norm=args.reference_aux_norm,
    )
    print(json.dumps(report, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
