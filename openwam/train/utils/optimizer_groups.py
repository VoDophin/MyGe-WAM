"""Optimizer group helpers for scale-oriented OpenWAM training."""

from __future__ import annotations


AUX_STREAM_MODULE_NAMES: tuple[str, ...] = (
    "depth_group_stream",
    "flow_group_stream",
    "dino_group_stream",
    "gemo_group_stream",
    "vjepa_group_stream",
)


def _is_aux_gate_param(param_name: str) -> bool:
    """True for zero-initialized 1D aux gate scalars that must never suffer weight decay."""
    return param_name.endswith("action_aux_gate_alpha") or param_name.endswith("aux_gate.alpha")


def build_trainable_parameters(
    model,
    *,
    action_lr=None,
    video_lr=None,
    aux_lr=None,
    aux_gate_zero_wd: bool = False,
):
    """Bucket every trainable top-level param by owner, then build optimizer groups:

    - ``video_backbone`` → optional ``video_lr``
    - ``action_backbone`` → optional ``action_lr``
    - ``*_group_stream`` (depth/flow/dino/gemo/vjepa) → optional ``aux_lr``; when
      ``aux_gate_zero_wd=True``, zero-init 1D gate parameters
      (``action_aux_gate_alpha``, ``aux_gate.alpha``) get ``weight_decay=0.0`` so
      AdamW never pulls newly opening gates back toward zero.
    - every other trainable top-level module (tri_system's ``vlm_backbone`` /
      ``understanding_expert`` / …) → the optimizer base ``learning_rate``, never a
      per-group override.

    With no per-group LR override and no zero-WD gate split active, returns a flat
    param list (preserving 100% R1/upstream compatibility).
    """
    action_params, video_params, aux_params, aux_gate_params, other_params = [], [], [], [], []
    for mod_name, mod in model.architecture.get_trainable_modules().items():
        if mod_name == "video_backbone":
            video_params.extend(param for param in mod.parameters() if param.requires_grad)
        elif mod_name == "action_backbone":
            action_params.extend(param for param in mod.parameters() if param.requires_grad)
        elif mod_name in AUX_STREAM_MODULE_NAMES:
            for pname, param in mod.named_parameters():
                if not param.requires_grad:
                    continue
                if aux_gate_zero_wd and _is_aux_gate_param(pname):
                    aux_gate_params.append(param)
                else:
                    aux_params.append(param)
        else:
            other_params.extend(param for param in mod.parameters() if param.requires_grad)

    if action_lr is None and video_lr is None and aux_lr is None and not aux_gate_params:
        return action_params + video_params + aux_params + other_params

    # action / video / aux may carry their own LR; "other" rides base LR (lr=None).
    groups = []
    for params, lr, wd in [
        (action_params, action_lr, None),
        (video_params, video_lr, None),
        (aux_params, aux_lr, None),
        (aux_gate_params, aux_lr, 0.0),
        (other_params, None, None),
    ]:
        if not params:
            continue
        group: dict = {"params": params}
        if lr is not None:
            group["lr"] = lr
        if wd is not None:
            group["weight_decay"] = wd
        groups.append(group)
    return groups


__all__ = ["AUX_STREAM_MODULE_NAMES", "build_trainable_parameters"]
