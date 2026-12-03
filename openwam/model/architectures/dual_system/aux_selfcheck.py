"""Unified 5-arm auxiliary-stream startup self-identification banner (W8-2).

Extends ``depth_group_selfcheck.py`` so every auxiliary arm
(``depth``, ``flow``, ``dino``, ``gemo``, ``vjepa``) emits a single, greppable
startup summary line reporting all experimental control variables:
``arm``, ``lambda_video``, ``lambda_aux``, ``timestep_mode``, ``rope_mode``,
``per_view_canvas``, ``aux_gate_mode``, ``inference_noise_mode``, and
``readout_layers``.

Pure Python (no eager torch dependency) so both local stdlib gates and GPU
training logs share the exact same contract.
"""

from __future__ import annotations

from typing import Any, Mapping


AUX_ARM_ATTRS: tuple[tuple[str, str, str], ...] = (
    ("depth", "depth_group_spec", "lambda_3d"),
    ("flow", "flow_group_spec", "lambda_flow"),
    ("dino", "dino_group_spec", "lambda_dino"),
    ("gemo", "gemo_group_spec", "lambda_gemo"),
    ("vjepa", "vjepa_group_spec", "lambda_vjepa"),
)


def detect_active_aux_arm(architecture: Any) -> tuple[str, Any, str | None]:
    """Return ``(arm_name, spec, lambda_key)`` or ``("none", None, None)``."""
    active: list[tuple[str, Any, str]] = []
    for arm_name, spec_attr, lam_key in AUX_ARM_ATTRS:
        spec = getattr(architecture, spec_attr, None)
        if spec is not None:
            active.append((arm_name, spec, lam_key))
    if len(active) > 1:
        names = [a[0] for a in active]
        raise RuntimeError(f"Multiple auxiliary streams active simultaneously: {names}")
    if not active:
        return ("none", None, None)
    return active[0]


def format_aux_startup_banner(
    architecture: Any,
    *,
    lambda_video: float = 1.0,
    lambdas: Mapping[str, float] | None = None,
) -> str:
    """Build a single-line greppable self-identification banner across all 5 aux arms."""
    arm_name, spec, lam_key = detect_active_aux_arm(architecture)
    lam_map = dict(lambdas or {})
    lam_aux = float(lam_map.get(lam_key, 0.0)) if lam_key else 0.0
    parts = [
        f"AUX_STREAM_ARM={arm_name}",
        f"lambda_video={float(lambda_video):.2f}",
        f"lambda_aux={lam_aux:.3f}",
    ]
    if spec is not None:
        parts.extend(
            [
                f"queries={getattr(spec, 'num_query_tokens', 480)}({getattr(spec, 'grid_h', 24)}x{getattr(spec, 'grid_w', 20)})",
                f"readout={list(getattr(spec, 'readout_layers', ()))}",
                f"timestep_mode={getattr(spec, 'timestep_mode', 'zero')}",
                f"rope_mode={getattr(spec, 'rope_mode', '1d')}",
                f"per_view_canvas={bool(getattr(spec, 'per_view_canvas', False))}",
                f"aux_gate_mode={getattr(spec, 'aux_gate_mode', 'none')}",
                f"aux_sees_action={bool(getattr(spec, 'aux_sees_action', True))}",
                f"flamingo_gate={bool(getattr(spec, 'action_aux_residual_gate', False))}",
                f"start_layer={int(getattr(spec, 'aux_injection_start_layer', 0))}",
                f"inference_noise_mode={getattr(spec, 'inference_noise_mode', 'step')}",
            ]
        )
        if hasattr(spec, "fast_inference_first_frame_only"):
            parts.append(f"fast_eval_1frame={bool(spec.fast_inference_first_frame_only)}")
    return " ".join(parts)


def _to_float_list(param: Any) -> list[float]:
    """Convert a Torch Parameter/Tensor or plain sequence into a flat list of Python floats."""
    if hasattr(param, "detach"):
        raw = param.detach().float().reshape(-1).tolist()
        return [float(x) for x in raw]
    if isinstance(param, (int, float)):
        return [float(param)]
    return [float(x) for x in param]


def collect_aux_gate_telemetry(architecture: Any) -> dict[str, float]:
    """Read live Flamingo-MoT & repr_gate opening magnitudes (pure Python + Torch-safe).

    Returns ``{}`` when no gate is active (zero overhead on B0 / ungated runs).
    """
    import math

    arm_name, _spec, _lam_key = detect_active_aux_arm(architecture)
    if arm_name == "none":
        return {}
    stream = getattr(architecture, f"{arm_name}_group_stream", None)
    if stream is None:
        return {}

    metrics: dict[str, float] = {}
    flamingo_alpha = getattr(stream, "action_aux_gate_alpha", None)
    if flamingo_alpha is not None:
        vals = [abs(math.tanh(x)) for x in _to_float_list(flamingo_alpha)]
        if vals:
            mid = max(1, len(vals) // 2)
            metrics["aux_flamingo_gate_abs_mean"] = round(sum(vals) / len(vals), 5)
            metrics["aux_flamingo_gate_abs_max"] = round(max(vals), 5)
            metrics["aux_flamingo_gate_shallow_mean"] = round(sum(vals[:mid]) / len(vals[:mid]), 5)
            if len(vals) > mid:
                metrics["aux_flamingo_gate_deep_mean"] = round(sum(vals[mid:]) / len(vals[mid:]), 5)

    repr_gate = getattr(stream, "aux_gate", None)
    if repr_gate is not None and getattr(repr_gate, "alpha", None) is not None:
        rvals = [abs(math.tanh(x)) for x in _to_float_list(repr_gate.alpha)]
        if rvals:
            metrics["aux_repr_gate_abs_mean"] = round(sum(rvals) / len(rvals), 5)
            if len(rvals) == 3:
                metrics["aux_repr_gate_head"] = round(rvals[0], 5)
                metrics["aux_repr_gate_left"] = round(rvals[1], 5)
                metrics["aux_repr_gate_right"] = round(rvals[2], 5)
    return metrics


__all__ = [
    "AUX_ARM_ATTRS",
    "collect_aux_gate_telemetry",
    "detect_active_aux_arm",
    "format_aux_startup_banner",
]
