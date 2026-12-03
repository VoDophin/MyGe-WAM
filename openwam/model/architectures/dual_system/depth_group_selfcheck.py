"""T7: depth-group self-identification log + DA3 teacher preflight (R5 / V3 / V4).

Two things live here, both cheap and both required before a training run is
allowed to start:

1. :func:`log_depth_group_banner` — the R5 **dual-channel** banner. Module-level
   ``logger.info`` gets filtered by the training log level, so the line goes out
   at WARNING *and* straight to ``stdout`` with ``flush=True``. This is what V3
   greps for.

2. :func:`run_depth_group_preflight` — a 3-forward DA3 teacher smoke test
   (weights load, output shape, no NaN, determinism) plus a rough cost estimate
   so the V4 "teacher forward ≤ 50% of step time" gate can be judged early.

Both are pure-side-effect helpers: no parameters, no state, safe to call from
any rank (callers gate on ``LOCAL_RANK == 0``).
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Sequence

import torch
from torch import Tensor

from openwam.model.architectures.dual_system.depth_group import DepthGroupSpec

logger = logging.getLogger(__name__)

#: V3 grep target. Kept as a module constant so tests and docs can't drift.
DEPTH_GROUP_MODE = "3d-stream"


def format_depth_group_banner(
    *,
    enabled: bool,
    lambda_video: float,
    lambda_3d: float,
    teacher_id: Optional[str] = None,
    teacher_layers: Sequence[int] = (),
    spec: Optional[DepthGroupSpec] = None,
) -> str:
    """Build the single-line self-identification banner.

    Shape (V3)::

        DEPTH_GROUP_MODE=3d-stream lambda_video=0.0 lambda_3d=0.1 \\
            teacher=<id> layers=(11,15,19,23) queries=480(24x20) \\
            readout=[14, 19, 24, 29] timestep_mode=zero
    """
    layers = "(" + ",".join(str(int(layer)) for layer in teacher_layers) + ")"
    parts = [
        f"DEPTH_GROUP_MODE={DEPTH_GROUP_MODE if enabled else 'disabled'}",
        f"lambda_video={float(lambda_video):.1f}",
        f"lambda_3d={float(lambda_3d):.2f}",
        f"teacher={teacher_id or 'none'}",
        f"layers={layers}",
    ]
    if spec is not None:
        parts.append(f"queries={spec.num_query_tokens}({spec.grid_h}x{spec.grid_w})")
        parts.append(f"readout={list(spec.readout_layers)}")
        parts.append(f"timestep_mode={spec.timestep_mode}")
    return " ".join(parts)


def log_depth_group_banner(
    *,
    enabled: bool,
    lambda_video: float,
    lambda_3d: float,
    teacher_id: Optional[str] = None,
    teacher_layers: Sequence[int] = (),
    spec: Optional[DepthGroupSpec] = None,
) -> str:
    """Emit the banner on both channels (R5) and return the line."""
    line = format_depth_group_banner(
        enabled=enabled,
        lambda_video=lambda_video,
        lambda_3d=lambda_3d,
        teacher_id=teacher_id,
        teacher_layers=teacher_layers,
        spec=spec,
    )
    # R5: WARNING (not INFO — the training log level filters INFO away) plus a
    # flushed stdout print so the line survives log redirection entirely.
    logger.warning(line)
    print(line, flush=True)
    return line


def make_synthetic_canvas_pixels(
    batch_size: int = 1,
    *,
    height: int = 384,
    width: int = 320,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Deterministic ``(B, 1, 3, H, W)`` 0-255 canvas for the teacher preflight.

    Random noise is enough to prove the plumbing (shape / dtype / NaN / device
    / determinism); it is deliberately *not* used for any accuracy check.
    """
    return torch.rand(
        batch_size, 1, 3, height, width, generator=generator, dtype=torch.float32
    ) * 255.0


def run_depth_group_preflight(
    distiller,
    *,
    spec: DepthGroupSpec,
    pixels: Optional[Tensor] = None,
    steps: int = 3,
) -> dict:
    """3-forward DA3 teacher smoke test (V4 preflight).

    Verifies, in order:

    1. the teacher actually loads and runs on the given device/dtype,
    2. it produces one target per readout layer with the expected
       ``(B, num_query_tokens, teacher_dim)`` shape,
    3. every value is finite (no NaN/Inf — a corrupted or mis-typed checkpoint
       would otherwise poison ``loss_3d`` silently),
    4. two forwards on identical input are bit-identical (the teacher is
       frozen, so any drift means it is accidentally in training mode or
       receiving gradients).

    Args:
        distiller: A :class:`~...depth_group_loss.DepthGroupDistiller` (or any
            callable with ``num_query_tokens`` / ``feature_dim``).
        spec: The active depth-group spec (for the expected geometry).
        pixels: Optional pre-made canvas; synthetic noise is used otherwise.
        steps: Number of timed forwards (the first one is a warm-up).

    Returns:
        A dict with ``layers``, ``shape``, ``finite``, ``deterministic``,
        ``mean_step_time_s`` and ``targets`` (the last forward's output).

    Raises:
        RuntimeError: On any failed check, with the reason in the message.
    """
    if steps < 1:
        raise ValueError(f"preflight steps must be >= 1, got {steps}.")

    if pixels is None:
        pixels = make_synthetic_canvas_pixels()

    report: dict = {"steps": steps}
    timings: list[float] = []
    first_out: Optional[list[Tensor]] = None
    last_out: Optional[list[Tensor]] = None

    for step_index in range(steps):
        start = time.perf_counter()
        out = distiller(pixels)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)

        if first_out is None:
            first_out = out
        last_out = out

        if not isinstance(out, (list, tuple)):
            raise RuntimeError(f"depth-group preflight: teacher returned {type(out).__name__}, expected a list.")
        if len(out) == 0:
            raise RuntimeError("depth-group preflight: teacher returned no layers.")
        for layer_index, target in enumerate(out):
            expected_shape = (pixels.shape[0], spec.num_query_tokens, spec.teacher_dim)
            if tuple(target.shape) != expected_shape:
                raise RuntimeError(
                    f"depth-group preflight: teacher layer {layer_index} has shape {tuple(target.shape)}, "
                    f"expected {expected_shape} (canvas grid {spec.grid_h}x{spec.grid_w})."
                )
            if not torch.isfinite(target).all():
                raise RuntimeError(
                    f"depth-group preflight: teacher layer {layer_index} contains NaN/Inf; "
                    "the DA3 checkpoint or its dtype plumbing is broken."
                )

    assert first_out is not None and last_out is not None
    # Determinism check: same input twice must be bit-identical.
    repeat = distiller(pixels)
    deterministic = all(torch.equal(a, b) for a, b in zip(last_out, repeat, strict=True))

    report.update(
        {
            "layers": len(last_out),
            "shape": tuple(last_out[0].shape),
            "finite": True,
            "deterministic": bool(deterministic),
            "mean_step_time_s": sum(timings) / len(timings),
            "max_step_time_s": max(timings),
            "targets": last_out,
        }
    )

    line = (
        "DEPTH_GROUP_PREFLIGHT teacher: "
        f"layers={report['layers']} shape={report['shape']} "
        f"finite={report['finite']} deterministic={report['deterministic']} "
        f"mean_step_time={report['mean_step_time_s']:.4f}s"
    )
    logger.warning(line)
    print(line, flush=True)

    if not deterministic:
        raise RuntimeError(
            "depth-group preflight: the frozen DA3 teacher is not deterministic across identical "
            "inputs — it is probably still in train() mode or receiving gradients."
        )
    return report


__all__ = [
    "DEPTH_GROUP_MODE",
    "format_depth_group_banner",
    "log_depth_group_banner",
    "make_synthetic_canvas_pixels",
    "run_depth_group_preflight",
]
