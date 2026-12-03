"""Scheduled video-prior annealing for GeMo-WAM / LV1 training (W4-3 / Proposal P03).

Why anneal ``lambda_video``:
- Early training (warmup): full ``lambda_video = 1.0`` preserves Wan2.2-5B's
  pretrained physical video-diffusion dynamics while the 480 GeMo tokens spin up.
- Mid-to-late training: smoothly annealing ``lambda_video`` from ``1.0 -> 0.2``
  prevents pixel-reconstruction variance from competing with fine-grained
  action & 3D geometry/motion precision during final convergence.

Pure Python (zero torch dependency), stateless & deterministic.
"""

from __future__ import annotations

import math

VALID_VIDEO_SCHEDULE_MODES = ("constant", "cosine", "linear")


def compute_scheduled_lambda_video(
    step: int,
    total_steps: int,
    *,
    start: float = 1.0,
    end: float = 0.2,
    warmup_frac: float = 0.1,
    mode: str = "cosine",
) -> float:
    """Return the scheduled ``lambda_video`` weight at optimizer/global ``step``."""
    if mode not in VALID_VIDEO_SCHEDULE_MODES:
        raise ValueError(f"mode must be one of {VALID_VIDEO_SCHEDULE_MODES}, got {mode!r}.")
    if start < 0.0 or end < 0.0:
        raise ValueError(f"start ({start}) and end ({end}) must be non-negative.")
    if not (0.0 <= warmup_frac < 1.0):
        raise ValueError(f"warmup_frac must lie in [0, 1), got {warmup_frac}.")
    if mode == "constant" or total_steps <= 0:
        return float(start)

    s = max(0, int(step))
    warmup_steps = int(round(total_steps * float(warmup_frac)))
    if s <= warmup_steps:
        return float(start)
    if s >= total_steps:
        return float(end)

    progress = float(s - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    if mode == "linear":
        return float(start + (end - start) * progress)
    # cosine annealing from start -> end
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(end + (start - end) * cos_factor)


__all__ = [
    "VALID_VIDEO_SCHEDULE_MODES",
    "compute_scheduled_lambda_video",
]
