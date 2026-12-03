"""Unit tests for W4-1 (Pseudo-3D Scene Flow) and W4-3 (Video-Prior Annealing)."""

from __future__ import annotations

import math

from openwam.model.architectures.dual_system.scene_flow_3d import (
    compute_pseudo_3d_displacement_pure,
)
from openwam.model.architectures.dual_system.video_prior_schedule import (
    compute_scheduled_lambda_video,
)


def test_pseudo_3d_displacement_scale_invariant_dlogz() -> None:
    # Moving 32px in x (+2 grid units), 0 in y, depth doubles (z0=1.0 -> zk=2.0 => dlog_z = ln(2))
    m1 = compute_pseudo_3d_displacement_pure(100.0, 100.0, 1.0, 132.0, 100.0, 2.0)
    m2 = compute_pseudo_3d_displacement_pure(100.0, 100.0, 5.0, 132.0, 100.0, 10.0)
    assert m1.valid and m2.valid
    assert abs(m1.dx_grid - 2.0) < 1e-12
    assert abs(m1.dlog_z - math.log(2.0)) < 1e-12
    # Scale invariance: 5x global depth scaling yields identical dlog_z!
    assert abs(m1.dlog_z - m2.dlog_z) < 1e-12

    # Implausible depth jump (100x) is filtered out
    bad = compute_pseudo_3d_displacement_pure(100.0, 100.0, 0.5, 100.0, 100.0, 50.0)
    assert bad.valid is False


def test_video_prior_cosine_annealing_boundaries() -> None:
    # Warmup [0..3000] stays pinned at start=1.0
    assert compute_scheduled_lambda_video(0, 30000, start=1.0, end=0.2, warmup_frac=0.1) == 1.0
    assert compute_scheduled_lambda_video(3000, 30000, start=1.0, end=0.2, warmup_frac=0.1) == 1.0
    # Midpoint of decay (step 16500) hits exact average (1.0 + 0.2)/2 = 0.6
    mid = compute_scheduled_lambda_video(16500, 30000, start=1.0, end=0.2, warmup_frac=0.1)
    assert abs(mid - 0.6) < 1e-9
    # End hits 0.2
    assert abs(compute_scheduled_lambda_video(30000, 30000, start=1.0, end=0.2, warmup_frac=0.1) - 0.2) < 1e-9
    # Monotonically decreasing after warmup
    vals = [compute_scheduled_lambda_video(s, 30000, start=1.0, end=0.2, warmup_frac=0.1) for s in range(3000, 30001, 3000)]
    assert all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))
