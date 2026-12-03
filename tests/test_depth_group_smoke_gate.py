"""T8: smoke-gate criteria + report schema (V4 / §6 S4).

The gate logic is what a human relies on before letting a full run start, so it
is tested directly against synthetic reports — including the failure modes that
are easiest to get wrong (teacher exactly at budget, NaN appearing late, OOM
after a partial run).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "depth_group_smoke_gate.py"
_spec = importlib.util.spec_from_file_location("depth_group_smoke_gate", _SCRIPT)
assert _spec is not None and _spec.loader is not None
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def _report(**overrides) -> dict:
    base = {
        "schema": "depth-group-smoke-gate/1",
        "arm": "lv0",
        "lambda_video": 0.0,
        "lambda_3d": 0.1,
        "steps": 50,
        "requested_steps": 50,
        "completed": True,
        "oom": False,
        "nonfinite_steps": [],
        "teacher_calls": 50,
        "teacher_time_fraction": 0.2,
        "max_teacher_time_fraction": gate.MAX_TEACHER_FRACTION,
        "mean_step_time_s": 0.5,
        "total_step_time_s": 25.0,
        "peak_memory_mb": 40000.0,
        "steps_per_sec": 2.0,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Passing cases
# ---------------------------------------------------------------------------


def test_clean_run_passes() -> None:
    passed, failures = gate.evaluate_gate(_report())
    assert passed is True
    assert failures == []


def test_teacher_at_exactly_the_budget_passes() -> None:
    """The criterion is ``> budget``, so 50% exactly is a pass."""
    passed, failures = gate.evaluate_gate(_report(teacher_time_fraction=0.5))
    assert passed is True, failures


# ---------------------------------------------------------------------------
# Failing cases
# ---------------------------------------------------------------------------


def test_teacher_over_budget_fails() -> None:
    passed, failures = gate.evaluate_gate(_report(teacher_time_fraction=0.51))
    assert passed is False
    assert any("teacher forward is" in failure for failure in failures)


def test_teacher_never_measured_fails() -> None:
    passed, failures = gate.evaluate_gate(_report(teacher_time_fraction=None))
    assert passed is False
    assert any("never measured" in failure for failure in failures)


def test_nan_at_a_late_step_fails() -> None:
    passed, failures = gate.evaluate_gate(_report(nonfinite_steps=[47]))
    assert passed is False
    assert any("NaN/Inf" in failure for failure in failures)


def test_oom_fails_even_if_losses_looked_fine() -> None:
    passed, failures = gate.evaluate_gate(_report(oom=True))
    assert passed is False
    assert any("out-of-memory" in failure for failure in failures)


def test_incomplete_run_fails() -> None:
    passed, failures = gate.evaluate_gate(_report(steps=12, requested_steps=50, completed=False))
    assert passed is False
    assert any("did not complete" in failure for failure in failures)


def test_no_steps_recorded_fails() -> None:
    passed, failures = gate.evaluate_gate(_report(steps=0, completed=False, mean_step_time_s=None, steps_per_sec=None))
    assert passed is False
    assert any("no steps" in failure for failure in failures)


def test_multiple_failures_are_all_reported() -> None:
    passed, failures = gate.evaluate_gate(
        _report(teacher_time_fraction=0.9, nonfinite_steps=[3, 7], oom=True)
    )
    assert passed is False
    assert len(failures) >= 3


# ---------------------------------------------------------------------------
# Teacher timer
# ---------------------------------------------------------------------------


class _CountingDistiller:
    def __init__(self) -> None:
        self.calls = 0

    @property
    def num_query_tokens(self) -> int:
        return 480

    @property
    def feature_dim(self) -> int:
        return 2048

    def __call__(self, pixels):
        self.calls += 1
        return [torch.zeros(1, 480, 2048)]


def test_teacher_timer_forwards_and_counts() -> None:
    inner = _CountingDistiller()
    timer = gate._TeacherTimer(inner)
    out = timer(torch.zeros(1, 1, 3, 384, 320))
    assert len(out) == 1
    assert out[0].shape == (1, 480, 2048)
    assert timer.calls == 1
    assert inner.calls == 1
    assert timer.total_seconds >= 0.0
    assert timer.num_query_tokens == 480
    assert timer.feature_dim == 2048


def test_teacher_timer_records_time_even_when_the_inner_raises() -> None:
    class _Boom:
        def __call__(self, pixels):
            raise RuntimeError("teacher exploded")

    timer = gate._TeacherTimer(_Boom())
    with pytest.raises(RuntimeError, match="teacher exploded"):
        timer(None)
    assert timer.calls == 1
    assert timer.total_seconds > 0


# ---------------------------------------------------------------------------
# CLI guards
# ---------------------------------------------------------------------------


def test_cli_rejects_zero_steps(tmp_path) -> None:
    with pytest.raises(ValueError, match="steps must be >= 1"):
        gate.run_smoke(steps=0, arm="lv0", overrides=[], output=tmp_path / "x.json")


def test_cli_rejects_unknown_arm(tmp_path) -> None:
    with pytest.raises(ValueError, match="arm must be"):
        gate.run_smoke(steps=1, arm="lv2", overrides=[], output=tmp_path / "x.json")


def test_report_is_json_serialisable() -> None:
    """The report must survive a JSON round-trip (it is the human's artifact)."""
    report, _ = gate.evaluate_gate(_report())
    round_tripped = json.loads(json.dumps(report))
    assert round_tripped == report


def test_max_teacher_fraction_is_half() -> None:
    assert gate.MAX_TEACHER_FRACTION == 0.5
