"""T1b: V1 bit-exact baseline tooling (hash, compare, trace contract).

These tests cover the *tooling* — the hash function, the JSON schema and the
strict-equality comparator — so that once the script is pointed at a machine
with real weights and data, a green suite here means the comparison logic
itself cannot produce a false "IDENTICAL".

The actual before/after run needs the official training path with real data
and weights (R-Q3 puts it on the Tongji cluster, alongside the B0 baseline),
which is out of scope for a CPU unit test.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "depth_group_v1_baseline.py"
_spec = importlib.util.spec_from_file_location("depth_group_v1_baseline", _SCRIPT)
assert _spec is not None and _spec.loader is not None
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)

TRACE_FIELDS = v1.TRACE_FIELDS


def _trace(values: list[tuple[float, float, float]]) -> list[dict]:
    return [
        {"step": index, "loss": loss, "loss_video": video, "loss_action": action}
        for index, (loss, video, action) in enumerate(values)
    ]


def _payload(trace: list[dict], *, enable: bool = False, steps: int | None = None) -> dict:
    return {
        "schema": "depth-group-v1-baseline/1",
        "steps": len(trace) if steps is None else steps,
        "seed": 1234,
        "overrides": ["model=dual_system"],
        "depth_group_enable": enable,
        "trace": trace,
        "sha256": v1._hash_trace(trace),
    }


def _write(tmp_path: Path, name: str, payload: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def test_hash_is_stable_for_identical_traces() -> None:
    trace = _trace([(1.0, 0.5, 0.5), (0.9, 0.0, 0.9)])
    assert v1._hash_trace(trace) == v1._hash_trace(_trace([(1.0, 0.5, 0.5), (0.9, 0.0, 0.9)]))


def test_hash_detects_a_single_ulp_difference() -> None:
    """The point of a strict hash: 1.0 vs the next float after it must differ."""
    trace_a = _trace([(1.0, 0.5, 0.5)])
    trace_b = _trace([(1.0 + 2.0 ** -52, 0.5, 0.5)])
    assert v1._hash_trace(trace_a) != v1._hash_trace(trace_b)


def test_hash_detects_a_reordered_trace() -> None:
    assert v1._hash_trace(_trace([(1.0, 0.0, 1.0), (2.0, 0.0, 2.0)])) != v1._hash_trace(
        _trace([(2.0, 0.0, 2.0), (1.0, 0.0, 1.0)])
    )


def test_hash_ignores_absent_optional_fields() -> None:
    """A disabled run has no loss_3d; its hash must not depend on that."""
    without_3d = _trace([(1.0, 0.0, 1.0)])
    with_none = [{"step": 0, "loss": 1.0, "loss_video": 0.0, "loss_action": 1.0, "loss_3d": None}]
    assert v1._hash_trace(without_3d) == v1._hash_trace(with_none)


def test_hash_includes_loss_3d_when_present() -> None:
    trace = [{"step": 0, "loss": 1.0, "loss_video": 0.0, "loss_action": 1.0, "loss_3d": 0.25}]
    other = [{"step": 0, "loss": 1.0, "loss_video": 0.0, "loss_action": 1.0, "loss_3d": 0.5}]
    assert v1._hash_trace(trace) != v1._hash_trace(other)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def test_compare_identical_traces(tmp_path, capsys) -> None:
    trace = _trace([(1.0, 0.5, 0.5), (0.75, 0.25, 0.5)])
    left = _write(tmp_path, "a.json", _payload(trace))
    right = _write(tmp_path, "b.json", _payload(trace))

    assert v1.compare_baselines(left, right) == 0
    assert "IDENTICAL" in capsys.readouterr().out


def test_compare_detects_a_loss_mismatch(tmp_path, capsys) -> None:
    left = _write(tmp_path, "a.json", _payload(_trace([(1.0, 0.5, 0.5)])))
    right = _write(tmp_path, "b.json", _payload(_trace([(0.9999999999, 0.5, 0.5)])))

    assert v1.compare_baselines(left, right) == 1
    out = capsys.readouterr().out
    assert "MISMATCH" in out
    assert "loss" in out


def test_compare_detects_a_step_count_mismatch(tmp_path, capsys) -> None:
    left = _write(tmp_path, "a.json", _payload(_trace([(1.0, 0.5, 0.5), (0.9, 0.4, 0.5)])))
    right = _write(tmp_path, "b.json", _payload(_trace([(1.0, 0.5, 0.5)])))

    assert v1.compare_baselines(left, right) == 1
    assert "step count differs" in capsys.readouterr().out


def test_compare_flags_a_mismatched_arm(tmp_path, capsys) -> None:
    """V1 must compare the *disabled* arm on both sides."""
    trace = _trace([(1.0, 0.5, 0.5)])
    left = _write(tmp_path, "a.json", _payload(trace, enable=False))
    right = _write(tmp_path, "b.json", _payload(trace, enable=True))

    assert v1.compare_baselines(left, right) == 1
    assert "depth_group.enable differs" in capsys.readouterr().out


def test_compare_handles_a_one_sided_optional_field(tmp_path, capsys) -> None:
    left_row = {"step": 0, "loss": 1.0, "loss_video": 0.0, "loss_action": 1.0, "loss_3d": 0.1}
    right_row = {"step": 0, "loss": 1.0, "loss_video": 0.0, "loss_action": 1.0}
    left = _write(tmp_path, "a.json", _payload([left_row]))
    right = _write(tmp_path, "b.json", _payload([right_row]))

    assert v1.compare_baselines(left, right) == 1
    assert "one side missing" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------


def test_cli_requires_output_without_compare(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        v1.main(["--steps", "3"])
    assert excinfo.value.code == 2
    assert "--output is required" in capsys.readouterr().err


def test_cli_rejects_zero_steps(tmp_path) -> None:
    with pytest.raises(ValueError, match="steps must be >= 1"):
        v1.main(["--steps", "0", "--output", str(tmp_path / "x.json")])
