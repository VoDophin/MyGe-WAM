"""Pure-stdlib unit tests for W11-5 unified experiment dashboard & Stage 4 LIBERO-Plus runner."""

from __future__ import annotations

from pathlib import Path

from scripts.build_experiment_dashboard import (
    REPO_ROOT,
    build_dashboard_data,
    parse_ledger_statuses,
    render_dashboard_markdown,
    summarize_registry,
)


def test_parse_ledger_statuses_counts_correctly() -> None:
    sample = """
| **W1-1** | Track A | Probe | `DONE` | file.py |
| **W1-2** | Track B | Canvas | `IN_PROGRESS` | wip.py |
| **G2-1** | GPU | Train | `NEEDS_GPU` | gpu |
"""
    res = parse_ledger_statuses(sample)
    assert res["total_tasks"] == 3
    assert res["counts"]["DONE"] == 1
    assert res["counts"]["IN_PROGRESS"] == 1
    assert res["counts"]["NEEDS_GPU"] == 1
    assert res["gpu_pending"] == ["G2-1"]
    assert res["ready_or_active"] == ["W1-2"]
    assert abs(res["local_ready_completion_pct"] - 50.0) < 1e-6


def test_summarize_registry_computes_real_deltas_without_fabrication() -> None:
    rows = [
        {"run_id": "B0", "stage": "HIST", "arm": "B0", "clean_sr_pct": 88.9},
        {"run_id": "GeMo", "stage": "S3", "arm": "gemo", "clean_sr_pct": 91.5},
        {"run_id": "Pending", "stage": "S1", "arm": "dino", "clean_sr_pct": None},
    ]
    summary = summarize_registry(rows)
    assert summary["b0_clean_sr_pct"] == 88.9
    assert summary["best_aux_run"] == "GeMo"
    assert summary["best_aux_delta_vs_b0_pp"] == 2.6


def test_build_and_render_live_repo_dashboard() -> None:
    data = build_dashboard_data(REPO_ROOT)
    assert data["ledger"]["total_tasks"] >= 40
    assert data["paper_ready_count"] == data["paper_total_count"]
    md = render_dashboard_markdown(data)
    assert "# MyGe-WAM Unified Experiment & Research Dashboard" in md
    assert "HIST-B0-baseline-both-s30k-seed42" in md
    # Verify Stage 4 LIBERO-Plus runner script exists and supports DRY_RUN
    s4 = (REPO_ROOT / "scripts/run_stage4_libero_plus_eval.sh").read_text(encoding="utf-8")
    assert "benchmarks/libero-plus/run_eval.sh" in s4
    assert "DRY_RUN" in s4
