"""Pure-stdlib unit tests for Stage-4 LIBERO-Plus 7-perturbation analyzer (W11-7a)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.analyze_libero_plus_repr import (
    PLUS_CATEGORY_ORDER,
    analyze_libero_plus_arms,
    load_libero_plus_summary,
    render_libero_plus_latex,
    render_libero_plus_markdown,
)


def _make_fake_summary(cat_rates: dict[str, float], task_outcomes: list[bool]) -> dict:
    cat_rows = [
        {"category": c, "successes": int(round(cat_rates[c] * 10)), "trials": 10, "success_rate": cat_rates[c]}
        for c in PLUS_CATEGORY_ORDER
    ]
    task_rows = [
        {
            "suite": "libero_spatial",
            "task_id": i,
            "task_name": f"task_{i}",
            "category": PLUS_CATEGORY_ORDER[i % len(PLUS_CATEGORY_ORDER)],
            "difficulty_level": 1,
            "successes": int(ok),
            "trials": 1,
            "success_rate": 1.0 if ok else 0.0,
            "complete": True,
        }
        for i, ok in enumerate(task_outcomes)
    ]
    succ = sum(task_outcomes)
    return {
        "task_results": task_rows,
        "suite_results": [],
        "category_results": cat_rows,
        "overall": {"successes": succ, "trials": len(task_outcomes), "success_rate": succ / len(task_outcomes)},
        "missing_runs": [],
    }


def test_analyze_libero_plus_7_axes_mcnemar_and_latex(tmp_path: Path) -> None:
    b0_rates = {c: 0.70 for c in PLUS_CATEGORY_ORDER}
    gemo_rates = {
        "Objects Layout": 0.85,
        "Camera Viewpoints": 0.88,
        "Robot Initial States": 0.82,
        "Language Instructions": 0.75,
        "Light Conditions": 0.90,
        "Background Textures": 0.92,
        "Sensor Noise": 0.88,
    }
    # 20 tasks: B0 passes 10, GeMo passes 19 (n01=9, n10=0 -> exact McNemar p < 0.01)
    b0_tasks = [True] * 10 + [False] * 10
    gemo_tasks = [True] * 19 + [False] * 1

    b0_path = tmp_path / "b0_summary.json"
    gemo_path = tmp_path / "gemo_summary.json"
    b0_path.write_text(json.dumps(_make_fake_summary(b0_rates, b0_tasks)), encoding="utf-8")
    gemo_path.write_text(json.dumps(_make_fake_summary(gemo_rates, gemo_tasks)), encoding="utf-8")

    rep = analyze_libero_plus_arms(
        {"B0": load_libero_plus_summary(b0_path), "GeMo": load_libero_plus_summary(gemo_path)},
        baseline_arm="B0",
    )
    assert rep["arms"]["GeMo"]["overall_sr_pct"] == 95.0
    assert rep["arms"]["GeMo"]["appearance_shift_avg_pct"] == 90.0
    assert rep["arms"]["GeMo"]["geometric_shift_avg_pct"] == 85.0
    assert rep["arms"]["GeMo"]["mcnemar_p_vs_baseline"] is not None
    assert rep["arms"]["GeMo"]["mcnemar_p_vs_baseline"] < 0.01

    md = render_libero_plus_markdown(rep)
    tex = render_libero_plus_latex(rep)
    assert "| `GeMo` | **95.00%** |" in md
    assert r"\textbf{95.00}$^{\star\star}$" in tex
    assert r"\label{tab:libero_plus}" in tex
