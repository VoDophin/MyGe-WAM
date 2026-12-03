"""Pure-stdlib unit tests for scripts/export_latex_tables.py (W6-5)."""

from __future__ import annotations

from pathlib import Path

from scripts.export_latex_tables import load_registry_rows, render_table1_latex

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_export_latex_table_bolds_best_and_adds_significance_stars() -> None:
    rows = [
        {
            "arm": "B0",
            "steps": "30000",
            "lambda_video": "1.0",
            "lambda_aux": "0.0",
            "clean_sr_pct": "88.90",
            "ood_sr_pct": "62.10",
            "ood_retention": "0.699",
            "latency_ms": "380.0",
            "mcnemar_p_vs_b0": "",
        },
        {
            "arm": "MyGe_WAM",
            "steps": "30000",
            "lambda_video": "1.0",
            "lambda_aux": "0.1",
            "clean_sr_pct": "91.40",
            "ood_sr_pct": "79.80",
            "ood_retention": "0.873",
            "latency_ms": "165.0",
            "mcnemar_p_vs_b0": "0.0004",
        },
    ]
    tex = render_table1_latex(rows)
    assert r"\begin{table}" in tex and r"\end{table}" in tex
    assert r"MyGe\_WAM" in tex
    assert r"\textbf{91.40}$^{**}$" in tex
    assert r"\textbf{79.80}" in tex
    assert r"\textbf{0.873}" in tex
    assert r"\textbf{165.0}" in tex


def test_export_latex_table_handles_real_experiment_registry_csv() -> None:
    rows = load_registry_rows(REPO_ROOT / "research/reports/experiment_registry.csv")
    assert len(rows) >= 4
    tex = render_table1_latex(rows)
    assert r"\textbf{88.90}" in tex
    assert "--" in tex
