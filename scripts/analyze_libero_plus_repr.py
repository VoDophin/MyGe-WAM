#!/usr/bin/env python3
"""Stage 4 Cross-Embodiment LIBERO-Plus 7-Perturbation Representation Analyzer (W11-7a).

Reads canonical ``summary.json`` files emitted by ``benchmarks/libero-plus/run_eval.sh``
(``scheduler.py``) across multiple OpenWAM arms (e.g. ``B0``, ``LV0``, ``GeMo-WAM``,
``V-JEPA``) and produces:

1. **7-Perturbation-Axis Comparison Table** (Markdown & publication-ready LaTeX
   ``booktabs`` for Paper Table 3):
   - ``Objects Layout`` (tests 3D spatial geometry)
   - ``Camera Viewpoints`` (tests 3D geometry & view invariance)
   - ``Robot Initial States`` (tests kinematics/dynamics)
   - ``Language Instructions`` (tests semantic grounding)
   - ``Light Conditions`` (tests appearance invariance)
   - ``Background Textures`` (tests appearance invariance)
   - ``Sensor Noise`` (tests representation robustness)
2. **Paired Task-Level Exact McNemar Significance Test** against ``--baseline``
   (reusing ``exact_mcnemar_test`` from ``scripts/analyze_robotwin_repr.py``).
3. **Appearance-Shift vs Geometric-Shift Decomposition**:
   - ``Appearance-Shift Avg`` = mean(Light Conditions, Background Textures, Sensor Noise)
   - ``Geometric-Shift Avg`` = mean(Objects Layout, Camera Viewpoints, Robot Initial States)
   Directly tests Hypothesis H2/H4 (GeMo-WAM preserves appearance invariance without
   losing 3D viewpoint & layout precision).

Usage::

    python scripts/analyze_libero_plus_repr.py \
        --arms B0=outputs/stage4_libero_plus/B0/summary.json \
               GeMo=outputs/stage4_libero_plus/GeMo/summary.json \
        --baseline B0 \
        --out-md research/reports/stage4_libero_plus.md \
        --out-tex research/reports/table3_libero_plus.tex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from scripts.analyze_robotwin_repr import exact_mcnemar_test, wilson_ci_95

PLUS_CATEGORY_ORDER: tuple[str, ...] = (
    "Objects Layout",
    "Camera Viewpoints",
    "Robot Initial States",
    "Language Instructions",
    "Light Conditions",
    "Background Textures",
    "Sensor Noise",
)

APPEARANCE_CATEGORIES: tuple[str, ...] = (
    "Light Conditions",
    "Background Textures",
    "Sensor Noise",
)

GEOMETRIC_CATEGORIES: tuple[str, ...] = (
    "Objects Layout",
    "Camera Viewpoints",
    "Robot Initial States",
)


def parse_arm_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected ARM=PATH_TO_SUMMARY_JSON, got {spec!r}")
    arm, raw_path = spec.split("=", 1)
    arm = arm.strip()
    if not arm:
        raise ValueError(f"Empty arm name in {spec!r}")
    return arm, Path(raw_path.strip())


def load_libero_plus_summary(path: Path) -> dict[str, Any]:
    """Load canonical LIBERO-Plus ``summary.json`` (or a directory containing it)."""
    target = path / "summary.json" if path.is_dir() else path
    data = json.loads(target.read_text(encoding="utf-8"))
    if "overall" not in data or "category_results" not in data:
        raise ValueError(f"Malformed LIBERO-Plus summary JSON at {target}: missing 'overall' or 'category_results'")
    return data


def _paired_task_map(summary: dict[str, Any]) -> dict[tuple[str, int], bool]:
    """Map ``(suite, task_id) -> bool`` for binary 1-trial official LIBERO-Plus tasks."""
    out: dict[tuple[str, int], bool] = {}
    for row in summary.get("task_results", []):
        trials = int(row.get("trials", 0) or 0)
        if trials <= 0:
            continue
        key = (str(row["suite"]), int(row["task_id"]))
        # Official protocol uses 1 trial/task; if multi-trial, treat >=50% as task pass for paired test
        sr = float(row.get("success_rate", 0.0) or 0.0)
        out[key] = sr >= 0.5
    return out


def analyze_libero_plus_arms(
    arm_summaries: dict[str, dict[str, Any]],
    *,
    baseline_arm: str | None = None,
) -> dict[str, Any]:
    """Compute per-arm overall SR, 7-axis breakdown, Appearance/Geometric avgs, and McNemar vs baseline."""
    if not arm_summaries:
        raise ValueError("arm_summaries must be non-empty.")
    base_name = baseline_arm if (baseline_arm and baseline_arm in arm_summaries) else next(iter(arm_summaries))
    base_tasks = _paired_task_map(arm_summaries[base_name])

    per_arm: dict[str, dict[str, Any]] = {}
    for arm, summary in arm_summaries.items():
        ov = summary["overall"]
        succ = int(ov.get("successes", 0))
        trials = int(ov.get("trials", 0))
        sr = (100.0 * succ / trials) if trials > 0 else 0.0
        ci_lo, ci_hi = wilson_ci_95(succ, trials) if trials > 0 else (0.0, 0.0)

        cat_map: dict[str, float | None] = {cat: None for cat in PLUS_CATEGORY_ORDER}
        for row in summary.get("category_results", []):
            cat = str(row.get("category", ""))
            if cat in cat_map and row.get("success_rate") is not None:
                cat_map[cat] = round(100.0 * float(row["success_rate"]), 2)

        app_vals = [cat_map[c] for c in APPEARANCE_CATEGORIES if cat_map[c] is not None]
        geo_vals = [cat_map[c] for c in GEOMETRIC_CATEGORIES if cat_map[c] is not None]
        app_avg = round(sum(app_vals) / len(app_vals), 2) if app_vals else None
        geo_avg = round(sum(geo_vals) / len(geo_vals), 2) if geo_vals else None

        mcnemar_p: float | None = None
        if arm != base_name:
            arm_tasks = _paired_task_map(summary)
            shared = sorted(set(base_tasks) & set(arm_tasks))
            if shared:
                base_vec = [base_tasks[k] for k in shared]
                arm_vec = [arm_tasks[k] for k in shared]
                mcnemar_p = round(float(exact_mcnemar_test(base_vec, arm_vec).p_value), 5)

        per_arm[arm] = {
            "successes": succ,
            "trials": trials,
            "overall_sr_pct": round(sr, 2),
            "ci95_pct": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
            "categories_pct": cat_map,
            "appearance_shift_avg_pct": app_avg,
            "geometric_shift_avg_pct": geo_avg,
            "mcnemar_p_vs_baseline": mcnemar_p,
        }

    return {"baseline_arm": base_name, "arms": per_arm}


def render_libero_plus_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 4 Cross-Embodiment Generalization — LIBERO-Plus 7-Perturbation Report",
        "",
        f"> Baseline for paired McNemar test: `{report['baseline_arm']}`.",
        "",
        "| Arm | Overall SR | Geo-Shift Avg | App-Shift Avg | Layout | Viewpoint | Init State | Language | Lighting | Texture | Noise | p vs Base |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, info in report["arms"].items():
        cats = info["categories_pct"]
        fmt = lambda v: f"{v:.1f}%" if v is not None else "-"
        p_s = f"{info['mcnemar_p_vs_baseline']:.4f}" if info["mcnemar_p_vs_baseline"] is not None else "-"
        lines.append(
            f"| `{arm}` | **{info['overall_sr_pct']:.2f}%** | {fmt(info['geometric_shift_avg_pct'])} | "
            f"{fmt(info['appearance_shift_avg_pct'])} | {fmt(cats['Objects Layout'])} | "
            f"{fmt(cats['Camera Viewpoints'])} | {fmt(cats['Robot Initial States'])} | "
            f"{fmt(cats['Language Instructions'])} | {fmt(cats['Light Conditions'])} | "
            f"{fmt(cats['Background Textures'])} | {fmt(cats['Sensor Noise'])} | {p_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_libero_plus_latex(report: dict[str, Any]) -> str:
    """Export Paper Table 3 (LIBERO-Plus 7-perturbation booktabs table with auto-bold)."""
    arms = report["arms"]
    best_overall = max((info["overall_sr_pct"] for info in arms.values()), default=-1.0)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Cross-embodiment generalization on LIBERO-Plus (7 perturbation categories, 2-camera Franka setup). Best overall score is \textbf{bolded}; $^{\star}$/$^{\star\star}$ denote paired McNemar $p<0.05$/$0.01$ vs.\ "
        + report["baseline_arm"]
        + r".}",
        r"\label{tab:libero_plus}",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"Arm & Overall & Geo Avg & App Avg & Layout & View & Init & Lang & Light & Tex & Noise \\",
        r"\midrule",
    ]
    for arm, info in arms.items():
        cats = info["categories_pct"]
        fmt = lambda v: f"{v:.1f}" if v is not None else "--"
        ov = f"{info['overall_sr_pct']:.2f}"
        if abs(info["overall_sr_pct"] - best_overall) < 1e-9:
            ov = rf"\textbf{{{ov}}}"
        p = info["mcnemar_p_vs_baseline"]
        star = r"$^{\star\star}$" if (p is not None and p < 0.01) else (r"$^{\star}$" if (p is not None and p < 0.05) else "")
        safe_arm = arm.replace("_", r"\_")
        lines.append(
            f"{safe_arm} & {ov}{star} & {fmt(info['geometric_shift_avg_pct'])} & "
            f"{fmt(info['appearance_shift_avg_pct'])} & {fmt(cats['Objects Layout'])} & "
            f"{fmt(cats['Camera Viewpoints'])} & {fmt(cats['Robot Initial States'])} & "
            f"{fmt(cats['Language Instructions'])} & {fmt(cats['Light Conditions'])} & "
            f"{fmt(cats['Background Textures'])} & {fmt(cats['Sensor Noise'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Stage-4 LIBERO-Plus 7-perturbation summaries.")
    parser.add_argument("--arms", nargs="+", required=True, help="Pairs of ARM=path/to/summary.json")
    parser.add_argument("--baseline", type=str, default=None, help="Baseline arm for McNemar test")
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-tex", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    loaded = {arm: load_libero_plus_summary(path) for arm, path in (parse_arm_spec(s) for s in args.arms)}
    report = analyze_libero_plus_arms(loaded, baseline_arm=args.baseline)

    md = render_libero_plus_markdown(report)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_tex:
        args.out_tex.parent.mkdir(parents=True, exist_ok=True)
        args.out_tex.write_text(render_libero_plus_latex(report), encoding="utf-8")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
