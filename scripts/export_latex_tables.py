#!/usr/bin/env python3
"""Publication-grade LaTeX ``booktabs`` Table Exporter (W6-5).

Reads ``research/reports/experiment_registry.csv`` (or a paired analysis CSV)
and renders clean, copy-pasteable CoRL / ICRA / RSS / CVPR LaTeX tables with:
- Automatic bolding of the best value per column (highest Clean SR, highest OOD SR,
  highest OOD Retention Ratio, lowest Latency);
- Automatic McNemar statistical significance markers (``*`` for ``p < 0.05``,
  ``**`` for ``p < 0.01``);
- Zero external dependencies (pure Python stdlib).

Usage::

    python scripts/export_latex_tables.py \
        --registry research/reports/experiment_registry.csv \
        --output-tex research/reports/table1_main.tex
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Mapping, Sequence


def _escape_tex(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def _parse_opt_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() in ("TBD", "N/A", "NONE", "NULL"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _sig_stars(p_val: float | None) -> str:
    if p_val is None:
        return ""
    if p_val < 0.01:
        return "$^{**}$"
    if p_val < 0.05:
        return "$^{*}$"
    return ""


def load_registry_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def render_table1_latex(
    rows: Sequence[Mapping[str, str]],
    *,
    caption: str = "Main Representation Comparison on RoboTwin 2.0 (50 tasks $\\times$ 100 paired seeds).",
    label: str = "tab:main_results",
) -> str:
    """Render Paper Table 1 (Clean SR, OOD SR, Retention, Latency, McNemar sig) as LaTeX."""
    parsed = []
    for r in rows:
        parsed.append(
            {
                "arm": r.get("arm", "unknown"),
                "stage": r.get("stage", ""),
                "steps": r.get("steps", ""),
                "lambda_video": r.get("lambda_video", ""),
                "lambda_aux": r.get("lambda_aux", ""),
                "clean": _parse_opt_float(r.get("clean_sr_pct")),
                "ood": _parse_opt_float(r.get("ood_sr_pct")),
                "ret": _parse_opt_float(r.get("ood_retention")),
                "lat": _parse_opt_float(r.get("latency_ms")),
                "pval": _parse_opt_float(r.get("mcnemar_p_vs_b0")),
            }
        )

    best_clean = max((p["clean"] for p in parsed if p["clean"] is not None), default=None)
    best_ood = max((p["ood"] for p in parsed if p["ood"] is not None), default=None)
    best_ret = max((p["ret"] for p in parsed if p["ret"] is not None), default=None)
    best_lat = min((p["lat"] for p in parsed if p["lat"] is not None), default=None)

    def _fmt(val: float | None, best: float | None, fmt: str, suffix: str = "") -> str:
        if val is None:
            return "--"
        txt = f"{val:{fmt}}{suffix}"
        if best is not None and abs(val - best) < 1e-9:
            return f"\\textbf{{{txt}}}"
        return txt

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Arm & $\lambda_{\text{vid}}$ / $\lambda_{\text{aux}}$ & Steps & Clean SR (\%) $\uparrow$ & OOD SR (\%) $\uparrow$ & Retention $\uparrow$ & Latency (ms) $\downarrow$ \\",
        r"\midrule",
    ]
    for p in parsed:
        arm_str = _escape_tex(p["arm"])
        lam_str = f"{p['lambda_video']} / {p['lambda_aux']}"
        steps_str = _escape_tex(p["steps"])
        clean_str = _fmt(p["clean"], best_clean, ".2f") + _sig_stars(p["pval"])
        ood_str = _fmt(p["ood"], best_ood, ".2f")
        ret_str = _fmt(p["ret"], best_ret, ".3f")
        lat_str = _fmt(p["lat"], best_lat, ".1f")
        lines.append(
            f"{arm_str} & {lam_str} & {steps_str} & {clean_str} & {ood_str} & {ret_str} & {lat_str} \\\\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-tex", type=Path, default=None)
    args = parser.parse_args(argv)

    tex = render_table1_latex(load_registry_rows(args.registry))
    if args.output_tex:
        args.output_tex.parent.mkdir(parents=True, exist_ok=True)
        args.output_tex.write_text(tex, encoding="utf-8")
    else:
        print(tex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
