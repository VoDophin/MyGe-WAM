#!/usr/bin/env python3
"""Paper Fig 3 Failure Taxonomy Aggregator & Stacked-Bar SVG Generator (W5-2).

Aggregates episode-level failure annotations across representation arms
(``B0``, ``LV0``, ``flow``, ``dino``, ``MyGe-WAM``) into the four physical
failure categories defined in ``research/EXPERIMENT_PLAN.md``:

- ``geometry_error``      : grasp/approach 3D offset, depth misestimation, collision
- ``motion_timing``       : premature release, slip, velocity/contact timing error
- ``semantic_confusion``  : wrong target object or color/attribute mismatch
- ``long_horizon_stall``  : stuck between sub-goals or incomplete multi-stage sequence

Produces:
1. Normalized failure-share Markdown table per arm;
2. Publication-ready zero-dependency stacked horizontal bar SVG (Paper Figure 3).

Usage::

    python scripts/failure_taxonomy_summary.py \
        --input fail_annotations.csv \
        --output-md research/reports/fig3_failure_taxonomy.md \
        --output-svg research/reports/fig3_failure_taxonomy.svg
"""

from __future__ import annotations

import argparse
import csv
import html
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

FAILURE_CATEGORIES: tuple[str, ...] = (
    "geometry_error",
    "motion_timing",
    "semantic_confusion",
    "long_horizon_stall",
)

CATEGORY_COLORS: dict[str, str] = {
    "geometry_error": "#2563EB",
    "motion_timing": "#D97706",
    "semantic_confusion": "#DC2626",
    "long_horizon_stall": "#6B7280",
}


@dataclass(frozen=True)
class FailureRecord:
    arm: str
    task: str
    seed: int
    category: str
    note: str = ""


def load_failure_csv(path: Path) -> list[FailureRecord]:
    records: list[FailureRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"arm", "task", "seed", "category"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Failure CSV must include columns {sorted(required)}, got {reader.fieldnames}.")
        for row in reader:
            cat = str(row["category"]).strip()
            if cat not in FAILURE_CATEGORIES:
                raise ValueError(f"Unknown failure category {cat!r}; expected one of {FAILURE_CATEGORIES}.")
            records.append(
                FailureRecord(
                    arm=str(row["arm"]).strip(),
                    task=str(row["task"]).strip(),
                    seed=int(row["seed"]),
                    category=cat,
                    note=str(row.get("note") or "").strip(),
                )
            )
    return records


def summarize_failures(records: Iterable[FailureRecord]) -> dict[str, dict[str, float | int]]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {c: 0 for c in FAILURE_CATEGORIES})
    for r in records:
        counts[r.arm][r.category] += 1

    summary: dict[str, dict[str, float | int]] = {}
    for arm, cat_map in sorted(counts.items()):
        total = sum(cat_map.values())
        entry: dict[str, float | int] = {"total_failures": total}
        for c in FAILURE_CATEGORIES:
            entry[f"{c}_count"] = cat_map[c]
            entry[f"{c}_pct"] = (cat_map[c] / total * 100.0) if total > 0 else 0.0
        summary[arm] = entry
    return summary


def render_failure_markdown(summary: Mapping[str, Mapping[str, float | int]]) -> str:
    lines = [
        "# Failure Taxonomy Breakdown by Representation Arm (Paper Fig 3)",
        "",
        "| Arm | Total Failures | Geometry Error | Motion Timing | Semantic Confusion | Long-Horizon Stall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, st in summary.items():
        lines.append(
            f"| `{arm}` | {int(st['total_failures'])} | "
            f"{st['geometry_error_pct']:.1f}% ({int(st['geometry_error_count'])}) | "
            f"{st['motion_timing_pct']:.1f}% ({int(st['motion_timing_count'])}) | "
            f"{st['semantic_confusion_pct']:.1f}% ({int(st['semantic_confusion_count'])}) | "
            f"{st['long_horizon_stall_pct']:.1f}% ({int(st['long_horizon_stall_count'])}) |"
        )
    lines.append("")
    return "\n".join(lines)


def render_failure_stacked_svg(
    summary: Mapping[str, Mapping[str, float | int]],
    *,
    title: str = "Failure Mode Distribution Across Representation Arms (%)",
    width: int = 760,
) -> str:
    arms = list(summary.keys())
    if not arms:
        raise ValueError("Cannot render SVG for empty failure summary.")
    row_h = 44
    mt, mb, ml, mr = 78, 36, 130, 40
    bar_w = width - ml - mr
    height = mt + len(arms) * row_h + mb

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">{html.escape(title)}</text>',
    ]

    # Top horizontal legend
    lx = ml
    for c in FAILURE_CATEGORIES:
        parts.append(f'<rect x="{lx}" y="44" width="12" height="12" rx="2" fill="{CATEGORY_COLORS[c]}"/>')
        parts.append(f'<text x="{lx + 17}" y="54" font-family="sans-serif" font-size="11" fill="#374151">{html.escape(c)}</text>')
        lx += 148

    for idx, arm in enumerate(arms):
        y = mt + idx * row_h
        parts.append(
            f'<text x="{ml - 12}" y="{y + 20}" text-anchor="end" font-family="sans-serif" font-size="12" font-weight="600" fill="#1F2937">{html.escape(arm)}</text>'
        )
        cur_x = float(ml)
        st = summary[arm]
        for c in FAILURE_CATEGORIES:
            pct = float(st[f"{c}_pct"])
            seg_w = bar_w * (pct / 100.0)
            if seg_w > 0.5:
                parts.append(
                    f'<rect x="{cur_x:.1f}" y="{y + 4}" width="{seg_w:.1f}" height="24" fill="{CATEGORY_COLORS[c]}"/>'
                )
                if pct >= 9.0:
                    parts.append(
                        f'<text x="{cur_x + seg_w / 2:.1f}" y="{y + 20}" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="600" fill="#FFFFFF">{pct:.0f}%</text>'
                    )
                cur_x += seg_w

    parts.append("</svg>")
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--output-svg", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = summarize_failures(load_failure_csv(args.input))
    md = render_failure_markdown(summary)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")
    else:
        print(md)
    if args.output_svg:
        args.output_svg.parent.mkdir(parents=True, exist_ok=True)
        args.output_svg.write_text(render_failure_stacked_svg(summary), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
