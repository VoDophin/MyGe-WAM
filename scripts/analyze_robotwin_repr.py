#!/usr/bin/env python3
"""Paired statistical & task-taxonomy diagnostic analyzer for RoboTwin 2.0 WAM arms.

Answers the core research question of ``vla-repr`` / ``MyGe-WAM``:
    "When replacing pixel/video prediction with 3D geometry (DA3), 2D motion
    (CoTracker3), or semantics (DINOv3), WHERE does policy capability shift,
    and WHAT is gained vs. sacrificed?"

Features (zero external dependencies — pure Python stdlib):
1. Loads episode-level binary outcomes (task, seed, success) from either:
   - a unified CSV (``arm,domain,task,seed,success``), or
   - a RoboTwin ``eval_result/`` directory tree (``<task>/.../log.txt`` or ``_result.txt``).
2. Computes Wilson 95% confidence intervals and exact two-sided **McNemar's test**
   on seed-aligned episode pairs (``arm_A`` vs ``arm_B``).
3. Groups RoboTwin 2.0 tasks along **capability taxonomy axes**
   (``precision_grasp``, ``bimanual_coord``, ``depth_occlusion``, ``dynamic_motion``,
   ``articulation_rot``, ``long_horizon``) to reveal representation specialization.
4. Automatically surfaces **specialization anomalies** (tasks where ``LV0 > flow``,
   ``flow > LV0``, or any aux arm matches/beats ``B0``).
5. When both ``demo_clean`` and ``demo_randomized`` domains are present, computes
   **OOD Retention Ratio** (``SR_ood / SR_clean``) to test Appearance Invariance.

Usage::

    python scripts/analyze_robotwin_repr.py \
        --input eval_episodes.csv \
        --baseline B0 \
        --output-md research/reports/robotwin_diagnostic.md \
        --output-csv research/reports/task_table_paired.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


# ---------------------------------------------------------------------------
# RoboTwin 2.0 capability taxonomy (keyword-mapped, extensible via JSON)
# ---------------------------------------------------------------------------

DEFAULT_TASK_TAXONOMY_RULES: dict[str, tuple[str, ...]] = {
    "precision_grasp": (
        "needle",
        "peg",
        "screw",
        "pen",
        "chopstick",
        "bottle",
        "cup",
        "mug",
        "ring",
        "plug",
        "usb",
        "insert",
        "click",
        "press",
        "button",
        "stamp",
    ),
    "bimanual_coord": (
        "handover",
        "dual",
        "two",
        "both",
        "lift_pot",
        "pot",
        "tray",
        "shoes",
        "dump",
        "pour",
        "fold",
        "hang",
        "transfer",
        "exchange",
    ),
    "depth_occlusion": (
        "stack",
        "cabinet",
        "drawer",
        "shelf",
        "box",
        "container",
        "basket",
        "oven",
        "microwave",
        "fridge",
        "under",
        "inside",
        "place_into",
        "put_in",
    ),
    "dynamic_motion": (
        "hammer",
        "beat",
        "hit",
        "sweep",
        "wipe",
        "push",
        "slide",
        "throw",
        "roll",
        "shake",
        "stir",
        "bell",
        "drum",
        "hockey",
    ),
    "articulation_rot": (
        "rotate",
        "turn",
        "open",
        "close",
        "flip",
        "adjust",
        "valve",
        "knob",
        "faucet",
        "laptop",
        "lid",
        "cap",
        "door",
    ),
    "long_horizon": (
        "blocks_ranking",
        "sort",
        "arrange",
        "organize",
        "clean",
        "serve",
        "make",
        "assemble",
        "pyramid",
        "tower",
        "three",
    ),
}


@dataclass(frozen=True)
class EpisodeOutcome:
    arm: str
    domain: str
    task: str
    seed: int
    success: bool


@dataclass(frozen=True)
class McNemarResult:
    n_paired: int
    both_pass: int
    a_only: int  # arm_a passed, arm_b failed
    b_only: int  # arm_a failed, arm_b passed
    both_fail: int
    delta_pp: float  # (rate_a - rate_b) * 100
    p_value: float


def classify_task(
    task_name: str,
    rules: Mapping[str, Sequence[str]] = DEFAULT_TASK_TAXONOMY_RULES,
    overrides: Mapping[str, Sequence[str]] | None = None,
) -> tuple[str, ...]:
    """Assign one or more capability tags to a RoboTwin task name."""
    if overrides and task_name in overrides:
        tags = tuple(overrides[task_name])
        return tags if tags else ("general",)
    lowered = task_name.lower()
    matched = [axis for axis, keywords in rules.items() if any(kw in lowered for kw in keywords)]
    return tuple(matched) if matched else ("general",)


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_test(a_outcomes: Sequence[bool], b_outcomes: Sequence[bool]) -> McNemarResult:
    """Exact two-sided McNemar test on paired binary outcomes (stdlib only)."""
    if len(a_outcomes) != len(b_outcomes):
        raise ValueError(f"Paired outcomes length mismatch: {len(a_outcomes)} vs {len(b_outcomes)}.")
    n = len(a_outcomes)
    both_pass = sum(1 for a, b in zip(a_outcomes, b_outcomes) if a and b)
    a_only = sum(1 for a, b in zip(a_outcomes, b_outcomes) if a and not b)
    b_only = sum(1 for a, b in zip(a_outcomes, b_outcomes) if not a and b)
    both_fail = n - both_pass - a_only - b_only

    discordant = a_only + b_only
    if discordant == 0:
        p_val = 1.0
    elif discordant <= 1000:
        k = min(a_only, b_only)
        # Exact two-sided binomial p-value with p=0.5
        tail = sum(math.comb(discordant, i) for i in range(0, k + 1)) * (0.5**discordant)
        p_val = min(1.0, 2.0 * tail)
    else:
        # Continuity-corrected chi-square normal approximation for very large N
        chi2 = ((abs(a_only - b_only) - 1.0) ** 2) / discordant
        p_val = math.erfc(math.sqrt(chi2 / 2.0))

    rate_a = (both_pass + a_only) / n if n > 0 else 0.0
    rate_b = (both_pass + b_only) / n if n > 0 else 0.0
    return McNemarResult(
        n_paired=n,
        both_pass=both_pass,
        a_only=a_only,
        b_only=b_only,
        both_fail=both_fail,
        delta_pp=(rate_a - rate_b) * 100.0,
        p_value=p_val,
    )


def load_episodes_csv(path: Path) -> list[EpisodeOutcome]:
    """Load episode outcomes from CSV with columns: arm,domain,task,seed,success."""
    outcomes: list[EpisodeOutcome] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"arm", "task", "seed", "success"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"CSV must include columns {sorted(required)}, got {reader.fieldnames}.")
        for row in reader:
            raw_succ = str(row["success"]).strip().lower()
            if raw_succ in ("1", "true", "pass", "yes", "success"):
                succ = True
            elif raw_succ in ("0", "false", "fail", "no", "failure"):
                succ = False
            else:
                raise ValueError(f"Unrecognized success value: {row['success']!r}")
            outcomes.append(
                EpisodeOutcome(
                    arm=str(row["arm"]).strip(),
                    domain=str(row.get("domain") or "demo_clean").strip(),
                    task=str(row["task"]).strip(),
                    seed=int(row["seed"]),
                    success=succ,
                )
            )
    return outcomes


def load_robotwin_eval_dir(root: Path, *, arm: str, domain: str, tag_filter: str | None = None) -> list[EpisodeOutcome]:
    """Parse RoboTwin ``eval_result/<task>/.../<tag>/_result.txt`` into EpisodeOutcome rows.

    Expects lines containing ``0`` or ``1`` (one per seed) or ``seed,success`` pairs.
    """
    outcomes: list[EpisodeOutcome] = []
    for result_file in sorted(root.rglob("_result.txt")):
        rel = result_file.relative_to(root)
        parts = rel.parts
        if len(parts) < 2:
            continue
        if tag_filter and tag_filter not in parts:
            continue
        task = parts[0]
        seed_idx = 0
        for raw_line in result_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line in ("0", "1"):
                outcomes.append(
                    EpisodeOutcome(arm=arm, domain=domain, task=task, seed=seed_idx, success=(line == "1"))
                )
                seed_idx += 1
            elif "," in line:
                left, right = [s.strip() for s in line.split(",", 1)]
                if left.isdigit() and right in ("0", "1"):
                    outcomes.append(
                        EpisodeOutcome(arm=arm, domain=domain, task=task, seed=int(left), success=(right == "1"))
                    )
    return outcomes


def analyze_outcomes(
    outcomes: Iterable[EpisodeOutcome],
    *,
    baseline: str = "B0",
    taxonomy_overrides: Mapping[str, Sequence[str]] | None = None,
) -> dict:
    """Compute overall, per-task, paired McNemar, taxonomy, specialization, and OOD stats."""
    rows = list(outcomes)
    if not rows:
        raise ValueError("No episode outcomes provided.")

    domains = sorted({r.domain for r in rows})
    arms = sorted({r.arm for r in rows})
    tasks = sorted({r.task for r in rows})

    # Index: (domain, arm, task, seed) -> success
    by_key: dict[tuple[str, str, str, int], bool] = {}
    by_dom_arm: dict[tuple[str, str], list[EpisodeOutcome]] = defaultdict(list)
    by_dom_arm_task: dict[tuple[str, str, str], list[EpisodeOutcome]] = defaultdict(list)

    for r in rows:
        by_key[(r.domain, r.arm, r.task, r.seed)] = r.success
        by_dom_arm[(r.domain, r.arm)].append(r)
        by_dom_arm_task[(r.domain, r.arm, r.task)].append(r)

    overall: dict[str, dict[str, dict]] = {}
    paired_vs_baseline: dict[str, dict[str, McNemarResult]] = {}
    taxonomy_summary: dict[str, dict[str, dict[str, dict]]] = {}
    per_task_rates: dict[str, dict[str, dict[str, float]]] = {}
    specializations: dict[str, dict[str, list[dict]]] = {}

    for dom in domains:
        overall[dom] = {}
        paired_vs_baseline[dom] = {}
        per_task_rates[dom] = {t: {} for t in tasks}

        for arm in arms:
            arm_rows = by_dom_arm.get((dom, arm), [])
            if not arm_rows:
                continue
            succ = sum(1 for r in arm_rows if r.success)
            tot = len(arm_rows)
            ci_lo, ci_hi = wilson_ci_95(succ, tot)
            overall[dom][arm] = {
                "successes": succ,
                "total": tot,
                "rate_pct": (succ / tot) * 100.0,
                "ci95_lo_pct": ci_lo * 100.0,
                "ci95_hi_pct": ci_hi * 100.0,
            }

            for t in tasks:
                t_rows = by_dom_arm_task.get((dom, arm, t), [])
                if t_rows:
                    per_task_rates[dom][t][arm] = (sum(1 for r in t_rows if r.success) / len(t_rows)) * 100.0

        # Paired McNemar against baseline
        if baseline in overall[dom]:
            base_keys = {(r.task, r.seed): r.success for r in by_dom_arm[(dom, baseline)]}
            for arm in arms:
                if arm == baseline or arm not in overall[dom]:
                    continue
                arm_keys = {(r.task, r.seed): r.success for r in by_dom_arm[(dom, arm)]}
                shared = sorted(set(base_keys) & set(arm_keys))
                if shared:
                    paired_vs_baseline[dom][arm] = exact_mcnemar_test(
                        [arm_keys[k] for k in shared],
                        [base_keys[k] for k in shared],
                    )

        # Taxonomy breakdown
        axis_buckets: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
        for arm in arms:
            for r in by_dom_arm.get((dom, arm), []):
                for axis in classify_task(r.task, overrides=taxonomy_overrides):
                    axis_buckets[axis][arm].append(r.success)
        taxonomy_summary[dom] = {}
        for axis, arm_map in sorted(axis_buckets.items()):
            taxonomy_summary[dom][axis] = {}
            for arm, flags in sorted(arm_map.items()):
                taxonomy_summary[dom][axis][arm] = {
                    "n": len(flags),
                    "rate_pct": (sum(1 for f in flags if f) / len(flags)) * 100.0 if flags else 0.0,
                }

        # Specialization discovery: pairwise arm advantages (>= +5pp)
        spec_dom: dict[str, list[dict]] = {}
        for i, arm_a in enumerate(arms):
            for arm_b in arms[i + 1 :]:
                a_wins, b_wins = [], []
                for t in tasks:
                    ra = per_task_rates[dom][t].get(arm_a)
                    rb = per_task_rates[dom][t].get(arm_b)
                    if ra is None or rb is None:
                        continue
                    diff = ra - rb
                    if diff >= 5.0:
                        a_wins.append({"task": t, arm_a: ra, arm_b: rb, "delta_pp": diff})
                    elif diff <= -5.0:
                        b_wins.append({"task": t, arm_a: ra, arm_b: rb, "delta_pp": -diff})
                if a_wins:
                    spec_dom[f"{arm_a}_over_{arm_b}"] = sorted(a_wins, key=lambda d: -d["delta_pp"])
                if b_wins:
                    spec_dom[f"{arm_b}_over_{arm_a}"] = sorted(b_wins, key=lambda d: -d["delta_pp"])
        specializations[dom] = spec_dom

    # OOD retention (demo_clean vs demo_randomized)
    ood_retention: dict[str, dict] = {}
    if "demo_clean" in overall and "demo_randomized" in overall:
        for arm in arms:
            c = overall["demo_clean"].get(arm)
            r = overall["demo_randomized"].get(arm)
            if c and r and c["rate_pct"] > 0:
                ood_retention[arm] = {
                    "clean_pct": c["rate_pct"],
                    "randomized_pct": r["rate_pct"],
                    "drop_pp": c["rate_pct"] - r["rate_pct"],
                    "retention_ratio": r["rate_pct"] / c["rate_pct"],
                }

    return {
        "domains": domains,
        "arms": arms,
        "tasks": tasks,
        "baseline": baseline,
        "overall": overall,
        "paired_vs_baseline": paired_vs_baseline,
        "taxonomy": taxonomy_summary,
        "per_task_rates": per_task_rates,
        "specializations": specializations,
        "ood_retention": ood_retention,
    }


def render_markdown_report(analysis: dict) -> str:
    """Format analysis dictionary as a concise, publication-ready Markdown report."""
    lines: list[str] = [
        "# RoboTwin 2.0 Representation Diagnostic Report",
        "",
        f"- Baseline arm: `{analysis['baseline']}`",
        f"- Domains: {', '.join(analysis['domains'])}",
        f"- Arms: {', '.join(analysis['arms'])}",
        f"- Tasks: {len(analysis['tasks'])}",
        "",
    ]

    for dom in analysis["domains"]:
        lines.append(f"## Domain: `{dom}`")
        lines.append("")
        lines.append("| Arm | Success / Total | SR (%) | 95% Wilson CI | Δ vs Baseline (paired) | McNemar p-value |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for arm in analysis["arms"]:
            s = analysis["overall"][dom].get(arm)
            if not s:
                continue
            mc = analysis["paired_vs_baseline"][dom].get(arm)
            delta_str = f"{mc.delta_pp:+.2f}pp (n={mc.n_paired})" if mc else "—"
            p_str = f"{mc.p_value:.3e}" if mc else "—"
            lines.append(
                f"| `{arm}` | {s['successes']}/{s['total']} | **{s['rate_pct']:.2f}%** | "
                f"[{s['ci95_lo_pct']:.2f}, {s['ci95_hi_pct']:.2f}] | {delta_str} | {p_str} |"
            )
        lines.append("")

        lines.append(f"### Capability Taxonomy Breakdown (`{dom}`)")
        lines.append("")
        header = "| Capability Axis | " + " | ".join(f"`{a}`" for a in analysis["arms"]) + " |"
        sep = "|---|" + "|".join("---:" for _ in analysis["arms"]) + "|"
        lines.extend([header, sep])
        for axis, arm_map in analysis["taxonomy"][dom].items():
            cells = [
                f"{arm_map[a]['rate_pct']:.1f}% (n={arm_map[a]['n']})" if a in arm_map else "—"
                for a in analysis["arms"]
            ]
            lines.append(f"| `{axis}` | " + " | ".join(cells) + " |")
        lines.append("")

        specs = analysis["specializations"][dom]
        if specs:
            lines.append(f"### Top Task Specializations (`{dom}`, ≥ 5pp gap)")
            lines.append("")
            for pair_name, wins in specs.items():
                top_str = ", ".join(f"`{w['task']}` (+{w['delta_pp']:.1f}pp)" for w in wins[:5])
                lines.append(f"- **{pair_name}** ({len(wins)} tasks): {top_str}")
            lines.append("")

    if analysis["ood_retention"]:
        lines.append("## OOD Appearance-Invariance Retention (`demo_clean` → `demo_randomized`)")
        lines.append("")
        lines.append("| Arm | Clean SR (%) | Randomized SR (%) | Drop (pp) | Retention Ratio |")
        lines.append("|---|---:|---:|---:|---:|")
        for arm, stats in analysis["ood_retention"].items():
            lines.append(
                f"| `{arm}` | {stats['clean_pct']:.2f}% | {stats['randomized_pct']:.2f}% | "
                f"{stats['drop_pp']:+.2f}pp | **{stats['retention_ratio']:.3f}** |"
            )
        lines.append("")

    return "\n".join(lines)


def write_per_task_csv(analysis: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arms = analysis["arms"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["domain", "task", "taxonomy", *arms])
        for dom in analysis["domains"]:
            for task in analysis["tasks"]:
                tags = ";".join(classify_task(task))
                vals = [
                    f"{analysis['per_task_rates'][dom][task][a]:.2f}"
                    if a in analysis["per_task_rates"][dom][task]
                    else ""
                    for a in arms
                ]
                writer.writerow([dom, task, tags, *vals])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Unified episode CSV file.")
    parser.add_argument("--baseline", default="B0", help="Baseline arm name for paired McNemar tests.")
    parser.add_argument("--taxonomy-json", type=Path, default=None, help="Optional JSON mapping task -> [axes].")
    parser.add_argument("--output-md", type=Path, default=None, help="Write Markdown report here.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Write per-task summary CSV here.")
    args = parser.parse_args(argv)

    overrides = json.loads(args.taxonomy_json.read_text(encoding="utf-8")) if args.taxonomy_json else None
    outcomes = load_episodes_csv(args.input)
    analysis = analyze_outcomes(outcomes, baseline=args.baseline, taxonomy_overrides=overrides)
    report = render_markdown_report(analysis)

    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(report, encoding="utf-8")
    else:
        print(report)

    if args.output_csv:
        write_per_task_csv(analysis, args.output_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
