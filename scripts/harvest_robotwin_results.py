#!/usr/bin/env python3
"""Multi-tag RoboTwin 2.0 eval_result harvester & coverage auditor (Stage 0 E0.1).

Directly solves the missing ``task_table_final.csv`` gap documented in
``PROJECT_OVERVIEW.md``:
- Parses one or more RoboTwin ``eval_result/`` roots and merges split worker
  tags (e.g. ``eval50_w0,eval50_w1,eval50_w2,eval50_w3,sm_B0_next10`` for B0,
  or ``full50_LV0DG_w0,full50_LV0DG_w1`` for LV0) into a single canonical
  episode CSV (``arm,domain,task,seed,success``).
- Detects and reports duplicate (task, seed) conflicts, missing tasks, and
  incomplete seed counts (< expected seeds per task).
- Optionally pipes directly into ``scripts/analyze_robotwin_repr.py`` to emit
  the paired McNemar & 6-axis capability Markdown report in one command!

Usage example (on pro6000 / 5880 or merged local folder)::

    python scripts/harvest_robotwin_results.py \
        --spec B0:demo_clean:/data/ganzhiwen/openwam_eval/RoboTwin/eval_result:eval50_w0,eval50_w1,eval50_w2,eval50_w3,sm_B0_next10 \
        --spec LV0:demo_clean:/data/ganzhiwen/openwam_eval/RoboTwin/eval_result:full50_LV0DG_w0,full50_LV0DG_w1 \
        --spec flow:demo_clean:/mnt/sdb/.../RoboTwin/eval_result:flow60k_clean \
        --spec dino:demo_clean:/mnt/sdb/.../RoboTwin/eval_result:dino20k_clean \
        --output-csv research/reports/episodes_all.csv \
        --analyze-md research/reports/stage0_e01_diagnostic.md \
        --task-table-csv research/reports/task_table_final.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_robotwin_repr import (
    EpisodeOutcome,
    analyze_outcomes,
    load_robotwin_eval_dir,
    render_markdown_report,
    write_per_task_csv,
)


@dataclass(frozen=True)
class HarvestSpec:
    arm: str
    domain: str
    root: Path
    tags: tuple[str, ...]


def parse_harvest_spec(raw: str) -> HarvestSpec:
    """Parse ``arm:domain:root_path:tag1,tag2,...`` (handles Windows drive colons)."""
    parts = raw.split(":")
    if len(parts) < 4:
        raise ValueError(
            f"Harvest spec must be 'arm:domain:root_path:tag1,tag2', got {raw!r}."
        )
    arm = parts[0].strip()
    domain = parts[1].strip()
    tags_raw = parts[-1].strip()
    root_str = ":".join(parts[2:-1]).strip()
    tags = tuple(t.strip() for t in tags_raw.split(",") if t.strip())
    return HarvestSpec(arm=arm, domain=domain, root=Path(root_str), tags=tags)


def harvest_specs(
    specs: Sequence[HarvestSpec],
    *,
    expected_seeds_per_task: int = 100,
) -> tuple[list[EpisodeOutcome], dict]:
    """Harvest & deduplicate episodes across multi-tag specs and emit a coverage audit."""
    merged: dict[tuple[str, str, str, int], EpisodeOutcome] = {}
    conflicts: list[dict] = []

    for spec in specs:
        tag_list = spec.tags if spec.tags else (None,)
        for tag in tag_list:
            rows = load_robotwin_eval_dir(spec.root, arm=spec.arm, domain=spec.domain, tag_filter=tag)
            for r in rows:
                key = (r.arm, r.domain, r.task, r.seed)
                prev = merged.get(key)
                if prev is not None and prev.success != r.success:
                    conflicts.append(
                        {
                            "arm": r.arm,
                            "domain": r.domain,
                            "task": r.task,
                            "seed": r.seed,
                            "prev": prev.success,
                            "new": r.success,
                            "tag": tag,
                        }
                    )
                merged[key] = r

    outcomes = sorted(merged.values(), key=lambda r: (r.domain, r.arm, r.task, r.seed))

    # Coverage audit
    by_dom_arm_task: dict[tuple[str, str], dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    for r in outcomes:
        by_dom_arm_task[(r.domain, r.arm)][r.task].add(r.seed)

    coverage: dict[str, dict] = {}
    for (dom, arm), task_map in sorted(by_dom_arm_task.items()):
        incomplete = {
            t: len(seeds) for t, seeds in sorted(task_map.items()) if len(seeds) != expected_seeds_per_task
        }
        coverage[f"{dom}/{arm}"] = {
            "num_tasks": len(task_map),
            "total_episodes": sum(len(s) for s in task_map.values()),
            "incomplete_tasks": incomplete,
        }

    audit = {
        "total_episodes": len(outcomes),
        "conflict_count": len(conflicts),
        "conflicts": conflicts[:20],
        "expected_seeds_per_task": expected_seeds_per_task,
        "coverage": coverage,
    }
    return outcomes, audit


def write_episodes_csv(outcomes: Sequence[EpisodeOutcome], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "domain", "task", "seed", "success"])
        for r in outcomes:
            writer.writerow([r.arm, r.domain, r.task, r.seed, int(r.success)])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec",
        action="append",
        required=True,
        help="Repeatable 'arm:domain:root_path:tag1,tag2' harvest specification.",
    )
    parser.add_argument("--expected-seeds", type=int, default=100)
    parser.add_argument("--baseline", type=str, default="B0")
    parser.add_argument("--taxonomy-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, required=True, help="Canonical episode CSV output.")
    parser.add_argument("--audit-json", type=Path, default=None, help="Optional coverage audit JSON.")
    parser.add_argument("--analyze-md", type=Path, default=None, help="Optional immediate Markdown diagnostic report.")
    parser.add_argument("--task-table-csv", type=Path, default=None, help="Optional per-task SR summary CSV.")
    args = parser.parse_args(argv)

    specs = [parse_harvest_spec(s) for s in args.spec]
    outcomes, audit = harvest_specs(specs, expected_seeds_per_task=args.expected_seeds)
    write_episodes_csv(outcomes, args.output_csv)

    print(json.dumps(audit, indent=2))
    if args.audit_json:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    if (args.analyze_md or args.task_table_csv) and outcomes:
        overrides = json.loads(args.taxonomy_json.read_text(encoding="utf-8")) if args.taxonomy_json else None
        if isinstance(overrides, dict):
            overrides = {k: v for k, v in overrides.items() if not k.startswith("_")}
        analysis = analyze_outcomes(outcomes, baseline=args.baseline, taxonomy_overrides=overrides)
        if args.analyze_md:
            args.analyze_md.parent.mkdir(parents=True, exist_ok=True)
            args.analyze_md.write_text(render_markdown_report(analysis), encoding="utf-8")
        if args.task_table_csv:
            write_per_task_csv(analysis, args.task_table_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
