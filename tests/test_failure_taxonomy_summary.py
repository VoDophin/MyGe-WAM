"""Pure-stdlib unit tests for scripts/failure_taxonomy_summary.py (W5-2)."""

from __future__ import annotations

import csv
from pathlib import Path

from scripts.failure_taxonomy_summary import (
    load_failure_csv,
    render_failure_markdown,
    render_failure_stacked_svg,
    summarize_failures,
)


def test_failure_taxonomy_end_to_end(tmp_path: Path) -> None:
    p = tmp_path / "fails.csv"
    with p.open("w", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        w.writerow(["arm", "task", "seed", "category", "note"])
        w.writerow(["LV0", "beat_block_hammer", 1, "motion_timing", "late strike"])
        w.writerow(["LV0", "beat_block_hammer", 2, "motion_timing", "missed contact"])
        w.writerow(["LV0", "stack_blocks", 3, "geometry_error", "offset"])
        w.writerow(["LV0", "blocks_ranking", 4, "long_horizon_stall", "stalled"])
        w.writerow(["flow", "stack_blocks", 1, "geometry_error", "depth miss"])
        w.writerow(["flow", "stack_blocks", 2, "geometry_error", "depth miss"])
        w.writerow(["flow", "stack_blocks", 3, "geometry_error", "depth miss"])
        w.writerow(["flow", "handover", 4, "semantic_confusion", "wrong block"])

    recs = load_failure_csv(p)
    summ = summarize_failures(recs)
    assert abs(summ["LV0"]["motion_timing_pct"] - 50.0) < 1e-9
    assert abs(summ["flow"]["geometry_error_pct"] - 75.0) < 1e-9
    md = render_failure_markdown(summ)
    assert "`LV0`" in md and "75.0% (3)" in md
    svg = render_failure_stacked_svg(summ)
    assert svg.startswith("<svg ") and svg.endswith("</svg>") and "geometry_error" in svg
