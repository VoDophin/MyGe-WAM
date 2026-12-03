"""Pure-stdlib unit tests for scripts/analyze_robotwin_repr.py."""

from __future__ import annotations

import csv
from pathlib import Path

from scripts.analyze_robotwin_repr import (
    EpisodeOutcome,
    analyze_outcomes,
    classify_task,
    exact_mcnemar_test,
    load_episodes_csv,
    load_robotwin_eval_dir,
    render_markdown_report,
    wilson_ci_95,
    write_per_task_csv,
)


def test_exact_mcnemar_test_known_cases() -> None:
    # Identical outcomes -> p = 1.0, delta = 0
    res_same = exact_mcnemar_test([True, False, True, False], [True, False, True, False])
    assert res_same.p_value == 1.0
    assert res_same.delta_pp == 0.0

    # 10 discordant pairs all favoring A -> 2 * (0.5 ** 10) = 1/512
    a = [True] * 10
    b = [False] * 10
    res_sig = exact_mcnemar_test(a, b)
    assert abs(res_sig.p_value - (2.0 * (0.5**10))) < 1e-12
    assert res_sig.delta_pp == 100.0
    assert res_sig.a_only == 10 and res_sig.b_only == 0


def test_wilson_ci_bounds() -> None:
    lo, hi = wilson_ci_95(80, 100)
    assert 0.70 < lo < 0.80 < hi < 0.88
    assert wilson_ci_95(0, 0) == (0.0, 0.0)


def test_classify_task_axes() -> None:
    assert "bimanual_coord" in classify_task("handover_block")
    assert "depth_occlusion" in classify_task("stack_bowls_three")
    assert "dynamic_motion" in classify_task("beat_block_hammer")
    assert classify_task("completely_unknown_xyz") == ("general",)
    assert classify_task("custom_task", overrides={"custom_task": ["precision_grasp"]}) == ("precision_grasp",)


def test_end_to_end_analysis_and_ood_retention(tmp_path: Path) -> None:
    csv_path = tmp_path / "episodes.csv"
    rows = []
    # Construct synthetic paired episodes:
    # - demo_clean: B0=90%, LV0=80%, flow=70% (but flow beats LV0 on beat_block_hammer!)
    # - demo_randomized: B0 drops sharply to 45% (retention 0.5), LV0 holds 68% (retention 0.85)
    for seed in range(20):
        # stack_blocks (depth_occlusion)
        rows.append(("B0", "demo_clean", "stack_blocks", seed, int(seed < 18)))
        rows.append(("LV0", "demo_clean", "stack_blocks", seed, int(seed < 18)))
        rows.append(("flow", "demo_clean", "stack_blocks", seed, int(seed < 12)))
        # beat_block_hammer (dynamic_motion)
        rows.append(("B0", "demo_clean", "beat_block_hammer", seed, int(seed < 18)))
        rows.append(("LV0", "demo_clean", "beat_block_hammer", seed, int(seed < 14)))
        rows.append(("flow", "demo_clean", "beat_block_hammer", seed, int(seed < 16)))
        # OOD demo_randomized
        rows.append(("B0", "demo_randomized", "stack_blocks", seed, int(seed < 9)))
        rows.append(("LV0", "demo_randomized", "stack_blocks", seed, int(seed < 14)))

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "domain", "task", "seed", "success"])
        writer.writerows(rows)

    outcomes = load_episodes_csv(csv_path)
    analysis = analyze_outcomes(outcomes, baseline="B0")

    assert abs(analysis["overall"]["demo_clean"]["B0"]["rate_pct"] - 90.0) < 1e-6
    assert abs(analysis["overall"]["demo_clean"]["LV0"]["rate_pct"] - 80.0) < 1e-6
    assert abs(analysis["overall"]["demo_clean"]["flow"]["rate_pct"] - 70.0) < 1e-6

    # Specialization check: flow beats LV0 on beat_block_hammer by +10pp
    specs = analysis["specializations"]["demo_clean"]
    assert any(w["task"] == "beat_block_hammer" for w in specs["flow_over_LV0"])
    assert any(w["task"] == "stack_blocks" for w in specs["LV0_over_flow"])

    # OOD retention check: LV0 retention > B0 retention
    assert analysis["ood_retention"]["LV0"]["retention_ratio"] > analysis["ood_retention"]["B0"]["retention_ratio"]

    md = render_markdown_report(analysis)
    assert "McNemar p-value" in md
    assert "OOD Appearance-Invariance Retention" in md

    out_csv = tmp_path / "summary.csv"
    write_per_task_csv(analysis, out_csv)
    assert out_csv.is_file()
    assert "stack_blocks" in out_csv.read_text(encoding="utf-8")


def test_load_robotwin_eval_dir(tmp_path: Path) -> None:
    res_dir = tmp_path / "adjust_bottle" / "openwam2robotwin_interface" / "demo_clean" / "flow60k_clean"
    res_dir.mkdir(parents=True)
    (res_dir / "_result.txt").write_text("1\n0\n1\n", encoding="utf-8")

    loaded = load_robotwin_eval_dir(tmp_path, arm="flow", domain="demo_clean", tag_filter="flow60k_clean")
    assert loaded == [
        EpisodeOutcome(arm="flow", domain="demo_clean", task="adjust_bottle", seed=0, success=True),
        EpisodeOutcome(arm="flow", domain="demo_clean", task="adjust_bottle", seed=1, success=False),
        EpisodeOutcome(arm="flow", domain="demo_clean", task="adjust_bottle", seed=2, success=True),
    ]
