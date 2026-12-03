"""Pure-stdlib unit tests for scripts/harvest_robotwin_results.py (Stage 0 E0.1)."""

from __future__ import annotations

from pathlib import Path

from scripts.harvest_robotwin_results import (
    harvest_specs,
    parse_harvest_spec,
    write_episodes_csv,
)


def test_parse_harvest_spec_handles_windows_drive_paths() -> None:
    s = parse_harvest_spec(r"B0:demo_clean:D:\eval\RoboTwin\eval_result:eval50_w0,sm_B0_next10")
    assert s.arm == "B0"
    assert s.domain == "demo_clean"
    assert str(s.root) == r"D:\eval\RoboTwin\eval_result"
    assert s.tags == ("eval50_w0", "sm_B0_next10")


def test_multi_tag_harvest_merges_and_audits(tmp_path: Path) -> None:
    # Simulate split worker tags: eval50_w0 has taskA, sm_B0_next10 has taskB
    d1 = tmp_path / "stack_blocks_three" / "openwam2robotwin_interface" / "demo_clean" / "eval50_w0"
    d2 = tmp_path / "beat_block_hammer" / "openwam2robotwin_interface" / "demo_clean" / "sm_B0_next10"
    d3 = tmp_path / "stack_blocks_three" / "openwam2robotwin_interface" / "demo_clean" / "full50_LV0DG_w0"
    for d in (d1, d2, d3):
        d.mkdir(parents=True)
    (d1 / "_result.txt").write_text("1\n1\n0\n", encoding="utf-8")
    (d2 / "_result.txt").write_text("1\n0\n1\n", encoding="utf-8")
    (d3 / "_result.txt").write_text("1\n0\n0\n", encoding="utf-8")

    specs = [
        parse_harvest_spec(f"B0:demo_clean:{tmp_path}:eval50_w0,sm_B0_next10"),
        parse_harvest_spec(f"LV0:demo_clean:{tmp_path}:full50_LV0DG_w0"),
    ]
    outcomes, audit = harvest_specs(specs, expected_seeds_per_task=3)
    assert audit["total_episodes"] == 9
    assert audit["conflict_count"] == 0
    assert audit["coverage"]["demo_clean/B0"]["num_tasks"] == 2
    assert audit["coverage"]["demo_clean/B0"]["incomplete_tasks"] == {}
    assert audit["coverage"]["demo_clean/LV0"]["num_tasks"] == 1

    out_csv = tmp_path / "harvested.csv"
    write_episodes_csv(outcomes, out_csv)
    assert out_csv.is_file()
    assert "stack_blocks_three" in out_csv.read_text(encoding="utf-8")
