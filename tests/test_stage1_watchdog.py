"""Pure-stdlib unit tests for scripts/stage1_watchdog.py (W6-3)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.stage1_watchdog import evaluate_training_health, load_metric_rows


def test_watchdog_passes_healthy_gemo_run() -> None:
    rows = [
        {"step": 5000, "loss": 0.12, "loss_action": 0.048, "gemo_flow_epe": 0.25, "gemo_flow_zero_baseline": 0.80, "grad_norm": 0.4}
        for _ in range(5)
    ]
    res = evaluate_training_health(rows, arm="gemo", ref_action_loss=0.05)
    assert res.verdict == "GO"
    assert not res.kill_reasons


def test_watchdog_kills_collapsed_dino_and_unwired_flow_and_regressed_action() -> None:
    # 1. Collapsed DINO at step 2500
    dino_rows = [{"step": 2500, "loss": 0.4, "dino_pred_std_min": 0.01, "dino_ln_collapse_ratio": 0.05, "dino_cos": 0.08}]
    r_dino = evaluate_training_health(dino_rows, arm="dino")
    assert r_dino.verdict == "KILL"
    assert len(r_dino.kill_reasons) >= 2

    # 2. Unwired flow predicting zeros at step 3000
    flow_rows = [{"step": 3000, "loss": 0.2, "flow_epe": 0.79, "flow_zero_baseline": 0.80}]
    r_flow = evaluate_training_health(flow_rows, arm="flow")
    assert r_flow.verdict == "KILL"
    assert any("zero-baseline" in msg for msg in r_flow.kill_reasons)

    # 3. Action loss regressed >20% vs A0 reference at step 5000
    act_rows = [{"step": 5000, "loss": 0.3, "loss_action": 0.070}]
    r_act = evaluate_training_health(act_rows, arm="depth", ref_action_loss=0.050)
    assert r_act.verdict == "KILL"
    assert any("Action loss regressed" in msg for msg in r_act.kill_reasons)


def test_watchdog_loads_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "metrics.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps({"step": 1000, "loss": 0.5, "loss_action": 0.1}),
                json.dumps({"step": 2000, "loss": float("nan"), "loss_action": 0.1}),
            ]
        ),
        encoding="utf-8",
    )
    rows = load_metric_rows(p)
    res = evaluate_training_health(rows, arm="depth")
    assert res.verdict == "KILL"
    assert any("Non-finite" in msg for msg in res.kill_reasons)
