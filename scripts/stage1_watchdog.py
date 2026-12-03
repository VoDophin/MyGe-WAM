#!/usr/bin/env python3
"""Stage-1 Automated Training Health & Kill-Criteria Watchdog (TASK_CONSTRAINTS §3.2 / W6-3).

Prevents wasting 30k–60k GPU steps on collapsed, unwired, or diverging runs by
auditing training metric logs (CSV or JSONL) against the frozen Kill Criteria
defined in ``research/TASK_CONSTRAINTS.md`` and ``research/stage1_matrix.yaml``:

1. **NaN/Inf Guard**: Any non-finite ``loss``, ``loss_action``, or aux loss -> ``KILL``.
2. **DINO / V-JEPA Collapse Guard (step >= 2000)**:
   - ``pred_std_min < 0.05`` OR ``ln_collapse_ratio < 0.20`` OR ``cos < 0.15`` -> ``KILL``.
3. **Flow Zero-Baseline Guard (step >= 2000)**:
   - ``flow_epe >= 0.95 * flow_zero_baseline`` -> ``KILL`` (head is predicting zeros).
4. **Action Regression Guard (step >= 5000, when A0/B0 reference loss provided)**:
   - ``loss_action > 1.20 * ref_loss_action`` -> ``KILL``.
5. **Grad-Norm Saturation Guard**:
   - ``>= 100`` consecutive logged steps pinned at ``grad_norm >= clip_threshold`` -> ``WARN`` / ``KILL``.

Returns exit code ``0`` for ``GO`` / ``WARN``, and exit code ``2`` for ``KILL``
so cloud training wrappers can stop early automatically!

Usage::

    python scripts/stage1_watchdog.py \
        --log train_metrics.csv \
        --arm dino \
        --ref-action-loss 0.045 \
        --output-json research/reports/watchdog_dino.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class WatchdogThresholds:
    check_aux_after_step: int = 2000
    check_action_after_step: int = 5000
    dino_min_pred_std: float = 0.05
    dino_min_ln_collapse_ratio: float = 0.20
    dino_min_cos: float = 0.15
    flow_max_epe_over_zero: float = 0.95
    max_action_loss_ratio_vs_ref: float = 1.20
    grad_clip_threshold: float = 0.99
    max_consecutive_grad_clips: int = 100
    tail_window: int = 10


@dataclass
class WatchdogVerdict:
    verdict: str  # "GO" | "WARN" | "KILL"
    arm: str
    latest_step: int
    kill_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary_stats: dict[str, float] = field(default_factory=dict)


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def load_metric_rows(path: Path) -> list[dict[str, float]]:
    """Load training step metrics from either CSV or JSONL."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    rows: list[dict[str, float]] = []
    if path.suffix.lower() == ".jsonl" or text.startswith("{"):
        for line in text.splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            parsed = {k: v for k, rv in raw.items() if (v := _to_float(rv)) is not None}
            if parsed:
                rows.append(parsed)
    else:
        with path.open("r", encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle):
                parsed = {k: v for k, rv in raw.items() if (v := _to_float(rv)) is not None}
                if parsed:
                    rows.append(parsed)
    return rows


def evaluate_training_health(
    rows: Sequence[Mapping[str, float]],
    *,
    arm: str = "generic",
    ref_action_loss: float | None = None,
    thresholds: WatchdogThresholds = WatchdogThresholds(),
) -> WatchdogVerdict:
    """Evaluate Kill Criteria over ordered training metric rows."""
    if not rows:
        return WatchdogVerdict(
            verdict="WARN",
            arm=arm,
            latest_step=0,
            warnings=["No metric rows recorded yet."],
        )

    kills: list[str] = []
    warns: list[str] = []

    latest_step = int(rows[-1].get("step", rows[-1].get("global_step", len(rows))))

    # 1. NaN / Inf check across all recent rows
    tail = rows[-max(1, thresholds.tail_window) :]
    for idx, r in enumerate(tail):
        for k, v in r.items():
            if not math.isfinite(v):
                kills.append(f"Non-finite metric '{k}={v}' detected in tail row {idx} (step ~{latest_step}).")
                break

    def _tail_mean(key: str) -> float | None:
        vals = [r[key] for r in tail if key in r and math.isfinite(r[key])]
        return (sum(vals) / len(vals)) if vals else None

    stats: dict[str, float] = {}
    for k in (
        "loss",
        "loss_action",
        "loss_3d",
        "loss_flow",
        "loss_dino",
        "loss_gemo",
        "dino_pred_std_min",
        "dino_pred_std",
        "dino_ln_collapse_ratio",
        "dino_cos",
        "flow_epe",
        "flow_zero_baseline",
        "gemo_flow_epe",
        "gemo_flow_zero_baseline",
        "grad_norm",
    ):
        mv = _tail_mean(k)
        if mv is not None:
            stats[k] = mv

    # 2. DINO / V-JEPA collapse check (step >= 2000)
    if latest_step >= thresholds.check_aux_after_step and arm.lower() in ("dino", "vjepa", "semantic"):
        pstd = stats.get("dino_pred_std_min", stats.get("dino_pred_std"))
        if pstd is not None and pstd < thresholds.dino_min_pred_std:
            kills.append(
                f"Representation collapse at step {latest_step}: pred_std={pstd:.4f} < {thresholds.dino_min_pred_std}."
            )
        ln_cr = stats.get("dino_ln_collapse_ratio")
        if ln_cr is not None and ln_cr < thresholds.dino_min_ln_collapse_ratio:
            kills.append(
                f"Scale-free collapse at step {latest_step}: ln_collapse_ratio={ln_cr:.3f} < {thresholds.dino_min_ln_collapse_ratio}."
            )
        cos_v = stats.get("dino_cos")
        if cos_v is not None and cos_v < thresholds.dino_min_cos:
            kills.append(f"Distillation stalled at step {latest_step}: cos={cos_v:.3f} < {thresholds.dino_min_cos}.")

    # 3. Flow zero-baseline check (step >= 2000)
    if latest_step >= thresholds.check_aux_after_step and arm.lower() in ("flow", "gemo"):
        epe = stats.get("flow_epe", stats.get("gemo_flow_epe"))
        zero_b = stats.get("flow_zero_baseline", stats.get("gemo_flow_zero_baseline"))
        if epe is not None and zero_b is not None and zero_b > 1e-6:
            ratio = epe / zero_b
            stats["flow_epe_over_zero"] = ratio
            if ratio >= thresholds.flow_max_epe_over_zero:
                kills.append(
                    f"Flow head failed zero-baseline gate at step {latest_step}: "
                    f"epe/zero={ratio:.3f} >= {thresholds.flow_max_epe_over_zero} (head outputting near-zeros)."
                )

    # 4. Action loss regression vs A0/B0 reference (step >= 5000)
    if latest_step >= thresholds.check_action_after_step and ref_action_loss is not None and ref_action_loss > 0:
        act = stats.get("loss_action")
        if act is not None:
            ratio = act / ref_action_loss
            stats["action_loss_ratio_vs_ref"] = ratio
            if ratio > thresholds.max_action_loss_ratio_vs_ref:
                kills.append(
                    f"Action loss regressed vs reference at step {latest_step}: "
                    f"{act:.4f} vs ref {ref_action_loss:.4f} (ratio={ratio:.2f} > {thresholds.max_action_loss_ratio_vs_ref})."
                )

    # 5. Consecutive grad-norm saturation
    consec = 0
    max_consec = 0
    for r in rows:
        gn = r.get("grad_norm")
        if gn is not None and gn >= thresholds.grad_clip_threshold:
            consec += 1
            if consec > max_consec:
                max_consec = consec
        else:
            consec = 0
    if max_consec >= thresholds.max_consecutive_grad_clips:
        warns.append(
            f"Grad norm saturated (>= {thresholds.grad_clip_threshold}) for {max_consec} consecutive logged steps."
        )

    verdict = "KILL" if kills else ("WARN" if warns else "GO")
    return WatchdogVerdict(
        verdict=verdict,
        arm=arm,
        latest_step=latest_step,
        kill_reasons=kills,
        warnings=warns,
        summary_stats=stats,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True, help="CSV or JSONL training metrics log.")
    parser.add_argument("--arm", type=str, default="generic", help="Arm type: depth | flow | dino | vjepa | gemo | A0 | B0.")
    parser.add_argument("--ref-action-loss", type=float, default=None, help="A0/B0 action loss at same step for regression check.")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    rows = load_metric_rows(args.log)
    res = evaluate_training_health(rows, arm=args.arm, ref_action_loss=args.ref_action_loss)
    payload = {
        "verdict": res.verdict,
        "arm": res.arm,
        "latest_step": res.latest_step,
        "kill_reasons": res.kill_reasons,
        "warnings": res.warnings,
        "summary_stats": res.summary_stats,
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    return 2 if res.verdict == "KILL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
