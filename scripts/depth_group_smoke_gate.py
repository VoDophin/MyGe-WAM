"""T8: depth-group 50-step smoke gate ``[GATE]``.

Runs the official training path for N steps with the depth-group arm live and
produces the report a human signs off before the full run is allowed to start.

Gate criteria (V4 + §6 S4):

1. **no NaN / Inf** in any loss term, ever;
2. **teacher cost** — the frozen DA3 forward must not eat more than 50% of the
   step time (otherwise distillation dominates the budget);
3. **no OOM** — an out-of-memory abort fails the gate with a clear message
   rather than a bare CUDA error;
4. **throughput + peak memory** recorded for the report (informational).

Usage::

    python scripts/depth_group_smoke_gate.py --steps 50 --arm lv0 \
        --output depth_group_ws/smoke/lv0.json

Exit code is 0 only when every criterion passes.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("depth_group_smoke_gate")

#: V4 / §6 S4: teacher forward may not exceed this fraction of step time.
MAX_TEACHER_FRACTION = 0.5
#: Loss fields that must stay finite.
LOSS_FIELDS = ("loss", "loss_video", "loss_action", "loss_3d")


def evaluate_gate(report: dict) -> tuple[bool, list[str]]:
    """Apply the gate criteria to a smoke report. Returns ``(passed, reasons)``."""
    failures: list[str] = []
    steps = report.get("steps", 0)
    if steps < 1:
        failures.append(f"no steps were recorded (steps={steps})")

    nonfinite = report.get("nonfinite_steps") or []
    if nonfinite:
        failures.append(f"NaN/Inf in loss at step(s) {nonfinite[:10]}")

    teacher_fraction = report.get("teacher_time_fraction")
    if teacher_fraction is None:
        failures.append("teacher time was never measured")
    elif teacher_fraction > MAX_TEACHER_FRACTION:
        failures.append(
            f"teacher forward is {teacher_fraction:.1%} of step time, above the "
            f"{MAX_TEACHER_FRACTION:.0%} budget (V4)"
        )

    if report.get("oom"):
        failures.append("run aborted with CUDA out-of-memory")

    if not report.get("completed"):
        failures.append("run did not complete all requested steps")

    return (not failures), failures


class _TeacherTimer:
    """Wraps a distiller and accumulates its forward time (and call count)."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.total_seconds = 0.0
        self.calls = 0

    @property
    def num_query_tokens(self) -> int:
        return self._inner.num_query_tokens

    @property
    def feature_dim(self) -> int:
        return self._inner.feature_dim

    def __call__(self, pixels):
        start = time.perf_counter()
        try:
            return self._inner(pixels)
        finally:
            self.total_seconds += time.perf_counter() - start
            self.calls += 1


def _expand_depth_group_yaml() -> list:
    """Expand ``configs/model/depth_group.yaml`` into hydra overrides.

    Same trick as ``scripts/run_depth_group.sh``: ``resolve_architecture_config``
    only reads ``cfg.model.architecture``, so the block has to land there, and an
    explicit override list is far easier to debug than an implicit defaults merge.
    """
    yaml_path = PROJECT_ROOT / "configs" / "model" / "depth_group.yaml"
    if not yaml_path.is_file():
        logger.warning("depth_group.yaml not found; relying on command-line overrides only")
        return []
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(str(yaml_path))
    block = OmegaConf.to_container(OmegaConf.select(cfg, "architecture.depth_group") or {}, resolve=True)
    overrides = []
    for key, value in block.items():
        if isinstance(value, bool):
            rendered = "true" if value else "false"
        elif value is None:
            rendered = "null"
        elif isinstance(value, (list, tuple)):
            rendered = "[" + ",".join(str(item) for item in value) + "]"
        else:
            rendered = str(value)
        overrides.append(f"+model.architecture.depth_group.{key}={rendered}")
    return overrides


def run_smoke(
    *,
    steps: int,
    arm: str,
    overrides: list,
    output: Path,
    seed: Optional[int] = None,
    lambda_3d: Optional[float] = None,
) -> tuple[dict, bool]:
    """Run ``steps`` depth-group training steps and write the gate report."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")
    if arm not in ("lv0", "lv1"):
        raise ValueError(f"arm must be 'lv0' or 'lv1', got {arm!r}.")

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from openwam.dataloader.registry import build_dataset
    from openwam.train.openwam_trainer import OpenWAMTrainer
    from openwam.train.utils.seeding import seed_everything

    lambda_video = "0.0" if arm == "lv0" else "1.0"
    # Reuse the canonical block so the smoke run exercises the *shipped*
    # defaults rather than a hand-rolled subset.
    yaml_overrides = _expand_depth_group_yaml()
    all_overrides = [
        "model=dual_system",
        *yaml_overrides,
        # '++' = add *or* override: the yaml expansion above already carries
        # ``enable``, so a plain '+' would trip hydra's "item is already at"
        # composition error. '++' keeps this working when the yaml is absent too.
        "++model.architecture.depth_group.enable=true",
        f"training.lambda_video={lambda_video}",
        f"training.lambda_3d={lambda_3d if lambda_3d is not None else 0.1}",
        f"training.max_steps={steps}",
        "training.save_steps=0",
        "training.num_epochs=null",
        "training.debug=false",
        "project.wandb=null",
        *overrides,
    ]

    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base=None):
        cfg = compose(config_name="train", overrides=all_overrides)

    if seed is not None:
        OmegaConf.update(cfg, "project.seed", int(seed), merge=True)
        seed_everything(int(seed), rank=0)

    accelerator = _build_accelerator(cfg)
    dataset = build_dataset(cfg.dataloader, split="train")
    trainer = OpenWAMTrainer(cfg, accelerator=accelerator, dataset=dataset)

    # Wrap the frozen teacher so its cost is attributable per step.
    timer = _TeacherTimer(trainer.architecture.ensure_depth_group_teacher())
    trainer.architecture.ensure_depth_group_teacher = lambda: timer

    step_times: list[float] = []
    nonfinite_steps: list[int] = []
    original_compute_loss = trainer.compute_loss

    def _recording_compute_loss(batch):
        step_index = len(step_times)
        start = time.perf_counter()
        losses = original_compute_loss(batch)
        elapsed = time.perf_counter() - start
        step_times.append(elapsed)

        for field in LOSS_FIELDS:
            value = losses.get(field)
            if value is None:
                continue
            scalar = float(value.item()) if hasattr(value, "item") else float(value)
            if not math.isfinite(scalar):
                nonfinite_steps.append(step_index)
        logger.info(
            "[step %d] %.3fs teacher=%.1f%% loss=%.6g",
            step_index,
            elapsed,
            100.0 * timer.total_seconds / max(sum(step_times), 1e-9),
            float(losses["total"].item()),
        )
        return losses

    trainer.compute_loss = _recording_compute_loss

    oom = False
    completed = False
    peak_memory_mb = None
    try:
        trainer.train()
        completed = len(step_times) >= steps
    except RuntimeError as exc:
        # Match on the message rather than the exception class: torch renamed /
        # re-homed its OOM error across versions, and a real OOM must fail the
        # gate with a readable report instead of a bare CUDA traceback.
        if "out of memory" not in str(exc).lower():
            raise
        oom = True
        logger.error("smoke gate: CUDA OOM — %s", exc)
    finally:
        if torch.cuda.is_available():
            peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    total_step_time = sum(step_times)
    teacher_fraction = (timer.total_seconds / total_step_time) if total_step_time > 0 else None
    report = {
        "schema": "depth-group-smoke-gate/1",
        "arm": arm,
        "lambda_video": float(lambda_video),
        "lambda_3d": float(lambda_3d if lambda_3d is not None else 0.1),
        "steps": len(step_times),
        "requested_steps": steps,
        "seed": seed,
        "overrides": list(overrides),
        "completed": completed,
        "oom": oom,
        "nonfinite_steps": nonfinite_steps,
        "teacher_calls": timer.calls,
        "teacher_time_fraction": teacher_fraction,
        "max_teacher_time_fraction": MAX_TEACHER_FRACTION,
        "mean_step_time_s": (total_step_time / len(step_times)) if step_times else None,
        "total_step_time_s": total_step_time,
        "peak_memory_mb": peak_memory_mb,
        "steps_per_sec": (len(step_times) / total_step_time) if total_step_time > 0 else None,
    }
    passed, failures = evaluate_gate(report)
    report["gate"] = {"passed": passed, "failures": failures}

    # torchrun runs this on every rank; only rank 0 may write, or the file
    # becomes several concatenated JSON documents.
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
    if rank == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    _print_report(report)
    return report, passed


def _print_report(report: dict) -> None:
    teacher = report.get("teacher_time_fraction")
    teacher_str = f"{teacher:.1%}" if teacher is not None else "n/a"
    mean = report.get("mean_step_time_s")
    mean_str = f"{mean:.3f}s" if mean is not None else "n/a"
    memory = report.get("peak_memory_mb")
    memory_str = f"{memory:.0f} MB" if memory is not None else "n/a"
    gate = report.get("gate", {})

    print("=" * 68, flush=True)
    print(f"[GATE] depth-group smoke — arm={report['arm']} lambda_video={report['lambda_video']}", flush=True)
    print(f"  steps           : {report['steps']}/{report['requested_steps']} (completed={report['completed']})", flush=True)
    print(f"  NaN/Inf steps   : {report['nonfinite_steps'] or 'none'}", flush=True)
    print(f"  OOM             : {report['oom']}", flush=True)
    print(f"  teacher share   : {teacher_str} (budget {report['max_teacher_time_fraction']:.0%})", flush=True)
    print(f"  mean step time  : {mean_str}", flush=True)
    print(f"  peak GPU memory : {memory_str}", flush=True)
    if gate.get("passed"):
        print("  RESULT          : PASS", flush=True)
    else:
        print("  RESULT          : FAIL", flush=True)
        for failure in gate.get("failures", []):
            print(f"    - {failure}", flush=True)
    print("=" * 68, flush=True)


def _build_accelerator(cfg):
    import accelerate

    mixed_precision = cfg.training.get("mixed_precision", "no")
    zero_stage = int(cfg.training.get("zero_stage", 2))

    kwargs = {"mixed_precision": mixed_precision}
    if zero_stage in (1, 2):
        from accelerate import DeepSpeedPlugin

        kwargs["deepspeed_plugin"] = DeepSpeedPlugin(
            zero_stage=zero_stage,
            zero3_init_flag=False,
            offload_optimizer_device=cfg.training.get("offload_optimizer_device", "none"),
        )
    return accelerate.Accelerator(**kwargs)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Depth-group smoke gate (T8 / V4).")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--arm", choices=("lv0", "lv1"), default="lv0")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lambda-3d", dest="lambda_3d", type=float, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("override", nargs="*", help="Extra hydra overrides.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    _, passed = run_smoke(
        steps=args.steps,
        arm=args.arm,
        overrides=list(args.override),
        output=args.output,
        seed=args.seed,
        lambda_3d=args.lambda_3d,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
