"""V1 bit-exact baseline: run N training steps and dump the loss trace (T1b).

Purpose
-------
V1 ("official path, zero regression") requires that, with
``depth_group.enable=false``, the loss trace is **bit-identical** before and
after the depth-group changes, same seed. This script makes that check a
one-liner on any machine that can run OpenWAM training::

    # on the pre-change commit (main)
    python scripts/depth_group_v1_baseline.py --output baseline_main.json

    # on the depth-group branch, arm disabled
    python scripts/depth_group_v1_baseline.py --output baseline_dg.json

    # compare
    python scripts/depth_group_v1_baseline.py --compare baseline_main.json baseline_dg.json

The trace records the raw ``loss`` / ``loss_video`` / ``loss_action`` of every
step plus a SHA-256 over their exact repr, so the comparison is a strict
equality check — no tolerance, no rounding.

It deliberately reuses the official training path (``OpenWAMTrainer`` via the
same hydra config), because anything lighter would not be testing the official
path at all.

Notes
-----
* R0: everything the script writes goes to an explicit ``--output`` path; there
  is no default that could land in ``$HOME`` or ``/``.
* R4: pass the same overrides you use for the real run so the baseline is
  comparable. The only *expected* diff between the two traces is ``0``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

# The script lives in <repo>/scripts; the repo root is its parent.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("depth_group_v1_baseline")

#: Fields recorded per step. Order is part of the hash, so keep it stable.
TRACE_FIELDS = ("loss", "loss_video", "loss_action")
#: Extra field recorded only when the depth-group arm is live.
TRACE_FIELDS_3D = ("loss_3d",)
#: Report field -> the key ``OpenWAMTrainer.compute_loss`` actually returns
#: (``{"total", "video", "action", "distill"}``). Getting this wrong is the
#: difference between a real trace and a silent ``float(None)`` crash.
LOSS_KEY_SOURCE = {
    "loss": "total",
    "loss_video": "video",
    "loss_action": "action",
    "loss_3d": "distill",
}


def _hash_trace(trace: list[dict]) -> str:
    """SHA-256 over the exact repr of every recorded value."""
    digest = hashlib.sha256()
    for row in trace:
        # batch_fp first: a differing fingerprint means the two runs fed
        # different data to the same code, which is a different failure from a
        # numerical divergence.
        for key in ("batch_fp", *TRACE_FIELDS, *TRACE_FIELDS_3D):
            value = row.get(key)
            if value is None:
                continue
            # repr() of a Python float round-trips exactly, so equal hashes
            # really do mean equal bits.
            digest.update(f"{key}={value!r};".encode("utf-8"))
    return digest.hexdigest()


def run_baseline(
    *,
    steps: int,
    overrides: list,
    output: Path,
    seed: Optional[int] = None,
) -> dict:
    """Run ``steps`` official training steps and write the trace to ``output``."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from openwam.dataloader.registry import build_dataset
    from openwam.train.openwam_trainer import OpenWAMTrainer
    from openwam.train.utils.seeding import seed_everything

    configs_dir = PROJECT_ROOT / "configs"
    # R0: training artifacts must land on the data disk, never in $HOME or /.
    data_root = os.environ.get("DEPTH_GROUP_DATA_ROOT", "/data/ganzhiwen")
    run_dir = f"{data_root}/depth_group_ws/baseline_runs/{time.strftime('%Y%m%d-%H%M%S')}"
    all_overrides = [
        f"training.max_steps={steps}",
        "training.save_steps=0",
        "training.num_epochs=null",
        "training.debug=false",
        f"training.output_path={run_dir}",
        # The baseline is about the loss trace, not the tracker.
        "project.wandb=null",
        *overrides,
    ]

    with initialize_config_dir(config_dir=str(configs_dir), version_base=None):
        cfg = compose(config_name="train", overrides=all_overrides)

    if seed is not None:
        OmegaConf.update(cfg, "project.seed", int(seed), merge=True)
        # Mirror scripts/train.py's ``_train_openwam``: seed with THIS process's
        # own rank. Broadcasting rank=0 to every replica leaves all replicas
        # with identical RNG, so the DistributedSampler's shuffle then depends
        # on however many draws the preceding code happened to consume — which
        # is exactly the kind of thing that differs between two checkouts and
        # produces a bogus "bit-exact failed" verdict.
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
        seed_everything(int(seed), rank=rank)

    logger.info("depth-group V1 baseline: %d steps", steps)
    logger.info("depth_group.enable = %s", OmegaConf.select(cfg, "model.architecture.depth_group.enable", default=False))

    accelerator = _build_accelerator(cfg)
    dataset = build_dataset(cfg.dataloader, split="train")
    trainer = OpenWAMTrainer(cfg, accelerator=accelerator, dataset=dataset)

    trace: list[dict] = []
    batch_prints: list = []
    original_compute_loss = trainer.compute_loss
    original_prepare = trainer.architecture.prepare_inputs

    def _recording_prepare_inputs(batch):
        """Fingerprint the batch on **sample identity**, not on tensor values.

        A float checksum over ``input_latents`` is tempting but misleading: the
        VAE encode is a GPU kernel whose numerics can shift with allocator
        layout, so two runs over the *same* samples can print different sums.
        Hashing the prompts (pure text, straight from the dataset) tells us
        unambiguously whether the sampler handed the same windows to the step.
        """
        samples = batch if isinstance(batch, list) else [batch]
        prompts = [str(s.get("prompt", "")) if isinstance(s, dict) else "" for s in samples]
        fingerprint = hashlib.sha1("|".join(prompts).encode("utf-8")).hexdigest()[:12]
        batch_prints.append(fingerprint)
        return original_prepare(batch)

    trainer.architecture.prepare_inputs = _recording_prepare_inputs

    def _recording_compute_loss(batch):
        losses = original_compute_loss(batch)
        row = {"step": len(trace)}
        row["batch_fp"] = batch_prints[len(trace)] if len(trace) < len(batch_prints) else None
        for key in (*TRACE_FIELDS, *TRACE_FIELDS_3D):
            value = losses.get(LOSS_KEY_SOURCE[key])
            row[key] = None if value is None else (
                float(value.item()) if hasattr(value, "item") else float(value)
            )
        trace.append(row)
        total = row["loss"]
        logger.info(
            "[step %d] loss=%s loss_video=%s loss_action=%s",
            row["step"],
            f"{total:.10g}" if total is not None else "n/a",
            f"{row['loss_video']:.10g}" if row["loss_video"] is not None else "n/a",
            f"{row['loss_action']:.10g}" if row["loss_action"] is not None else "n/a",
        )
        return losses

    trainer.compute_loss = _recording_compute_loss

    trainer.train()

    payload = {
        "schema": "depth-group-v1-baseline/1",
        "steps": steps,
        "seed": seed,
        "overrides": list(overrides),
        "depth_group_enable": bool(
            OmegaConf.select(cfg, "model.architecture.depth_group.enable", default=False)
        ),
        "trace": trace,
        "sha256": _hash_trace(trace),
    }

    # Every rank runs this function (torchrun spawns them all), but only rank 0
    # may write — otherwise the file ends up as several concatenated JSON
    # documents and ``--compare`` chokes on "Extra data".
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
    if rank == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        logger.info("baseline written to %s (sha256=%s)", output, payload["sha256"])
    payload["rank"] = rank
    return payload


def _build_accelerator(cfg):
    """Mirror scripts/train.py's accelerator construction."""
    import accelerate

    mixed_precision = cfg.training.get("mixed_precision", "no")
    zero_stage = int(cfg.training.get("zero_stage", 2))

    kwargs = {"mixed_precision": mixed_precision}
    if zero_stage in (1, 2):
        from accelerate import DeepSpeedPlugin

        ds_plugin = DeepSpeedPlugin(
            zero_stage=zero_stage,
            zero3_init_flag=False,
            offload_optimizer_device=cfg.training.get("offload_optimizer_device", "none"),
        )
        kwargs["deepspeed_plugin"] = ds_plugin
    return accelerate.Accelerator(**kwargs)


def compare_baselines(left_path: Path, right_path: Path) -> int:
    """Bit-exact comparison of two baseline traces. Returns 0 when identical."""
    left = json.loads(left_path.read_text(encoding="utf-8"))
    right = json.loads(right_path.read_text(encoding="utf-8"))

    print("=" * 68)
    print("V1 bit-exact comparison")
    print("=" * 68)
    print(f"  left : {left_path}  steps={left.get('steps')} sha256={left.get('sha256', '')[:16]}...")
    print(f"  right: {right_path}  steps={right.get('steps')} sha256={right.get('sha256', '')[:16]}...")
    print(f"  depth_group.enable: left={left.get('depth_group_enable')} right={right.get('depth_group_enable')}")

    problems: list[str] = []
    if left.get("steps") != right.get("steps"):
        problems.append(f"step count differs: {left.get('steps')} vs {right.get('steps')}")
    if bool(left.get("depth_group_enable")) != bool(right.get("depth_group_enable")):
        problems.append(
            f"depth_group.enable differs: {left.get('depth_group_enable')} vs {right.get('depth_group_enable')} "
            "(V1 compares the *disabled* arm on both sides)"
        )

    left_trace = left.get("trace", [])
    right_trace = right.get("trace", [])
    for index, (lrow, rrow) in enumerate(zip(left_trace, right_trace, strict=False)):
        for key in ("batch_fp", *TRACE_FIELDS, *TRACE_FIELDS_3D):
            lval, rval = lrow.get(key), rrow.get(key)
            if lval is None and rval is None:
                continue
            if lval is None or rval is None:
                problems.append(f"step {index} field {key}: {lval!r} vs {rval!r} (one side missing)")
            elif lval != rval:  # strict equality, no tolerance
                problems.append(f"step {index} field {key}: {lval!r} != {rval!r}")

    if problems:
        print("-" * 68)
        print(f"  MISMATCH ({len(problems)} problem(s)):")
        for problem in problems[:20]:
            print(f"    - {problem}")
        if len(problems) > 20:
            print(f"    ... and {len(problems) - 20} more")
        print("=" * 68)
        return 1

    print("-" * 68)
    print("  IDENTICAL — V1 (official path zero regression) holds.")
    print("=" * 68)
    return 0


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run / compare the V1 bit-exact depth-group baseline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--steps", type=int, default=3, help="Number of training steps (default: 3).")
    parser.add_argument("--seed", type=int, default=None, help="Seed to pin (strongly recommended).")
    parser.add_argument("--output", type=Path, default=None, help="Where to write the baseline JSON.")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("LEFT", "RIGHT"),
        default=None,
        help="Compare two baseline JSONs instead of running training.",
    )
    parser.add_argument(
        "override",
        nargs="*",
        help="Extra hydra overrides (e.g. model=dual_system dataloader=robotwin).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.compare:
        return compare_baselines(Path(args.compare[0]), Path(args.compare[1]))

    if args.output is None:
        parser.error("--output is required unless --compare is used.")
    run_baseline(steps=args.steps, overrides=list(args.override), output=args.output, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
