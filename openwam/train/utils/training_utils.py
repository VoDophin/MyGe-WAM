"""Stateless trainer helpers.

Pure compute / IO with no training state: config access, parameter reporting,
LR scheduling, wandb, cross-rank reduction, debug-CSV writing.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)


def cfg_get(cfg, key: str, default=None):
    """Read ``key`` from a dict or attr-style config, with default."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def log_parameter_counts(architecture, *, is_main: bool) -> None:
    """Print per-backbone total/trainable param counts (rank-0 only).

    Uses print() not logger so it survives Hydra's default logging filter;
    the is_main gate keeps it correct regardless of the launcher's stdout
    suppression on non-main ranks.
    """
    if not is_main:
        return

    def _count(module):
        if module is None:
            return 0, 0
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return total, trainable

    bb_counts = {name: _count(module) for name, module in architecture.backbones.items()}
    extra_counts = {}
    for name, module in architecture.named_children():
        if name in bb_counts:
            continue
        total, trainable = _count(module)
        if total:
            extra_counts[name] = (total, trainable)
    arch_total = sum(total for total, _ in bb_counts.values()) + sum(total for total, _ in extra_counts.values())
    arch_train = sum(train for _, train in bb_counts.values()) + sum(train for _, train in extra_counts.values())
    print("=" * 60)
    print("Parameter counts")
    for name, (total, trainable) in {**bb_counts, **extra_counts}.items():
        print(f"  {name:<15}: total={total / 1e6:7.1f}M  trainable={trainable / 1e6:7.1f}M")
    print(f"  Architecture  : total={arch_total / 1e6:7.1f}M  trainable={arch_train / 1e6:7.1f}M")
    print("=" * 60, flush=True)


def build_cosine_scheduler(optimizer, *, total_opt_steps: int, cfg, num_processes: int = 1):
    """Linear-warmup + cosine-anneal LR schedule.

    total_opt_steps is in per-process optimizer steps; prepare() wraps the scheduler in
    AcceleratedScheduler which advances it num_processes times per opt step, so scale the
    horizons by num_processes to cancel that out.
    """
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    t = cfg.training
    lr = float(t.learning_rate)
    warmup_ratio = float(getattr(t, "warmup_ratio", 0.05))
    lr_min_ratio = float(getattr(t, "lr_min_ratio", 0.01))
    n = max(int(num_processes), 1)
    warmup_steps = int(total_opt_steps * warmup_ratio)
    cosine_steps = max(total_opt_steps - warmup_steps, 1)
    warmup_iters = warmup_steps * n
    warmup_sched = LinearLR(optimizer, start_factor=1.0 / max(warmup_iters, 1), total_iters=warmup_iters)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=cosine_steps * n, eta_min=lr * lr_min_ratio)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_iters])
    logger.info(
        "LR scheduler: cosine | total_opt_steps=%d warmup=%d eta_min=%.2e",
        total_opt_steps,
        warmup_steps,
        lr * lr_min_ratio,
    )
    return scheduler


def init_wandb(cfg):
    """Init a tracker run from cfg.project.wandb. Returns the run or None.

    ``OPENWAM_TRACKER=swanlab`` switches to SwanLab (T7b); anything else takes
    the official wandb path, which is left byte-for-byte unchanged (R1).
    """
    if os.environ.get("OPENWAM_TRACKER") == "swanlab":
        return init_swanlab(cfg)

    wandb_cfg = cfg.project.get("wandb", None)
    if wandb_cfg is None:
        return None
    project = getattr(wandb_cfg, "project", None)
    if not project:
        return None
    try:
        import wandb
    except ImportError:
        logger.warning("wandb not installed, skipping wandb logging")
        return None

    run_name = getattr(wandb_cfg, "run_name", None)
    entity = getattr(wandb_cfg, "entity", None)
    from omegaconf import OmegaConf

    run = wandb.init(
        project=project,
        name=run_name,
        entity=entity,
        config=OmegaConf.to_container(cfg, resolve=True),
        resume="allow",
    )
    logger.info("wandb initialized: %s/%s", project, run.name)
    return run


# ---------------------------------------------------------------------------
# SwanLab tracker (T7b)
# ---------------------------------------------------------------------------


class _SwanLabRun:
    """wandb-compatible facade over a SwanLab run.

    Only ``.log(dict, step=)`` and ``.finish()`` are used by the trainer.
    Tracking must never take training down, so every method catches its own
    errors, warns, and returns — a dead network costs you a graph, not a run.
    """

    def __init__(self, run) -> None:
        self._run = run

    def log(self, log_dict, step=None, **kwargs) -> None:
        try:
            self._run.log(log_dict, step=step)
        except Exception as exc:  # noqa: BLE001 - tracker failure must not kill training
            logger.warning("swanlab.log failed (training continues): %s", exc)

    def finish(self) -> None:
        try:
            self._run.finish()
        except Exception as exc:  # noqa: BLE001 - tracker failure must not kill training
            logger.warning("swanlab.finish failed (training continues): %s", exc)


class _NoopRun:
    """Offline / unavailable tracker: accepts everything and drops it."""

    def log(self, log_dict, step=None, **kwargs) -> None:
        return None

    def finish(self) -> None:
        return None


def read_swanlab_api_key() -> str | None:
    """Read the SwanLab API key from the env or the R0 secrets file.

    The key is never logged and never written into the repo. ``save=False`` is
    passed to ``swanlab.login`` because ``save=True`` writes credentials into
    ``$HOME`` — a direct R0 violation.
    """
    key = os.environ.get("SWANLAB_API_KEY")
    if key and key.strip():
        return key.strip()

    data_root = os.environ.get("DEPTH_GROUP_DATA_ROOT", "/data/ganzhiwen")
    default_path = os.path.join(data_root, "depth_group_ws", "secrets", "swanlab_api_key")
    key_path = os.environ.get("SWANLAB_API_KEY_FILE") or default_path
    try:
        with open(key_path, "r", encoding="utf-8") as handle:
            candidate = handle.read().strip()
    except OSError:
        return None
    return candidate or None


def init_swanlab(cfg):
    """Init a SwanLab run from cfg.project.wandb (T7b).

    Falls back to :class:`_NoopRun` — never to ``None``-less breakage — when
    swanlab is not installed or the network is down, so a ``SWANLAB_MODE=local``
    run can still be synced afterwards with ``swanlab sync``.
    """
    wandb_cfg = cfg.project.get("wandb", None)
    if wandb_cfg is None:
        return None
    project = getattr(wandb_cfg, "project", None)
    if not project:
        return None

    try:
        import swanlab
    except ImportError:
        logger.warning("swanlab not installed; falling back to a no-op tracker")
        return _NoopRun()

    api_key = read_swanlab_api_key()
    if api_key:
        try:
            swanlab.login(api_key=api_key, save=False)
        except Exception as exc:  # noqa: BLE001 - a bad key must not kill training
            logger.warning("swanlab.login failed (%s); continuing without an explicit key", exc)
    else:
        logger.warning(
            "swanlab: no API key found (set SWANLAB_API_KEY or SWANLAB_API_KEY_FILE); "
            "assuming an already-logged-in environment"
        )

    from omegaconf import OmegaConf

    run_name = getattr(wandb_cfg, "run_name", None)
    mode = os.environ.get("SWANLAB_MODE", "cloud")
    data_root = os.environ.get("DEPTH_GROUP_DATA_ROOT", "/data/ganzhiwen")
    logdir = os.environ.get("SWANLAB_LOG_DIR") or os.path.join(data_root, "depth_group_ws", "swanlab")

    try:
        os.makedirs(logdir, exist_ok=True)
        run = swanlab.init(
            project=project,
            experiment_name=run_name,
            mode=mode,
            logdir=logdir,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
    except Exception as exc:  # noqa: BLE001 - network/init failure must not kill training
        logger.warning("swanlab.init failed (%s); falling back to a no-op tracker", exc)
        return _NoopRun()

    logger.info("swanlab initialized: project=%s run=%s mode=%s logdir=%s", project, run_name, mode, logdir)
    return _SwanLabRun(run)


def reduce_step_metrics(accelerator, losses: dict, grad_norm) -> dict:
    """Reduce loss/grad_norm across ranks (mean); single-process fast path.

    ``losses["distill"]`` is optional (present only when the depth-group arm is
    live); when it is absent the returned dict has no ``loss_3d`` key at all, so
    a disabled run's metrics are byte-identical to before (R1).

    ``losses["flow"]``/``losses["flow_*"]`` are likewise optional (flow-group arm
    only), as are ``losses["dino"]``/``losses["dino_*"]`` (semantic-group arm).
    Both are keyed through unchanged so callers can find them by prefix without
    hard-coding every horizon / diagnostic.
    """
    loss = losses["total"]
    has_3d = "distill" in losses
    # Sorted so every rank builds the same field vector (gather requires it).
    aux_keys = sorted(k for k in losses if k.startswith(("flow_", "dino_", "gemo_", "vjepa_")))

    def _f(v):
        return v.item() if isinstance(v, torch.Tensor) else float(v)

    if accelerator is not None and accelerator.num_processes > 1:
        fields = [
            loss.detach().float().item(),
            _f(losses["video"]),
            _f(losses["action"]),
            grad_norm.item(),
        ]
        if has_3d:
            fields.append(_f(losses["distill"]))
        fields.extend(_f(losses[key]) for key in aux_keys)
        local = torch.tensor(
            fields,
            device=loss.device,
            dtype=torch.float32,
        ).reshape(1, -1)
        g = accelerator.gather(local).mean(dim=0)
        out = {
            "loss_total": g[0].item(),
            "loss_video": g[1].item(),
            "loss_action": g[2].item(),
            "grad_norm": g[3].item(),
        }
        if has_3d:
            out["loss_3d"] = g[4].item()
        base = 4 + (1 if has_3d else 0)
        for offset, key in enumerate(aux_keys):
            out[key] = g[base + offset].item()
        return out

    out = {
        "loss_total": loss.detach().item(),
        "loss_video": _f(losses["video"]),
        "loss_action": _f(losses["action"]),
        "grad_norm": grad_norm.item(),
    }
    if has_3d:
        out["loss_3d"] = _f(losses["distill"])
    for key in aux_keys:
        out[key] = _f(losses[key])
    return out


def write_debug_loss_row(
    output_path,
    *,
    labels,
    metrics,
    global_step,
    opt_step,
    epoch,
    lr,
    steps_per_sec,
) -> None:
    """Append one row to debug_loss_history.csv (writes the header on first call).

    Loss columns follow ``labels`` = ``[(display_name, metrics_key)]``.
    """
    loss_log_path = os.path.join(output_path, "debug_loss_history.csv")
    write_header = not os.path.exists(loss_log_path)
    label_cols = ",".join(f"loss_{name}" for name, _ in labels)
    label_vals = ",".join(f"{metrics[key]:.10g}" for _, key in labels)
    with open(loss_log_path, "a", encoding="utf-8") as f:
        if write_header:
            f.write(f"step,opt_step,epoch,loss,loss_video,{label_cols},grad_norm,lr,steps_per_sec\n")
        f.write(
            f"{global_step},{opt_step},{epoch},{metrics['loss_total']:.10g},{metrics['loss_video']:.10g},{label_vals},"
            f"{metrics['grad_norm']:.10g},{lr:.10g},{steps_per_sec:.10g}\n"
        )
