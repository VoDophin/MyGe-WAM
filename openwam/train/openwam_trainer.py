"""OpenWAM joint video-action trainer (self-contained).

Call order — core skeleton only:

  __init__():  seed -> build_architecture -> freeze -> init_schedulers
               -> [latent setup] -> log param counts
  train():     build optimizer/dataloader/scheduler -> setup output dir
               -> accelerate prepare -> loop{ compute_loss -> backward/clip/step
               -> reduce metrics -> log step -> maybe save ckpt }
               -> finish_training (final ckpt, drop resume state, close wandb)

Methods below are ordered by call sequence: __init__, train, then the
helpers in the order train() reaches them (sub-helpers follow their caller).

Stateless helpers live in ``openwam.train.utils`` (config / param report / LR /
wandb / metric reduction / debug-CSV / checkpoint mgmt / optimizer groups /
seeding).

Usage:
    trainer = OpenWAMTrainer(cfg, accelerator, dataset)
    trainer.train()
"""

import itertools
import logging
import math
import os

import torch
from omegaconf import DictConfig

from openwam.train.utils.checkpointing import (
    compute_resume_position,
    finalize_keep_weights_only,
    find_latest_accel_state,
    load_full_state,
    manage_checkpoints,
    save_config,
    save_full_state,
    save_normalization_stats,
    save_weights,
    verify_resume_normalization_stats,
)
from openwam.train.utils.optimizer_groups import build_trainable_parameters
from openwam.train.utils.seeding import per_step_seed, seed_process, wire_sampler_seed
from openwam.train.utils.training_utils import (
    build_cosine_scheduler,
    cfg_get,
    init_wandb,
    log_parameter_counts,
    reduce_step_metrics,
    write_debug_loss_row,
)

logger = logging.getLogger(__name__)


class OpenWAMTrainer:
    """Joint video-action trainer for OpenWAM. See module docstring for call order.

    Args:
        cfg: Hydra DictConfig with model, training, data, project sections.
        accelerator: HuggingFace Accelerator instance.
        dataset: Training dataset (used for action stats loading).
    """

    # (1) Constructor — seed -> build architecture -> freeze -> init schedulers -> param report.
    def __init__(self, cfg: DictConfig, accelerator=None, dataset=None):
        self.cfg = cfg
        self.dataset = dataset
        self.accelerator = accelerator

        # ---- Reproducible seed (FastWAM-style, yaml-driven) ----
        # Seed before build_architecture so DiT/ActionDiT weight init is
        # deterministic. seed_process uses the same RANK_OFFSET rank stride as
        # per_step_seed and the launcher's seed_everything, so a process's init
        # and per-step seeds share one rank window (cudnn left to the launcher).
        project_cfg = getattr(cfg, "project", None)
        yaml_seed = getattr(project_cfg, "seed", None) if project_cfg is not None else None
        self._rank = int(os.environ.get("RANK", 0))
        self._run_seed = int(yaml_seed) if yaml_seed is not None else None
        if self._run_seed is not None:
            seed_process(self._run_seed, rank=self._rank)
            if self._rank == 0:
                logger.info("Reproducible mode: cfg.project.seed=%d (rank=%d)", self._run_seed, self._rank)

        t = cfg.training
        m = cfg.model

        # Build architecture (creates video_backbone internally from config).
        from openwam.model import build_architecture, resolve_architecture_config

        # Finetune/resume: build from the self-contained checkpoint dir
        # (skeletons from its config.yaml component specs, weights from its
        # safetensors) so model.video_backbone.model_path need not exist on
        # this host. Weights land here, BEFORE the freeze below. The ckpt config
        # is the reconstruction BASE only — on finetune this run's cfg.model is
        # layered on top (see ckpt_model_loader.merge_ckpt_model_cfg).
        finetune_path = cfg_get(t, "finetune_ckpt_path", None) or None
        resume_path = cfg_get(t, "resume_ckpt_path", None) or None
        if finetune_path and resume_path:
            raise ValueError("finetune_ckpt_path and resume_ckpt_path are mutually exclusive; set at most one.")
        self._ckpt_source_dir = finetune_path or resume_path
        if self._ckpt_source_dir is not None:
            from openwam.train.utils.ckpt_model_loader import (
                build_architecture_from_ckpt_dir,
                propagate_component_specs,
                warn_live_model_cfg_ignored,
            )

            # Finetune starts a NEW run: the ckpt config is only the
            # reconstruction base (it alone carries the component/tokenizer
            # specs), and this run's cfg.model overrides it — merged in place, so
            # the architecture built here and the config save_config() writes to
            # the new run dir are the same one. Resume continues ONE run whose
            # config.yaml is already on disk and is reused untouched, so there the
            # ckpt config stays authoritative and divergence is only reported.
            resolved_arch, self.architecture, ckpt_cfg = build_architecture_from_ckpt_dir(
                self._ckpt_source_dir,
                weights_required=finetune_path is not None,
                override_cfg=cfg if finetune_path is not None else None,
            )
            if finetune_path is not None:
                # The merge replaced the cfg.model node, so `m` (bound above)
                # still points at the pre-merge one — rebind it before `freeze`
                # and the architecture logging below read from it.
                m = cfg.model
            else:
                warn_live_model_cfg_ignored(ckpt_cfg, cfg, self._ckpt_source_dir)
                propagate_component_specs(ckpt_cfg, cfg)
        else:
            resolved_arch = resolve_architecture_config(m)
            self.architecture = build_architecture(resolved_arch.registry_name, resolved_arch.params)
        logger.info(
            "Architecture: %s (framework=%s variant=%s)",
            resolved_arch.registry_name,
            resolved_arch.canonical.framework,
            resolved_arch.canonical.variant,
        )

        # Device placement: skip .to(device) when initialize_model_on_cpu and a real
        # training Accelerator is present — DeepSpeed's prepare() then handles the move.
        _init_on_cpu = bool(t.get("initialize_model_on_cpu", False))
        if not (_init_on_cpu and self.accelerator is not None):
            self.architecture.set_dtype_device(self.architecture.dtype, self.architecture.device)

        # --- Freeze: declared per-architecture in the model yaml (freeze:);
        # freeze_modules silently skips paths absent on a given architecture.
        freeze_list = list(getattr(m, "freeze", []))
        for name in self.architecture.freeze_modules(freeze_list):
            logger.info("Frozen: %s", name)
        if bool(cfg_get(t, "freeze_video_dit_weights_only", False)):
            try:
                _vdit = self.architecture.get_submodule("video_backbone.dit")
            except (AttributeError, KeyError):
                _vdit = None
            if _vdit is not None:
                _vdit.requires_grad_(False)
                logger.info(
                    "Frozen video_backbone.dit weights only (requires_grad=False; grad flow preserved for aux queries)"
                )
        if bool(cfg_get(t, "freeze_action_dit_weights_only", False)):
            for _sub_name in ("action_backbone", "proprio_encoder"):
                try:
                    _sub = self.architecture.get_submodule(_sub_name)
                except (AttributeError, KeyError):
                    _sub = None
                if _sub is not None:
                    _sub.requires_grad_(False)
                    logger.info(
                        "Frozen %s weights only (requires_grad=False; grad flow preserved for aux queries & Flamingo gates)",
                        _sub_name,
                    )
        if getattr(self.architecture, "lora_spec", None) is not None:
            from openwam.model.architectures.utils.lora import unfreeze_lora_params

            n_lora_tensors = unfreeze_lora_params(self.architecture)
            logger.info(
                "Unfroze %d LoRA adapter weight tensors (base B0 weights remain frozen).",
                n_lora_tensors,
            )

        # Initialize all schedulers (video + action) inside architecture
        self.architecture.init_training_schedulers(1000)

        # Loss weights from the training config
        self.lambda_video = float(t.lambda_video)
        self.lambda_video_base = self.lambda_video
        self.lambda_video_schedule = str(cfg_get(t, "lambda_video_schedule", "constant") or "constant")
        self.lambda_video_end = float(cfg_get(t, "lambda_video_end", 0.2))
        self.lambda_video_warmup_frac = float(cfg_get(t, "lambda_video_warmup_frac", 0.1))
        self.lambda_action = float(t.lambda_action)
        # Depth-group distillation weight. 0 (the default) keeps every
        # depth-group code path inert — no teacher load, no extra metrics.
        self.lambda_3d = float(cfg_get(t, "lambda_3d", 0.0) or 0.0)
        # Flow-group (aux_stream plugin #2). 0 (the default) keeps every
        # flow-group code path inert — no tracker load, no extra metrics.
        self.lambda_flow = float(cfg_get(t, "lambda_flow", 0.0) or 0.0)
        self.lambda_dino = float(cfg_get(t, "lambda_dino", 0.0) or 0.0)
        self.lambda_gemo = float(cfg_get(t, "lambda_gemo", 0.0) or 0.0)
        self.lambda_vjepa = float(cfg_get(t, "lambda_vjepa", 0.0) or 0.0)

        # When an aux stream is enabled for matched-capacity no-distillation control
        # (lambda_aux == 0), freeze its unused readout heads so DeepSpeed ZeRO-2 never
        # leaks unreduced gradient buckets for parameters that receive no distillation grad.
        for _lam, _stream_attr, _spec_attr in (
            (self.lambda_3d, "depth_group_stream", "depth_group_spec"),
            (self.lambda_flow, "flow_group_stream", "flow_group_spec"),
            (self.lambda_dino, "dino_group_stream", "dino_group_spec"),
            (self.lambda_gemo, "gemo_group_stream", "gemo_group_spec"),
            (self.lambda_vjepa, "vjepa_group_stream", "vjepa_group_spec"),
        ):
            _stream_mod = getattr(self.architecture, _stream_attr, None)
            _spec_obj = getattr(self.architecture, _spec_attr, None)
            if _stream_mod is not None and _spec_obj is not None and bool(getattr(_spec_obj, "direct_video_repa", False)):
                for _unused_attr in ("query_stream", "aux_gate", "aux_action_bridge"):
                    _u_mod = getattr(_stream_mod, _unused_attr, None)
                    if _u_mod is not None:
                        _u_mod.requires_grad_(False)
                _alpha_p = getattr(_stream_mod, "action_aux_gate_alpha", None)
                if _alpha_p is not None:
                    _alpha_p.requires_grad_(False)
                logger.info(
                    "Frozen unused %s aux-slot modules (direct_video_repa=True uses VideoDiT hidden states directly).",
                    _stream_attr,
                )
            if _lam == 0.0:
                if _stream_mod is not None:
                    for _rd_attr in ("readout", "depth_readout", "flow_readout", "temporal_depth_readouts"):
                        _rd_mod = getattr(_stream_mod, _rd_attr, None)
                        if _rd_mod is not None:
                            _rd_mod.requires_grad_(False)
                            logger.info(
                                "Frozen unused %s.%s (lambda=0.0 no-distillation control; prevents ZeRO-2 bucket leak)",
                                _stream_attr,
                                _rd_attr,
                            )

        # Push forward-time training flags onto the architecture so prepare_inputs
        # is self-contained.
        self.architecture.set_training_runtime(
            use_gradient_checkpointing=bool(t.use_gradient_checkpointing),
            use_gradient_checkpointing_offload=bool(t.use_gradient_checkpointing_offload),
            max_timestep_boundary=float(t.max_timestep_boundary),
            min_timestep_boundary=float(t.min_timestep_boundary),
        )

        self.model = self  # self-reference some external callers expect

        is_main = self.accelerator is None or self.accelerator.is_main_process
        log_parameter_counts(self.architecture, is_main=is_main)

        # T7: depth-group self-identification banner (R5 dual channel / V3) and,
        # when the arm is live, the 3-forward DA3 teacher preflight (V4). Both
        # are no-ops for a disabled depth-group config.
        self._log_depth_group_startup(is_main=is_main)

    def _log_depth_group_startup(self, *, is_main: bool) -> None:
        """Emit the depth-group banner + teacher preflight (T7 / V3 / V4)."""
        from openwam.model.architectures.dual_system.depth_group_selfcheck import (
            log_depth_group_banner,
            run_depth_group_preflight,
        )

        arch = self.architecture
        if self.accelerator is not None:
            unwrapped = self.accelerator.unwrap_model(self.architecture)
            if unwrapped is not None:
                arch = unwrapped

        t = self.cfg.training
        lambda_video = float(getattr(t, "lambda_video", 1.0))
        lambda_3d = float(cfg_get(t, "lambda_3d", 0.0) or 0.0)
        spec = getattr(arch, "depth_group_spec", None)

        if spec is None:
            if is_main:
                log_depth_group_banner(
                    enabled=False,
                    lambda_video=lambda_video,
                    lambda_3d=lambda_3d,
                )
                from openwam.model.architectures.dual_system.aux_selfcheck import (
                    detect_active_aux_arm,
                    format_aux_startup_banner,
                )

                active_arm, _, _ = detect_active_aux_arm(arch)
                if active_arm != "none":
                    aux_line = format_aux_startup_banner(
                        arch,
                        lambda_video=lambda_video,
                        lambdas={
                            "lambda_3d": self.lambda_3d,
                            "lambda_flow": self.lambda_flow,
                            "lambda_dino": self.lambda_dino,
                            "lambda_gemo": self.lambda_gemo,
                            "lambda_vjepa": self.lambda_vjepa,
                        },
                    )
                    logger.warning(aux_line)
                    print(aux_line, flush=True)
            return

        teacher_id = getattr(arch, "_depth_group_cfg", {}).get("teacher_model") or os.environ.get(
            "DEPTH_GROUP_TEACHER_MODEL"
        )
        log_depth_group_banner(
            enabled=True,
            lambda_video=lambda_video,
            lambda_3d=lambda_3d,
            teacher_id=str(teacher_id) if teacher_id else None,
            teacher_layers=spec.teacher_layers,
            spec=spec,
        )

        if lambda_3d > 0 and is_main:
            distiller = arch.ensure_depth_group_teacher()
            run_depth_group_preflight(distiller, spec=spec)

    # (2) Driver — build optimizer/dataloader/scheduler -> setup dir -> accelerate prepare
    #     -> (resume) -> epoch/step loop{compute_loss -> log_step -> save} -> finish_training.
    def train(self, num_epochs: int = None, max_steps: int = None):
        """Run the training loop (HuggingFace Accelerate distributed).

        Three entry modes (train.yaml finetune/resume fields): fresh, finetune warm-start
        (weights loaded at construction), or resume (load full state after prepare).
        """
        t = self.cfg.training
        num_epochs = num_epochs or cfg_get(t, "num_epochs", None)
        num_epochs = int(num_epochs) if num_epochs is not None else None
        max_steps = max_steps or getattr(t, "max_steps", None)
        batch_size = int(t.batch_size)
        grad_accum = int(t.gradient_accumulation_steps)

        debug = bool(getattr(t, "debug", False))
        if debug:
            max_steps = 20
            save_steps_override = 10
            logger.info("DEBUG mode: max_steps=20, save@10, constant LR")

        # num_epochs=null means step-only training: max_steps is the sole stop condition.
        if num_epochs is None and not max_steps:
            raise ValueError(
                "training.num_epochs and training.max_steps are both unset; "
                "set num_epochs, or set max_steps for step-only training."
            )

        # finetune/resume validation + architecture construction happen in
        # __init__ (self-contained ckpt-dir path); only resume needs a path here.
        resume_path = cfg_get(t, "resume_ckpt_path", None) or None

        optimizer = self.build_optimizer()
        dataloader = self.build_dataloader(batch_size)
        max_grad_norm = float(t.max_grad_norm) if getattr(t, "max_grad_norm", None) else None

        n_proc = self.accelerator.num_processes
        steps_per_epoch = math.ceil(len(dataloader) / grad_accum)
        # max_steps counts micro-steps (global_step); convert to optimizer steps for the LR horizon.
        max_opt_steps = math.ceil(max_steps / grad_accum) if max_steps else None
        if num_epochs is not None:
            # prepare() shards the dataloader ~1/n_proc; fold that in so total_opt_steps is the
            # per-process optimizer steps the loop actually runs (same unit as max_opt_steps).
            steps_per_epoch = math.ceil(steps_per_epoch / n_proc)
            total_opt_steps = steps_per_epoch * num_epochs
            if max_opt_steps:
                total_opt_steps = min(total_opt_steps, max_opt_steps)
        else:
            total_opt_steps = max_opt_steps
        scheduler = self.build_lr_scheduler(optimizer, total_opt_steps, debug=debug)

        if debug:
            save_steps = save_steps_override
        else:
            save_steps = getattr(t, "save_steps", None)
            if save_steps is not None:
                save_steps = int(save_steps)
        keep_last_k = int(getattr(t, "keep_last_k_ckpts", 3))
        save_full_states_for_resume = bool(getattr(t, "save_full_states_for_resume", False))

        # Finetune warm-start weights were already loaded at architecture
        # construction (__init__, self-contained ckpt-dir path). Step stays 0.

        output_path, resume_state_dir = self.setup_output_dir(debug, resume_path)
        optimizer, dataloader, scheduler = self.prepare_accelerate(optimizer, dataloader, scheduler)

        if self._run_seed is not None:
            from openwam.dataloader.mixture import MixtureDataset

            if isinstance(self.dataset, MixtureDataset):
                logger.info(
                    "Skipping DataLoader sampler seed wiring for MixtureDataset; "
                    "its index-map shuffle is seeded by the dataset itself."
                )
            else:
                wire_sampler_seed(dataloader, int(self._run_seed), rank=self._rank)

        all_params = [p for group in optimizer.param_groups for p in group["params"]]

        is_main = self.accelerator is None or self.accelerator.is_main_process
        wandb_run = None if (debug or not is_main) else init_wandb(self.cfg)

        from tqdm import tqdm

        if num_epochs is not None:
            total_steps = len(dataloader) * num_epochs
            if max_steps:
                total_steps = min(total_steps, max_steps)
        else:
            total_steps = max_steps

        import time as _time

        opt_step = 0
        global_step = 0
        start_epoch = 0
        skip_first = 0

        # Resume: restore full state AFTER prepare, then map global_step -> (epoch, skip).
        if resume_state_dir is not None:
            global_step, opt_step, start_epoch, skip_first = self.resume_if_configured(
                resume_state_dir, dataloader, grad_accum
            )
            already_done = (num_epochs is not None and start_epoch >= num_epochs) or (
                max_steps and global_step >= max_steps
            )
            if already_done:
                logger.info("[resume] global_step=%d already complete; finishing.", global_step)
                self.finish_training(output_path, global_step, save_steps, keep_last_k, is_main, wandb_run)
                return
            if skip_first > 0 and self._run_seed is None:
                logger.warning(
                    "[resume] mid-epoch resume (skip_first=%d) without project.seed: DataLoader "
                    "shuffle is non-reproducible, so the resumed epoch's batch order differs from "
                    "the original run — samples may be silently re-fed or skipped. Set project.seed "
                    "for faithful mid-epoch resume.",
                    skip_first,
                )

        _step_t0 = _time.monotonic()
        pbar = tqdm(total=total_steps, desc="Training", unit="step", initial=min(global_step, total_steps))

        assert self.accelerator is not None, "OpenWAMTrainer requires an Accelerator"

        # Per-step manual_seed makes timestep + noise sampling in compute_loss
        # reproducible across runs and ZeRO stages: same (rank, step) -> same RNG,
        # different ranks at the same step keep in-batch timestep diversity.
        # Gated on _run_seed so unseeded production runs stay fully stochastic.
        epochs = itertools.count(start_epoch) if num_epochs is None else range(start_epoch, num_epochs)
        for epoch in epochs:
            if hasattr(dataloader, "set_epoch"):
                dataloader.set_epoch(epoch)
            if hasattr(self.dataset, "set_epoch"):
                self.dataset.set_epoch(epoch)
            # On the resumed epoch, skip the batches already consumed before the checkpoint.
            if epoch == start_epoch and skip_first > 0:
                from accelerate import skip_first_batches

                epoch_iter = skip_first_batches(dataloader, skip_first)
            else:
                epoch_iter = dataloader
            for batch in epoch_iter:
                if self.lambda_video_schedule != "constant":
                    from openwam.model.architectures.dual_system.video_prior_schedule import (
                        compute_scheduled_lambda_video,
                    )

                    self.lambda_video = compute_scheduled_lambda_video(
                        global_step,
                        int(total_steps or 1),
                        start=self.lambda_video_base,
                        end=self.lambda_video_end,
                        warmup_frac=self.lambda_video_warmup_frac,
                        mode=self.lambda_video_schedule,
                    )
                if self._run_seed is not None:
                    step_seed = per_step_seed(self._run_seed, rank=self._rank, step=global_step)
                    torch.manual_seed(step_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(step_seed)
                with self.accelerator.accumulate(self.architecture):
                    losses = self.compute_loss(batch)
                    loss = losses["total"]
                    self.accelerator.backward(loss)

                    grad_norm = torch.tensor(0.0, device=loss.device)
                    if self.accelerator.sync_gradients:
                        grad_norm_val = None
                        if max_grad_norm is not None:
                            grad_norm_val = self.accelerator.clip_grad_norm_(all_params, max_grad_norm)
                        optimizer.step()
                        if scheduler is not None:
                            scheduler.step()
                        optimizer.zero_grad()
                        opt_step += 1
                        # Under DeepSpeed the plugin hands clipping to the engine (it
                        # sets ``gradient_clipping`` in the DS config), so
                        # ``clip_grad_norm_`` returns None. The norm is only recorded
                        # once the engine has run its own step, so read it back after.
                        if grad_norm_val is None:
                            grad_norm_val = self._engine_grad_norm()
                        if grad_norm_val is not None:
                            grad_norm = torch.tensor(float(grad_norm_val), device=loss.device)

                global_step += 1

                metrics = reduce_step_metrics(self.accelerator, losses, grad_norm)

                current_lr = optimizer.param_groups[0]["lr"]
                _now = _time.monotonic()
                steps_per_sec = 1.0 / max(_now - _step_t0, 1e-9)
                _step_t0 = _now

                self.log_step(
                    metrics=metrics,
                    global_step=global_step,
                    opt_step=opt_step,
                    epoch=epoch,
                    lr=current_lr,
                    steps_per_sec=steps_per_sec,
                    batch_size=batch_size,
                    pbar=pbar,
                    wandb_run=wandb_run,
                    debug=debug,
                    output_path=output_path,
                )

                # save_steps: write the weights line (+ the resumable full state when
                # save_full_states_for_resume=true), then prune in lockstep.
                if save_steps and global_step > 0 and global_step % save_steps == 0:
                    save_weights(self.accelerator, self.architecture, output_path, global_step, final=False)
                    if save_full_states_for_resume:
                        save_full_state(self.accelerator, output_path, global_step, opt_step, epoch)
                    if is_main:
                        manage_checkpoints(output_path, keep_last_k)

                if max_steps and global_step >= max_steps:
                    pbar.close()
                    self.finish_training(output_path, global_step, save_steps, keep_last_k, is_main, wandb_run)
                    return

        pbar.close()
        self.finish_training(output_path, global_step, save_steps, keep_last_k, is_main, wandb_run)

    # (2b) Grad-norm read-back for the DeepSpeed path (see the call site in train()).
    def _engine_grad_norm(self):
        """Global grad norm recorded by the DeepSpeed engine, or None.

        ``accelerator.clip_grad_norm_`` returns None whenever the DeepSpeed plugin
        owns clipping; the engine still stores the norm in ``_global_grad_norm``
        during ``optimizer.step()``. Returns a float, or None when unavailable
        (non-DeepSpeed runs, or a deepspeed version without the accessor).
        """
        engine = getattr(getattr(self.accelerator, "deepspeed_engine_wrapped", None), "engine", None)
        getter = getattr(engine, "get_global_grad_norm", None)
        if not callable(getter):
            return None
        try:
            value = getter()
            return None if value is None else float(value)
        except (TypeError, ValueError, RuntimeError):  # pragma: no cover - version dependent
            return None

    # (3) Called by train() first — AdamW over the per-module (action/video) LR param groups.
    def build_optimizer(self) -> torch.optim.Optimizer:
        """AdamW over the per-module (action/video) LR parameter groups."""
        t = self.cfg.training
        params = build_trainable_parameters(
            self,
            action_lr=float(t.action_lr) if getattr(t, "action_lr", None) else None,
            video_lr=float(t.video_lr) if getattr(t, "video_lr", None) else None,
            aux_lr=float(t.aux_lr) if getattr(t, "aux_lr", None) else None,
            aux_gate_zero_wd=bool(getattr(t, "aux_gate_zero_wd", True)),
        )
        betas = tuple(getattr(t, "adam_betas", [0.9, 0.95]))
        # ``optimizer_type`` exists so a single-card smoke can fit in VRAM:
        # fp32 AdamW needs 12 bytes/param of state (72 GB at 6 B trainable),
        # which does not fit on one 97 GB card; 8-bit Adam needs 2 (~12 GB).
        # NOTE: 8-bit changes the optimisation dynamics, so it is for smoke
        # runs only — never for a B0/LV0-comparable A/B.
        optimizer_type = str(getattr(t, "optimizer_type", "adamw")).lower()
        if optimizer_type in ("adam8bit", "adamw8bit", "8bit"):
            try:
                import bitsandbytes as bnb
            except ImportError as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "training.optimizer_type=adam8bit requires bitsandbytes; install it or use adamw."
                ) from exc
            logger.warning("Using 8-bit Adam (bitsandbytes %s): smoke only, not comparable to a fp32 A/B run.", bnb.__version__)
            return bnb.optim.Adam8bit(params, lr=float(t.learning_rate), weight_decay=float(t.weight_decay), betas=betas)
        if optimizer_type != "adamw":
            raise ValueError(f"Unknown training.optimizer_type={optimizer_type!r}; expected 'adamw' or 'adam8bit'.")
        return torch.optim.AdamW(params, lr=float(t.learning_rate), weight_decay=float(t.weight_decay), betas=betas)

    # (4) Called by train() — build the training DataLoader (seeded generator when reproducible).
    def build_dataloader(self, batch_size: int) -> torch.utils.data.DataLoader:
        """Build the training DataLoader.

        ``MixtureDataset`` already owns a shuffled virtual index map and
        reshuffles it in ``set_epoch``.  Do not wrap it in PyTorch's
        ``RandomSampler``: on a large mixture that would build a second full-size
        permutation, convert it to Python integers, and duplicate it in every
        rank. Other datasets keep the standard DataLoader shuffle.

        When ``cfg.project.seed`` is set, wires a per-rank ``generator`` and a
        ``worker_init_fn`` so dataset-side randomness is reproducible across
        runs while keeping per-epoch / per-worker variation.
        """
        from openwam.dataloader.mixture import MixtureDataset

        t = self.cfg.training
        shuffle = not isinstance(self.dataset, MixtureDataset)
        kwargs: dict = dict(
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=int(t.dataset_num_workers),
            collate_fn=list,
            pin_memory=True,
        )
        if not shuffle:
            logger.info(
                "DataLoader shuffle disabled for MixtureDataset; its shuffled index map "
                "is reshuffled by dataset.set_epoch(epoch)."
            )
        if self._run_seed is not None:
            from openwam.train.utils.seeding import dataloader_worker_init_fn, make_dataloader_generator

            kwargs["generator"] = make_dataloader_generator(self._run_seed, rank=self._rank)
            kwargs["worker_init_fn"] = dataloader_worker_init_fn
        return torch.utils.data.DataLoader(self.dataset, **kwargs)

    # (5) Called by train() — linear-warmup + cosine schedule, or None (constant LR / debug).
    def build_lr_scheduler(self, optimizer, total_opt_steps: int, debug: bool = False):
        """Linear-warmup + cosine schedule, or None (constant LR / debug)."""
        t = self.cfg.training
        if debug:
            return None
        if getattr(t, "lr_scheduler", None) == "cosine":
            return build_cosine_scheduler(
                optimizer, total_opt_steps=total_opt_steps, cfg=self.cfg, num_processes=self.accelerator.num_processes
            )
        return None

    # (6) Called by train() — locate/create the run dir and resolve the resume state dir.
    def setup_output_dir(self, debug: bool, resume_path: str | None) -> tuple[str, str | None]:
        """Locate/create the run dir and resolve the resume state dir.

        With a usable resume state the run dir is REUSED (assets/config/norm already
        present); otherwise rank-0 creates a fresh timestamped dir and broadcasts it.
        All ranks resolve ``resume_state_dir`` independently (shared FS, deterministic),
        so a missing-state error raises on every rank without deadlocking the broadcast.
        Returns ``(output_path, resume_state_dir)``.
        """
        base_output_path = getattr(self.cfg.training, "output_path", "./models")
        is_main = self.accelerator.is_main_process

        resume_state_dir = find_latest_accel_state(resume_path) if resume_path else None
        if resume_path and resume_state_dir is None:
            raise FileNotFoundError(
                f"resume_ckpt_path={resume_path} has no usable accel_state_step_*; full states "
                f"are only written when training.save_full_states_for_resume=true (and a finished run drops "
                f"them) — use finetune_ckpt_path to warm-start from weights instead."
            )
        if resume_state_dir is not None:
            output_path = os.path.dirname(resume_state_dir)
            logger.info("[resume] reusing run dir %s (state=%s)", output_path, os.path.basename(resume_state_dir))
            # Keep the checkpoint-dir deploy artifact; refuse resume when it
            # diverges from the dataset transform (legacy or regenerated stats).
            if self.dataset is not None:
                verify_resume_normalization_stats(output_path, self.dataset)
            return output_path, resume_state_dir

        if is_main:
            from datetime import datetime

            run_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            if debug:
                run_dir_name += "_debug"
            output_path = os.path.join(base_output_path, run_dir_name)
            os.makedirs(output_path, exist_ok=True)
            # Self-contained deploy: backbones save assets, then config + action stats.
            # BEFORE save_config so config.yaml carries the merged reconstruction specs.
            self.architecture.save_assets_for_deployment(output_path, self.cfg)
            if self._ckpt_source_dir is not None:
                # Self-contained finetune/resume: model_path may be unreachable,
                # so relay the tokenizer files from the source ckpt dir instead.
                from openwam.train.utils.ckpt_model_loader import copy_ckpt_artifacts

                copy_ckpt_artifacts(self._ckpt_source_dir, output_path)
            save_config(output_path, self.cfg)
            if self.dataset is not None:
                save_normalization_stats(output_path, self.dataset)
        else:
            output_path = None
        import torch.distributed as dist

        path_list = [output_path] if is_main else [None]
        dist.broadcast_object_list(path_list, src=0)
        output_path = path_list[0]
        logger.info("Checkpoints will be saved to %s", output_path)
        return output_path, None

    # (7) Called by train() — wrap architecture/optimizer/dataloader with the DeepSpeed Accelerator.
    def prepare_accelerate(self, optimizer, dataloader, scheduler):
        """Wrap architecture/optimizer/dataloader with the DeepSpeed Accelerator."""
        if os.environ.get("OPENWAM_PARAM_AUDIT", "0") == "1":
            bad, empty, seen = [], [], {}
            for name, param in self.architecture.named_parameters():
                if (not param.is_cuda) or param.is_meta:
                    bad.append((name, str(param.device), tuple(param.shape)))
                if param.numel() == 0:
                    empty.append(name)
                seen.setdefault(param.data_ptr(), []).append(name)
            dup = {k: v for k, v in seen.items() if len(v) > 1}
            logger.error(
                "PARAM_AUDIT rank=%s non_cuda_or_meta=%d sample=%s",
                os.environ.get("RANK", "?"),
                len(bad),
                bad[:6],
            )
            logger.error("PARAM_AUDIT empty=%d sample=%s", len(empty), empty[:6])
            logger.error("PARAM_AUDIT shared_storage=%d sample=%s", len(dup), list(dup.values())[:4])
            if seen:
                biggest = max(
                    ((n, p) for n, p in self.architecture.named_parameters()), key=lambda kv: kv[1].numel()
                )
                over = [(n, p.numel()) for n, p in self.architecture.named_parameters() if p.numel() > 2**31 - 1]
                logger.error(
                    "PARAM_AUDIT largest=%s numel=%d int32_limit=%d over_limit=%s",
                    biggest[0],
                    biggest[1].numel(),
                    2**31,
                    over[:4],
                )
                dtypes = {}
                for n, p in self.architecture.named_parameters():
                    dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + 1
                logger.error("PARAM_AUDIT dtypes=%s", dtypes)
        prepare_args = [self.architecture, optimizer, dataloader]
        if scheduler is not None:
            prepare_args.append(scheduler)
            self.architecture, optimizer, dataloader, scheduler = self.accelerator.prepare(*prepare_args)
        else:
            self.architecture, optimizer, dataloader = self.accelerator.prepare(*prepare_args)
        # After prepare, self.architecture is the wrapped handle used for the loop's
        # forward/backward. Architecture-level helpers must run on the UNDERLYING
        # module, not the wrapper: DeepSpeedEngine.__getattr__ forwards unknown attrs
        # to the inner module, but DistributedDataParallel does NOT — so calling
        # set_dtype_device/move_frozen_to_device on the wrapper would raise
        # AttributeError under a hypothetical plain-DDP accelerator (world_size>1).
        # unwrap_model returns the inner module for both backends (no-op single-GPU,
        # where Accelerate adds no wrapper). NB: this only covers these setup-time
        # helpers — the training loop's self.architecture.prepare_inputs/compute_loss
        # calls would hit the same non-forwarding wrapper if a non-DeepSpeed multi-GPU
        # path is ever reintroduced.
        arch = self.accelerator.unwrap_model(self.architecture)
        # Propagate device down through architecture; frozen modules (T5/VAE) idempotent move.
        arch.set_dtype_device(arch.dtype, self.accelerator.device)
        if bool(cfg_get(self.cfg.training, "offload_text_encoder", False)):
            arch.move_frozen_to_device(self.accelerator.device, names=("vae",))
            vb = getattr(arch, "video_backbone", None)
            te = getattr(vb, "text_encoder", None) if vb is not None else None
            if isinstance(te, torch.nn.Module):
                te.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                logger.info("Offloaded frozen video_backbone.text_encoder to CPU for training (~11 GB VRAM saved)")
        else:
            arch.move_frozen_to_device(self.accelerator.device)
        logger.info(
            "architecture wrapped (%s), device=%s",
            type(self.architecture).__name__,
            self.accelerator.device,
        )
        return optimizer, dataloader, scheduler

    # (8) Called by train() on the resume path — restore full state, map step -> (start_epoch, skip).
    def resume_if_configured(self, resume_state_dir: str, dataloader, grad_accum: int) -> tuple[int, int, int, int]:
        """Load full state (after prepare) and map global_step -> (start_epoch, skip_first_batches).

        Returns (global_step, opt_step, start_epoch, skip).
        """
        is_main = self.accelerator.is_main_process
        if is_main:
            logger.info("[resume] loading Accelerate state from %s", resume_state_dir)
        meta = load_full_state(self.accelerator, resume_state_dir)
        global_step = int(meta.get("global_step", 0))
        # Align global_step to the grad_accum boundary skip was floored to, then derive
        # opt_step from it — otherwise floored-off batches re-train and per-step seeds
        # (keyed on global_step) drift. No-op at grad_accum=1.
        start_epoch, skip, global_step = compute_resume_position(global_step, len(dataloader), grad_accum)
        opt_step = global_step // grad_accum
        if is_main:
            logger.info(
                "[resume] resumed at global_step=%d opt_step=%d epoch=%d skip_first=%d",
                global_step,
                opt_step,
                start_epoch,
                skip,
            )
        return global_step, opt_step, start_epoch, skip

    # (9) Called each step in train()'s loop — joint video-action loss dict (total/video/action).
    def compute_loss(self, batch) -> dict:
        """Compute joint video-action loss. Returns dict: total/video/action."""
        if not isinstance(batch, list):
            batch = [batch]

        inputs = self.architecture.prepare_inputs(batch)
        if self.lambda_action > 0 and inputs.get("actions") is None:
            raise ValueError("lambda_action > 0 but no action in data.")

        result = self.architecture.compute_loss(
            **inputs,
            lambda_video=self.lambda_video,
            lambda_action=self.lambda_action,
            lambda_3d=self.lambda_3d,
            lambda_flow=self.lambda_flow,
            lambda_dino=self.lambda_dino,
            lambda_gemo=self.lambda_gemo,
            lambda_vjepa=self.lambda_vjepa,
        )

        out = {
            "total": result["loss"],
            "video": result.get("loss_video", torch.tensor(0.0)),
            "action": result.get("loss_action", torch.tensor(0.0)),
        }
        # Depth-group arm only: carry the distillation term (and its per-layer
        # breakdown) so the tracker can plot them. A disabled run returns the
        # exact same three keys as before (R1).
        if self.lambda_3d > 0 and "loss_3d" in result:
            out["distill"] = result["loss_3d"]
            per_layer = {
                int(key.rsplit("q", 1)[-1]): value
                for key, value in result.items()
                if key.startswith("loss_3d_q")
            }
            if per_layer:
                out["distill_layers"] = per_layer
        # Flow-group arm only: motion loss plus the diagnostics that decide
        # whether the head learned anything (``flow_epe`` vs ``flow_zero_baseline``).
        if self.lambda_flow > 0 and "loss_flow" in result:
            out["flow"] = result["loss_flow"]
            # Same reason as dino_loss: the bare "flow" key would be dropped by
            # reduce_step_metrics' fixed field vector.
            out["flow_loss"] = result["loss_flow"]
            for key, value in result.items():
                if key.startswith("flow_"):
                    out[key] = value
        # Semantic-group arm only: the distillation term plus the collapse
        # diagnostics (``dino_collapse_ratio`` near 0 means the head outputs a
        # constant and learned nothing, regardless of how good the loss looks).
        if self.lambda_dino > 0 and "loss_dino" in result:
            out["dino"] = result["loss_dino"]
            # ``dino_loss`` (not just ``dino``) so the value rides the aux
            # prefix through reduce_step_metrics, which only aggregates a fixed
            # field vector and would otherwise drop it before log_step sees it.
            out["dino_loss"] = result["loss_dino"]
            for key, value in result.items():
                if key.startswith("dino_"):
                    out[key] = value
        if self.lambda_gemo > 0 and "loss_gemo" in result:
            out["gemo"] = result["loss_gemo"]
            out["gemo_loss"] = result["loss_gemo"]
            for key, value in result.items():
                if key.startswith("gemo_"):
                    out[key] = value
        if self.lambda_vjepa > 0 and "loss_vjepa" in result:
            out["vjepa"] = result["loss_vjepa"]
            out["vjepa_loss"] = result["loss_vjepa"]
            for key, value in result.items():
                if key.startswith("vjepa_"):
                    out[key] = value
        return out

    # (10) Called each step in train()'s loop — progress bar, wandb log, debug loss-history CSV.
    def log_step(
        self,
        *,
        metrics,
        global_step,
        opt_step,
        epoch,
        lr,
        steps_per_sec,
        batch_size,
        pbar,
        wandb_run,
        debug,
        output_path,
    ) -> None:
        """Update progress bar, log to wandb, and (debug) write the loss-history CSV row."""
        labels = [("action", "loss_action")]
        if metrics.get("loss_3d") is not None:
            labels.append(("3d", "loss_3d"))
        # Flow-group arm only: motion loss plus its diagnostics. The decisive
        # signal is ``flow_epe`` < ``flow_zero_baseline`` — if the head merely
        # predicts zeros the EPE equals the zero baseline and the aux stream is
        # effectively unwired (nothing else in the run reveals that).
        flow_metrics = {key: value for key, value in metrics.items() if key.startswith("flow_")}
        if "flow_loss" in metrics:
            labels.append(("flow", "flow_loss"))
        # Semantic-group arm only: distillation loss plus the collapse
        # diagnostics. ``cratio`` = pred_std / teacher_std; a value near 0 means
        # the readout is emitting a constant vector (loss still looks fine).
        dino_metrics = {key: value for key, value in metrics.items() if key.startswith("dino_")}
        if "dino_loss" in metrics:
            labels.append(("dino", "dino_loss"))
        gemo_metrics = {key: value for key, value in metrics.items() if key.startswith("gemo_")}
        if "gemo_loss" in metrics:
            labels.append(("gemo", "gemo_loss"))
        vjepa_metrics = {key: value for key, value in metrics.items() if key.startswith("vjepa_")}
        if "vjepa_loss" in metrics:
            labels.append(("vjepa", "vjepa_loss"))
        loss_total = metrics["loss_total"]
        loss_video = metrics["loss_video"]
        grad_norm = metrics["grad_norm"]

        if pbar is not None:
            postfix = {"loss": f"{loss_total:.4f}", "video": f"{loss_video:.4f}"}
            for name, key in labels:
                postfix[name] = f"{metrics[key]:.4f}"
            if flow_metrics:
                postfix["epe"] = f"{flow_metrics.get('flow_epe', float('nan')):.3f}"
                postfix["zero"] = f"{flow_metrics.get('flow_zero_baseline', float('nan')):.3f}"
            if dino_metrics:
                postfix["cratio"] = f"{dino_metrics.get('dino_collapse_ratio', float('nan')):.2f}"
            postfix["lr"] = f"{lr:.2e}"
            postfix["epoch"] = epoch
            pbar.set_postfix(postfix)
            pbar.update(1)

        if wandb_run is not None:
            num_procs = self.accelerator.num_processes if self.accelerator is not None else 1
            log_dict = {
                "train/loss": loss_total,
                "train/loss_video": loss_video,
                "train/grad_norm": grad_norm,
                "train/lr": lr,
                "performance/steps_per_sec": steps_per_sec,
                "performance/samples_per_sec": steps_per_sec * batch_size * num_procs,
            }
            for name, key in labels:
                log_dict[f"train/loss_{name}"] = metrics[key]
            for key, value in flow_metrics.items():
                log_dict[f"train/{key}"] = value
            for key, value in dino_metrics.items():
                log_dict[f"train/{key}"] = value
            for key, value in gemo_metrics.items():
                log_dict[f"train/{key}"] = value
            for key, value in vjepa_metrics.items():
                log_dict[f"train/{key}"] = value
            # Per-readout-layer distillation terms (main rank only — they are
            # not cross-rank reduced).
            for layer_id, value in (metrics.get("distill_layers") or {}).items():
                log_dict[f"train/loss_3d_q{layer_id}"] = value
            # W14-7: live Flamingo-MoT & repr_gate opening telemetry (no-op when no gate active)
            from openwam.model.architectures.dual_system.aux_selfcheck import collect_aux_gate_telemetry

            unwrapped_arch = self.accelerator.unwrap_model(self.architecture) if hasattr(self, "accelerator") else self.architecture
            for gkey, gval in collect_aux_gate_telemetry(unwrapped_arch).items():
                log_dict[f"train/{gkey}"] = gval
            wandb_run.log(log_dict, step=global_step)

        if not debug:
            return
        is_main = self.accelerator is None or self.accelerator.is_main_process
        if not is_main:
            return
        loss_parts = " ".join(f"{name}={metrics[key]:.6f}" for name, key in labels)
        flow_part = ""
        if flow_metrics:
            flow_part = (
                f"epe={flow_metrics.get('flow_epe', float('nan')):.6f} "
                f"zero={flow_metrics.get('flow_zero_baseline', float('nan')):.6f} "
                f"vis={flow_metrics.get('flow_visible_ratio', float('nan')):.4f} "
            )
        dino_part = ""
        if dino_metrics:
            dino_part = (
                f"cratio={dino_metrics.get('dino_collapse_ratio', float('nan')):.4f} "
                f"pstd={dino_metrics.get('dino_pred_std', float('nan')):.4f} "
                f"cos={dino_metrics.get('dino_cos', float('nan')):.4f} "
            )
        msg = (
            f"[debug][step {global_step:04d} opt {opt_step:04d}] "
            f"loss={loss_total:.6f} video={loss_video:.6f} {loss_parts} "
            f"{flow_part}"
            f"{dino_part}"
            f"grad_norm={grad_norm:.6f} lr={lr:.3e} epoch={epoch} "
            f"steps_per_sec={steps_per_sec:.3f}"
        )
        logger.info(msg)
        if pbar is not None:
            pbar.write(msg)
        else:
            print(msg, flush=True)

        if output_path:
            write_debug_loss_row(
                output_path,
                labels=labels,
                metrics=metrics,
                global_step=global_step,
                opt_step=opt_step,
                epoch=epoch,
                lr=lr,
                steps_per_sec=steps_per_sec,
            )

    # (11) Called on every train() exit — final weights, drop resume state, close wandb.
    def finish_training(
        self,
        output_path: str,
        global_step: int,
        save_steps,
        keep_last_k: int,
        is_main: bool,
        wandb_run,
    ) -> None:
        """Unified teardown for every exit path: final weights, drop resume state, close wandb.

        Falsy ``save_steps`` = a profiling/no-write run, so no final artifact (matches the
        periodic-save gating). After the final weights land, ``finalize_keep_weights_only``
        removes every ``accel_state_step_*`` and retains the configured number of recent
        weight checkpoints (rank-0, post-barrier).
        """
        if save_steps:
            save_weights(self.accelerator, self.architecture, output_path, global_step, final=True)
        self.accelerator.wait_for_everyone()
        if is_main:
            finalize_keep_weights_only(output_path, keep_last_k)
        if wandb_run is not None:
            wandb_run.finish()
