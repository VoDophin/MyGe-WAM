"""Abstract base class for WAM (World-Action Model) architectures.

Supported architecture families:

1. **Single System** (`framework=single_system`)
   Action tokens are concatenated to the video DiT sequence and ride
   through the shared blocks. Variants: `vanilla` (no extra capacity) /
   `moe` (expert FFN at selected layers).

2. **Dual-System** (`framework=dual_system`)
   A separate ActionDiT consumes features from the video DiT. Variants:
   `joint_cross_attn` (bridge cross-attention after a full video forward)
   / `joint_self_attn` (MMDiT-style mixed attention at every layer, driven
   by :class:`DualSystemMoTDriver`).

3. **Tri-System** (`framework=tri_system`)
   Motus-style mixture of transformers: Wan video DiT + action expert +
   frozen VLM / understanding expert, with mixed attention implemented via
   the video backbone adapter.

Each architecture composes the backbones it owns and implements its own
``forward()``.
"""

import functools
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn

from openwam.model.compile_options import compile_enabled


def _wrap_single_forward(module: nn.Module) -> None:
    """Wrap a single module's ``forward`` in ``torch.no_grad``. Idempotent."""
    if getattr(module, "_openwam_no_grad_wrapped", False):
        return
    original_forward = module.forward

    @functools.wraps(original_forward)
    def wrapped(*args, **kwargs):
        with torch.no_grad():
            return original_forward(*args, **kwargs)

    module.forward = wrapped
    module._openwam_no_grad_wrapped = True


def _wrap_forward_in_no_grad(module: nn.Module) -> None:
    """Wrap ``forward`` of ``module`` AND every submodule in its subtree in ``torch.no_grad``.

    Recursion matters because callers commonly bypass the root forward and call a
    nested submodule directly. The canonical case in OpenWAM is
    ``Qwen3VLBackbone.extract_features`` which calls ``self.vlm_model.model(...)``
    (the inner ``Qwen3VLModel``, skipping the LM head) — wrapping only
    ``vlm_model.forward`` would leave that path grad-tracking. Recursively wrapping
    every descendant makes the semantic complete: any entry point into the frozen
    subtree is in ``no_grad``.

    Idempotent — a marker attribute on each module prevents double-wrapping if
    ``freeze_modules`` runs more than once. ``nn.Module.modules()`` deduplicates
    via its internal memo, so cyclic registrations (e.g. test fakes with
    ``self.model = self``) are visited once.

    Safe to apply to any module: if the caller already wraps the call in a
    ``no_grad`` context (e.g. ``prepare_inputs``), the inner ``no_grad`` is a
    no-op; if the caller is inside a grad-tracking forward (the tri_system VLM
    case this actually saves memory in), it short-circuits activation saving.

    **Subtree-level semantic, not per-parameter**: a trainable child under a frozen
    parent will NOT receive gradients, because every descendant ``forward`` is
    wrapped in ``no_grad``. For partial-freeze setups (e.g. LoRA on a frozen base,
    or training only the LM head of an otherwise frozen VLM), do NOT pass the
    parent's dotted path to ``freeze_modules``; pass the specific leaves you want
    frozen instead. The current freeze list in ``configs/model/*.yaml``
    only names complete subtrees, so this limitation does not bite today.
    """
    for sub in module.modules():
        _wrap_single_forward(sub)


logger = logging.getLogger(__name__)

# Prefix for VLM backbone parameters in the architecture state_dict.
# VLM weights are saved as a separate checkpoint directory (not in safetensors)
# to avoid tied-weight deduplication complexity.
VLM_STATE_DICT_PREFIX = "vlm_backbone."


def _exclude_vlm_from_state_dict(state_dict: dict[str, "Tensor"]) -> dict[str, "Tensor"]:
    """Filter out VLM backbone parameters from a state dict.

    Note: this exclusion is prefix-based (``vlm_backbone.*``).  Future
    trainable modules on the VLM (e.g. LoRA adapters) must be registered at
    the architecture top level (as siblings of ``vlm_backbone``), NOT as
    children under ``vlm_backbone``, otherwise they will be silently excluded
    from the checkpoint.
    """
    return {k: v for k, v in state_dict.items() if not k.startswith(VLM_STATE_DICT_PREFIX)}


def _assert_decode_video_supported(vb) -> None:
    """Fail-fast guard for ``generate(decode_video=True)`` against backbones
    wired to an irreversible external encoder (DINOv3 / V-JEPA2).

    Silently returning ``video=None`` would mask a config mismatch (the
    caller asked for pixels but the encoder cannot produce them). Pulled
    out of :meth:`BaseWAMArchitecture.generate` so it is independently
    unit-testable without standing up the full denoising loop.
    """
    enc = vb.external_encoder
    if enc is not None and not enc.properties.pixel_decode:
        raise ValueError(
            f"generate(decode_video=True) but the configured encoder "
            f"({type(enc).__name__}) is irreversible (properties.pixel_decode=False). "
            "Pass decode_video=False to retrieve raw latents."
        )


if TYPE_CHECKING:
    from openwam.model.action_backbone.base import ActionDiTBackbone, SharedActionBackbone
    from openwam.model.video_backbone.base import VideoBackbone

    AnyActionBackbone = Union["ActionDiTBackbone", "SharedActionBackbone"]


@dataclass
class ActionState:
    """Mutable state container used by the joint self-attention path.

    Only ``DualSystemSelfAttnArchitecture`` needs this — its action stream is
    threaded through ``DualSystemMoTDriver``, which mutates the payload across
    layers. SingleSystem and DualSystem cross-attn don't go through this
    container.

    Fields:
        action_latents: (B, T_action, action_dim) noisy actions (input to forward).
        timestep: action diffusion timestep (raw shape preserved for the action
            backbone's internal use).
        payload: backbone-specific per-forward state (typically
            ``ActionDiTState``).
    """

    action_latents: Optional[Tensor] = None
    timestep: Optional[Tensor] = None
    payload: Optional[Any] = None


class BaseWAMArchitecture(ABC, nn.Module):
    """Base class for WAM architecture variants.

    Composes a ``video_backbone`` and an ``action_backbone`` plus optional
    extra backbones. Subclasses instantiate the appropriate action backbone
    subclass in ``__init__`` and own the complete ``forward()`` control flow.

    Args:
        cfg: Architecture-specific configuration (OmegaConf DictConfig or dict).
    """

    # --- Construction & config resolution ---

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg
        self.video_backbone: Optional["VideoBackbone"] = None
        self.action_backbone: Optional["AnyActionBackbone"] = None
        self._device = torch.device("cuda")
        self._dtype = torch.bfloat16

        # Forward-time training runtime flags. Trainer calls
        # ``set_training_runtime`` once during construction so ``prepare_inputs``
        # can read these without the trainer having to thread them through.
        self._use_gradient_checkpointing = False
        self._use_gradient_checkpointing_offload = False
        self._max_timestep_boundary = 1.0
        self._min_timestep_boundary = 0.0

        # Optional action normalizer for deployment. ``generate`` uses it to
        # return real-scale actions; deploy-side proprio preprocessing uses it
        # to normalize raw robot state into the model's training space.
        self.normalizer = None

        if cfg is not None:
            self._init_video_backbone(cfg)

    @staticmethod
    def _cfg_get(cfg, key, default=None):
        if cfg is None:
            return default
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        return getattr(cfg, key, default)

    def _init_video_backbone(self, cfg):
        """Build video backbone from config.

        Supports two source types in ``cfg.video_backbone``:
        - ``_source``: direct model directory or dict with components → deploy-time path
        - ``name``: registry key → training-time path

        Both paths flow through the public :func:`build_video_backbone`.

        Optional ``video_backbone.encoder`` block (yaml-whitelisted to
        ``{name, model_path}``) swaps the backbone's native VAE for an
        external :class:`VideoEncoder`. The encoder block is **only** read
        when ``video_backbone.from_scratch=true`` — the DiT must be
        reinitialized when its latent space changes. When the block is set
        but ``from_scratch=false`` we silently route through the native
        ``pipe.vae`` (with an INFO log explaining what happened) so that the
        default yaml's documentation-friendly ``encoder:`` block doesn't
        break the default training command.
        """
        from openwam.model.video_backbone import build_video_backbone

        vb_cfg = cfg.get("video_backbone", {}) if isinstance(cfg, dict) else getattr(cfg, "video_backbone", None)
        if vb_cfg is None:
            return

        source = vb_cfg.get("_source") if isinstance(vb_cfg, dict) else getattr(vb_cfg, "_source", None)
        vb_name = vb_cfg.get("name") if isinstance(vb_cfg, dict) else getattr(vb_cfg, "name", None)
        from_scratch = bool(self._cfg_get(vb_cfg, "from_scratch", False))

        # ------------------------------------------------------------------
        # External encoder gate. Four cases, only one of which builds an
        # encoder:
        #   - encoder set + from_scratch=true  → build external encoder
        #   - encoder set + from_scratch=false → INFO log + skip (silent
        #     ignore is the right UX since the default yaml ships an
        #     encoder: block for documentation discoverability, and we
        #     don't want the default training command to fail)
        #   - encoder unset + from_scratch=true → reset DiT weights only
        #   - encoder unset + from_scratch=false → no-op (default path)
        # ------------------------------------------------------------------
        enc_cfg = vb_cfg.get("encoder") if isinstance(vb_cfg, dict) else getattr(vb_cfg, "encoder", None)
        external_encoder = None
        # Single gate, identical for training and deploy: encoder block is
        # honored ONLY when ``from_scratch=true``. The framework yamls ship
        # an inline ``encoder:`` block for discoverability even at default
        # ``from_scratch=false`` — that block must be
        # silently ignored on both paths so default training and deploy of
        # ``from_scratch=false`` checkpoints (state_dict topology
        # ``_pipe.vae.*``) keep working bit-exactly.
        if enc_cfg is not None and from_scratch:
            if source is None:
                # Training: build the encoder from yaml + model_path.
                from openwam.model.video_backbone.encoder import build_video_encoder

                external_encoder = build_video_encoder(enc_cfg)
            else:
                # Deploy: reconstruct the encoder skeleton from the saved
                # components entry; weights filled in by the architecture's
                # subsequent ``load_checkpoint`` strict load. ``source`` is
                # the dict produced by deploy/model_loader.py. ``_ckpt_dir``
                # is plumbed onto ``vb_cfg`` by model_loader and forwarded
                # to :meth:`VideoEncoder.from_skeleton` so each encoder can
                # consult the checkpoint-local artifacts that its
                # :meth:`VideoEncoder.save_deploy_assets` wrote at save
                # time. For example, V-JEPA 2.1 prefers
                # ``<ckpt_dir>/manifest.json`` with a fallback to
                # ``encoder.model_path``. The user-side weight directory does
                # not need to be reachable on the deploy host.
                ckpt_dir_for_encoder = (
                    vb_cfg.get("_ckpt_dir") if isinstance(vb_cfg, dict) else getattr(vb_cfg, "_ckpt_dir", None)
                )
                external_encoder = self._build_external_encoder_skeleton(enc_cfg, source, ckpt_dir=ckpt_dir_for_encoder)
        elif enc_cfg is not None and source is None:
            # Training with encoder block set but from_scratch=false. Two
            # sub-cases:
            #   (a) ``encoder.name == "wan22_vae"`` (the default-yaml template
            #       value) — stay silent (INFO only). Native ``pipe.vae``
            #       and the wan22_vae external encoder are bit-identical, so
            #       nothing is lost; the default yaml ships the
            #       ``encoder:`` block as a discoverable hint and
            #       fail-fast here would break every default config.
            #   (b) ``encoder.name`` is anything else (``vjepa21`` /
            #       ``dinov3`` / ...) — that is an explicit
            #       choice that *cannot* take effect under
            #       ``from_scratch=false``: the pre-trained DiT's first
            #       conv channels are bound to the native Wan VAE's
            #       ``z_dim`` and there is no way to wire a different
            #       encoder's latent space through without re-initializing
            #       the DiT. Silently INFO-logging would produce a Wan-VAE
            #       run that *looks* like a V-JEPA run from the yaml, so
            #       fail-fast.
            enc_name = ""
            if isinstance(enc_cfg, dict):
                enc_name = str(enc_cfg.get("name", ""))
            else:
                enc_name = str(getattr(enc_cfg, "name", ""))
            if enc_name and enc_name != "wan22_vae":
                raise ValueError(
                    f"video_backbone.encoder.name='{enc_name}' is incompatible "
                    "with from_scratch=false: the pre-trained DiT's first conv "
                    "channels are bound to native Wan VAE's z_dim and cannot "
                    "consume a different encoder's latent space. Set "
                    "from_scratch=true to activate the encoder swap (and re-init "
                    "the DiT), or remove the encoder block to keep the native "
                    "Wan VAE path."
                )
            logger.info(
                "video_backbone.encoder is set but from_scratch=false; "
                "encoder block IGNORED, using native pipe.vae. Set from_scratch=true "
                "to activate the encoder swap."
            )

        text_dim = self._cfg_get(cfg, "text_dim", None)
        text_dim = None if text_dim in (None, 0) else int(text_dim)
        if source is not None:
            ckpt_dir = vb_cfg.get("_ckpt_dir") if isinstance(vb_cfg, dict) else getattr(vb_cfg, "_ckpt_dir", None)
            # Resume builds from ckpt_dir but never loads a state_dict here (see
            # train/utils/ckpt_model_loader), so a backbone that would otherwise
            # leave a meta shell has to allocate real storage instead.
            materialize = bool(
                vb_cfg.get("_materialize_weights")
                if isinstance(vb_cfg, dict)
                else getattr(vb_cfg, "_materialize_weights", False)
            )
            self.video_backbone = build_video_backbone(
                vb_name,
                cfg,
                source=source,
                device="cpu",
                ckpt_dir=ckpt_dir,
                materialize_weights=materialize,
                external_encoder=external_encoder,
                text_dim=text_dim,
            )
        elif vb_name is not None:
            self.video_backbone = build_video_backbone(
                vb_name, cfg, external_encoder=external_encoder, text_dim=text_dim
            )

        # Cross-check: yaml-declared temporal contract must match what the
        # backbone actually exposes (sourced from external encoder spec on the
        # external path, native VAE defaults otherwise). Drift here would let
        # the dataloader enforce the wrong divisibility rule and let the
        # mask-downsampler produce a wrong-length tail, so we fail-fast at
        # backbone init. We read from the backbone (not directly from the
        # encoder spec) so the contract has a single owner — see A1's
        # dit_patch_size ABC-property design.
        if self.video_backbone is not None:
            declared_tc = self._cfg_get(vb_cfg, "temporal_compression", 4)
            declared_causal = self._cfg_get(vb_cfg, "causal_temporal", True)
            actual_tc = self.video_backbone.temporal_compression
            actual_causal = self.video_backbone.causal_temporal
            if external_encoder is not None:
                encoder_src = f"external encoder {type(external_encoder).__name__}"
            else:
                encoder_src = "native VAE"
            if (declared_tc, declared_causal) != (actual_tc, actual_causal):
                raise ValueError(
                    f"video_backbone.temporal_compression / causal_temporal yaml "
                    f"({declared_tc}, {declared_causal}) does not match {encoder_src} "
                    f"({actual_tc}, {actual_causal}). Update the yaml fields to match."
                )

        # Optional from-scratch DiT: keep the Wan video backbone structure
        # but discard the loaded DiT weights and re-randomize them in place.
        # VAE and the text encoder stay pretrained and are frozen by the
        # training strategy yaml. Reproducibility comes from
        # ``cfg.project.seed`` which ``OpenWAMTrainer`` applies before
        # architecture construction. Applies uniformly to every architecture
        # that builds its video backbone via this method (dual_system /
        # single_system / tri_system).
        #
        # IMPORTANT: gated on ``source is None`` (training path only). On
        # deploy, ``cfg.video_backbone.from_scratch`` is True because the
        # config was saved from a from-scratch training run, but DiT weights
        # come from the checkpoint, NOT from a re-initialization. Calling
        # reinit here would silently wipe the trained DiT weights and the
        # subsequent ``load_checkpoint`` would overwrite them again — wasted
        # work in the best case, but if the checkpoint had any missing keys
        # the strict load would surface them against zeroed weights instead
        # of the random init, masking the diagnostic.
        # Both the training reset (source is None) and the deploy reshape-only
        # path (source set + external encoder) are owned by the backbone via the
        # ``reinit_for_from_scratch`` contract — the architecture never
        # reaches into ``vb.dit`` / ``wan.reinit``. Non-Wan backbones raise
        # NotImplementedError, so this stays gated on from_scratch.
        if self.video_backbone is not None and from_scratch:
            self.video_backbone.reinit_for_from_scratch(
                external_encoder=external_encoder,
                source=source,
            )

    @staticmethod
    def _build_external_encoder_skeleton(enc_cfg, source, *, ckpt_dir=None):
        """Deploy-time external encoder constructor.

        Reads the encoder ``name`` and reaches into the saved ``source`` dict
        for the ``components`` list to find the ``attr == "vae"`` entry. That
        entry's ``model_class`` / ``extra_kwargs`` is handed to the
        encoder class's :meth:`VideoEncoder.from_skeleton` classmethod,
        which instantiates the underlying module with zero weights. The
        architecture's :meth:`load_checkpoint` strict load fills in the
        weights immediately after.

        ``ckpt_dir`` is forwarded to ``from_skeleton`` so encoders that
        depend on side files can read them from the checkpoint dir itself,
        not from the user-side weight directory. Two patterns coexist:
        V-JEPA 2.1 prefers ``<ckpt_dir>/manifest.json`` and falls back to
        ``encoder.model_path`` for older checkpoints.

        Refuses to silently fall back to the native VAE path here: if the
        cfg has an encoder block but the components list is missing a vae
        entry (e.g. corrupted save), raise so the operator sees the
        mismatch up front.
        """
        from openwam.model.video_backbone.encoder import _VIDEO_ENCODER_REGISTRY

        enc_name = enc_cfg["name"] if isinstance(enc_cfg, dict) else enc_cfg.name
        if enc_name not in _VIDEO_ENCODER_REGISTRY:
            available = ", ".join(sorted(_VIDEO_ENCODER_REGISTRY)) or "(none)"
            raise KeyError(f"Unknown video encoder '{enc_name}'. Available: {available}")

        components = (source or {}).get("components") if isinstance(source, dict) else None
        if not components:
            raise RuntimeError(
                "Deploy with encoder block but saved config has no "
                "video_backbone.components — cannot reconstruct encoder skeleton. "
                "Re-save the checkpoint with the current code, or strip the "
                "encoder block from config.yaml to fall back to native VAE."
            )
        vae_entry = next((e for e in components if e.get("attr") == "vae"), None)
        if vae_entry is None:
            raise RuntimeError(
                "Deploy with encoder block but components list has no attr=vae "
                "entry to construct the encoder skeleton from."
            )
        encoder_cls = _VIDEO_ENCODER_REGISTRY[enc_name]
        return encoder_cls.from_skeleton(vae_entry, encoder_cfg=enc_cfg, ckpt_dir=ckpt_dir)

    def _resolve_video_dim(self, cfg) -> int:
        """Resolve video_dim from config or video_backbone; raise if neither provides it."""
        dim = int(cfg.get("video_dim", 0)) if isinstance(cfg, dict) else int(getattr(cfg, "video_dim", 0))
        if dim == 0 and self.video_backbone is not None:
            dim = self.video_backbone.dim
        if not dim:
            raise ValueError("video_dim must be specified in config or inferred from video_backbone")
        return dim

    # --- Backbone composition ---

    @property
    def backbones(self) -> dict[str, nn.Module]:
        """All backbone modules owned by this architecture.

        Subclasses with additional backbones (e.g. TriSystem with a VLM
        backbone) should override this to include them. The returned dict
        is used by ``init_training_schedulers``, ``set_dtype_device``,
        ``move_frozen_to_device``, and ``save_assets_for_deployment`` to iterate
        over all backbones generically.
        """
        result = {}
        if self.video_backbone is not None:
            result["video_backbone"] = self.video_backbone
        if self.action_backbone is not None:
            result["action_backbone"] = self.action_backbone
        return result

    # --- Action-side properties (delegate to action_backbone) ---

    @property
    def action_scheduler(self):
        """Flow-matching scheduler for the action stream (owned by action_backbone)."""
        if self.action_backbone is None:
            raise RuntimeError("action_backbone is not initialized")
        return self.action_backbone.scheduler

    @property
    def video_scheduler(self):
        """Flow-matching scheduler for the video stream (owned by video_backbone)."""
        if self.video_backbone is None:
            raise RuntimeError("video_backbone is not initialized")
        return self.video_backbone.scheduler

    @property
    def external_encoder(self):
        """The video backbone's external encoder, or ``None`` (native VAE / no video
        backbone). Train/deploy read this instead of reaching into video_backbone
        internals (the layering boundary: only the architecture talks to backbones)."""
        vb = self.video_backbone
        return vb.external_encoder if vb is not None else None

    @property
    def action_dim(self) -> int:
        return self.action_backbone.action_dim if self.action_backbone is not None else 0

    @property
    def bridge_layers(self) -> tuple:
        return self.action_backbone.bridge_layers if self.action_backbone is not None else ()

    @property
    def uses_proprioception(self) -> bool:
        return bool(getattr(self, "_use_proprioception_context", False)) or (
            self.action_backbone is not None and self.action_backbone.uses_proprioception
        )

    # --- Proprio-as-context conditioning ---

    def _init_proprio_context(self, cfg, *, text_dim: int = 4096) -> None:
        """Initialize FastWAM-style proprio-as-context conditioning."""
        enabled = bool(self._cfg_get(cfg, "use_proprioception", False))
        self._use_proprioception_context = enabled
        self.proprio_encoder: Optional[nn.Module] = None
        self.proprio_dim = 0
        self.context_dim = int(text_dim)
        if not enabled:
            return
        state_dim = int(self._cfg_get(cfg, "state_dim", 0) or 0)
        if state_dim <= 0:
            raise ValueError("use_proprioception=True requires explicit state_dim for context-token proprio.")
        self.proprio_dim = state_dim
        self.proprio_encoder = nn.Linear(state_dim, self.context_dim)

    def _append_proprio_context_token(self, pipeline_inputs: dict, proprio: Optional[Tensor]) -> dict:
        """Append one proprio token to raw text context and extend context_mask.

        If the caller passed a per-sample mask via ``pipeline_inputs['_proprio_sample_mask']``
        (shape (B,) or (B, 1) bool), masked samples get a zero token and a False
        attention mask entry. This isolates proprio_encoder gradients on those
        samples (input * 0 -> weight grad = 0; attention mask cuts the forward path).
        """
        # Always strip the internal routing key so it doesn't leak into downstream forwards,
        # even when proprio context is globally disabled.
        pipeline_inputs = dict(pipeline_inputs)
        sample_mask = pipeline_inputs.pop("_proprio_sample_mask", None)

        if not bool(getattr(self, "_use_proprioception_context", False)):
            return pipeline_inputs
        if self.proprio_encoder is None:
            raise RuntimeError("proprio context is enabled but proprio_encoder is not initialized.")
        if proprio is None:
            raise ValueError("use_proprioception=True requires `proprio` from sample['proprio'] or obs['state'].")
        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)
        elif proprio.ndim == 3 and proprio.shape[1] == 1:
            proprio = proprio[:, 0, :]
        if proprio.ndim != 2:
            raise ValueError(f"proprio must be [B, D] or [B, 1, D], got shape {tuple(proprio.shape)}")
        if proprio.shape[1] != self.proprio_dim:
            raise ValueError(f"proprio last dim must be {self.proprio_dim}, got {proprio.shape[1]}")

        context = pipeline_inputs["context"]
        if context.shape[0] != proprio.shape[0]:
            if proprio.shape[0] == 1 and context.shape[0] > 1:
                proprio = proprio.expand(context.shape[0], -1)
            else:
                raise ValueError(
                    f"Batch mismatch between context and proprio: {context.shape[0]} vs {proprio.shape[0]}"
                )

        # Normalize sample_mask to (B, 1) bool on context's device.
        # Accepted incoming shapes (after stacking in _collect_inputs):
        #   * (B,)         — legacy 1D enable-per-sample
        #   * (B, 1)       — legacy "rank-2 enable"
        #   * (B, 1, D)    — 2D per-dim mask emitted by the post-migration
        #                    RoboCOIN/EgoDex/RoboTwin/OXE readers; the
        #                    sample-level enable is ``mask.any(dim=-1)`` so any
        #                    real dim still gates the token in.
        if sample_mask is None:
            sample_mask = torch.ones(
                (proprio.shape[0], 1),
                dtype=torch.bool,
                device=context.device,
            )
        else:
            sample_mask = sample_mask.to(device=context.device, dtype=torch.bool)
            if sample_mask.ndim == 3:
                # (B, 1, D) -> (B, 1): True if any per-dim slot is real
                sample_mask = sample_mask.any(dim=-1)
            elif sample_mask.ndim == 1:
                sample_mask = sample_mask.unsqueeze(-1)
            if sample_mask.shape != (proprio.shape[0], 1):
                raise ValueError(
                    f"_proprio_sample_mask shape {tuple(sample_mask.shape)} must be ({proprio.shape[0]}, 1)"
                )

        proprio_token = (
            self.proprio_encoder(proprio.to(device=context.device, dtype=self.proprio_encoder.weight.dtype))
            .to(dtype=context.dtype)
            .unsqueeze(1)
        )
        # Token * mask cuts the weight grad for mask=False samples
        # (input goes to zero so the encoder weight gradient contribution is zero).
        sample_mask_f = sample_mask.to(proprio_token.dtype).unsqueeze(-1)  # (B, 1, 1)
        proprio_token = proprio_token * sample_mask_f

        context_mask = pipeline_inputs.get("context_mask")
        if context_mask is None:
            seq_lens = pipeline_inputs.get("seq_lens")
            if seq_lens is not None:
                seq_lens = seq_lens.to(device=context.device)
                positions = torch.arange(context.shape[1], device=context.device).unsqueeze(0)
                context_mask = positions < seq_lens.unsqueeze(1)
            else:
                context_mask = torch.ones((context.shape[0], context.shape[1]), dtype=torch.bool, device=context.device)
        else:
            context_mask = context_mask.to(device=context.device, dtype=torch.bool)

        updated = dict(pipeline_inputs)
        updated["context"] = torch.cat([context, proprio_token], dim=1)
        updated["context_mask"] = torch.cat([context_mask, sample_mask], dim=1)
        # The appended proprio token can sit after padded text tokens, so the
        # resulting valid tokens are not necessarily a contiguous prefix.
        # Keep the original text seq_lens and make context_mask authoritative.
        return updated

    # --- Device / dtype (top-level authority) ---

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def set_dtype_device(self, dtype: torch.dtype, device: torch.device) -> None:
        """Dispatch to each backbone — they own their own dtype/device handling."""
        self._dtype = dtype
        self._device = device
        proprio_encoder = getattr(self, "proprio_encoder", None)
        if proprio_encoder is not None:
            proprio_encoder.to(dtype=dtype, device=device)
        for bb in self.backbones.values():
            bb.set_dtype_device(dtype, device)
        # Auxiliary streams are registered directly on the architecture, *not*
        # inside a backbone, so the dispatch above never reaches them and they
        # would stay on CPU (their creation device). A CPU parameter is fatal
        # for multi-GPU: DeepSpeed's ``_broadcast_model`` feeds it to NCCL and
        # the process dies with "CUDA error: an illegal memory access" before
        # the first step. Single-GPU hides it because the broadcast is a no-op.
        for aux_name in (
            "depth_group_stream",
            "flow_group_stream",
            "dino_group_stream",
            "gemo_group_stream",
            "vjepa_group_stream",
        ):
            aux = getattr(self, aux_name, None)
            if aux is not None:
                aux.to(device=device, dtype=dtype)

    # --- Normalizer (deployment) ---

    def attach_normalizer(self, normalizer) -> None:
        """Attach (or clear) an action normalizer used by ``generate``.

        Deployment paths build the same normalizer used by training from
        ``normalization_stats.npy``. ``generate`` uses it to return real-scale actions,
        while server-side proprio preprocessing uses it to normalize raw robot
        state into the model's training space. Pass ``None`` to clear.
        """
        self.normalizer = normalizer

    def normalize_deploy_proprio(self, proprio):
        """Normalize raw deploy proprio (array-like) into a float32 tensor; ``None`` passes through.

        The denoising loop re-casts to the model device/dtype, so a CPU tensor is fine.
        """
        if proprio is None:
            return None

        import numpy as np
        import torch

        arr = np.asarray(proprio, dtype=np.float32)
        normalizer = getattr(self, "normalizer", None)
        if normalizer is not None:
            arr = normalizer.normalize(arr)
        return torch.from_numpy(arr)

    # --- Checkpoint save / load ---

    def save_checkpoint(self, path: str, *, state_dict: dict | None = None) -> None:
        """Save architecture state to safetensors. VLM params excluded (saved separately).

        ``state_dict`` defaults to ``self.state_dict()`` (deploy export); the
        trainer passes a gathered state_dict (ZeRO/DDP all-gather) instead.
        """
        from safetensors.torch import save_file

        if state_dict is None:
            state_dict = self.state_dict()
        state_dict = _exclude_vlm_from_state_dict(state_dict)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        save_file(state_dict, path)

    def load_checkpoint(
        self,
        path: str,
        strict: bool = True,
        *,
        allow_missing_aux_stream: bool = False,
    ) -> None:
        """Load architecture state from a safetensors checkpoint.

        VLM backbone weights are not stored in the safetensors file (they
        are saved as a separate directory). When a VLM backbone is present,
        missing ``vlm_backbone.*`` keys are tolerated; unexpected or missing
        non-VLM keys still raise under ``strict=True``.

        When ``allow_missing_aux_stream=True`` (finetune warm-start from a B0
        checkpoint into a newly enabled depth/flow/dino/gemo/vjepa arm), missing
        keys under ``*_group_stream.*`` are tolerated and left randomly
        initialized while all backbone/action missing keys and all unexpected
        keys still fail loudly. Deployment ALWAYS keeps this ``False``.

        Meta-device sub-modules (self-contained deploy empty shells built
        via ``from_empty`` / ``init_empty_weights``) need
        ``load_state_dict(..., assign=True)`` — the default in-place copy is
        a silent no-op against meta tensors and leaves the shells
        unpopulated. ``assign=True`` rebinds the parameter slot to the
        safetensors tensor instead. We only flip the flag when meta params
        actually exist so the training-resume path (real-device params,
        in-place copy preserves identity) is unchanged.
        """
        from safetensors.torch import load_file

        state_dict = load_file(path)
        has_vlm = getattr(self, "vlm_backbone", None) is not None
        has_meta = any(p.device.type == "meta" for p in self.parameters())
        missing, unexpected = self.load_state_dict(state_dict, strict=False, assign=has_meta)
        if not strict:
            return

        effective_missing = list(missing)
        if has_vlm:
            effective_missing = [k for k in effective_missing if not k.startswith(VLM_STATE_DICT_PREFIX)]
        if allow_missing_aux_stream:
            from openwam.model.architectures.utils.lora import is_lora_param_key

            aux_prefixes = (
                "depth_group_stream.",
                "flow_group_stream.",
                "dino_group_stream.",
                "gemo_group_stream.",
                "vjepa_group_stream.",
            )
            aux_missing = [k for k in effective_missing if k.startswith(aux_prefixes) or is_lora_param_key(k)]
            if aux_missing:
                logger.info(
                    "[finetune] Warm-start leaving %d new auxiliary-stream/LoRA parameter(s) newly initialized "
                    "(first=%s).",
                    len(aux_missing),
                    aux_missing[0],
                )
            effective_missing = [k for k in effective_missing if not (k.startswith(aux_prefixes) or is_lora_param_key(k))]

        if effective_missing or unexpected:
            suffix = " (VLM keys excluded)" if has_vlm else ""
            raise RuntimeError(f"Strict load failed{suffix}: missing={effective_missing}, unexpected={unexpected}")

    # --- Training: module management ---

    def init_training_schedulers(self, num_timesteps: int = 1000) -> None:
        """Initialize all backbone schedulers for training.

        Single source of truth for each stream's α-shift:
        ``video_backbone.shift_video`` and ``action_backbone.shift_action``.
        The same properties are read by the deploy schedule at inference time,
        so the discrete training sigma buffer and the inference denoising
        trajectory are sampled from the same shifted schedule — train/inference
        cannot drift, and the shift is owned by the checkpoint config (not a
        separate deploy-time knob).

        ``shift is None`` (the default for configs without an explicit override)
        falls back to each scheduler's template default (Wan/action = 5.0),
        i.e. bit-identical pre-shift behavior.
        """
        # ``getattr`` (rather than direct attribute access) so test doubles
        # / mocks that don't carry the shift property still work — they fall
        # back to the scheduler's template default, matching the production
        # no-override path.
        for name, bb in self.backbones.items():
            if not hasattr(bb, "scheduler"):
                continue
            kwargs = {"training": True}
            shift = getattr(bb, "shift_video" if name == "video_backbone" else "shift_action", None)
            if shift is not None:
                kwargs["shift"] = float(shift)
            bb.scheduler.set_timesteps(num_timesteps, **kwargs)

    def freeze_modules(self, names: list[str]) -> list[str]:
        """Freeze named sub-modules by dotted path. Returns actually frozen names.

        Single-point freeze API. Two effects per frozen submodule:

        1. ``module.requires_grad_(False)`` — optimizer cannot update its params.
        2. ``module.forward`` is wrapped in ``torch.no_grad`` so the frozen
           subtree never saves activations for backward. This is the full
           semantic of "freeze" — neither the trainer nor any backbone needs to
           inspect freeze status separately.

        For text_encoder / vae, which are already called under the
        ``@torch.no_grad()`` ``prepare_inputs`` decorator, the wrapper is a
        no-op (nested ``no_grad``). For modules called inside the training
        forward graph (e.g. tri_system's frozen Qwen3-VL backbone), the
        wrapper is what actually saves activation memory.

        Uses ``nn.Module.get_submodule()`` so dotted paths like
        ``video_backbone.text_encoder`` work naturally; unknown names
        are silently skipped, so a freeze list mentioning modules absent on a
        given architecture (e.g. ``vlm_backbone.vlm_model`` on dual_system)
        is harmless.
        """
        frozen = []
        for name in names:
            try:
                module = self.get_submodule(name)
            except (AttributeError, KeyError):
                module = None
            if module is not None:
                module.requires_grad_(False)
                # Set eval mode on the frozen subtree. Use modules() instead
                # of .eval() to avoid infinite recursion when a submodule has
                # self-referential aliases (e.g. HF model.model = self).
                for sub in module.modules():
                    sub.training = False
                _wrap_forward_in_no_grad(module)
                frozen.append(name)
        return frozen

    def get_trainable_modules(self, freeze_list: list[str] = ()) -> dict[str, nn.Module]:
        """Return top-level trainable sub-modules.

        Walks ``self.named_children()`` and returns modules that have at
        least one parameter with ``requires_grad=True``, excluding those
        in *freeze_list*. Used by ``optimizer_groups.build_trainable_parameters``
        to source the param groups for the optimizer.
        """
        result = {}
        freeze_set = set(freeze_list)
        for name, mod in self.named_children():
            if name in freeze_set:
                continue
            if any(p.requires_grad for p in mod.parameters()):
                result[name] = mod
        return result

    def move_frozen_to_device(self, device: torch.device, names: tuple[str, ...] = ("text_encoder", "vae")) -> None:
        """Move named frozen modules to device.

        Searches via ``get_submodule`` on self first, then on each backbone.
        """
        for name in names:
            mod = None
            try:
                mod = self.get_submodule(name)
            except (AttributeError, KeyError):
                pass
            if mod is None:
                for bb in self.backbones.values():
                    found = None
                    try:
                        found = bb.get_submodule(name)
                    except (AttributeError, KeyError):
                        found = None
                    if found is not None:
                        mod = found
                        break
            if mod is not None:
                mod.to(device=device)

    def save_assets_for_deployment(self, output_dir: str, cfg) -> None:
        """Make the checkpoint directory self-contained for deploy.

        One entry the trainer calls once per checkpoint save, BEFORE
        ``save_config`` writes ``config.yaml``. Each backbone's
        :meth:`VideoBackbone.save_deploy_assets` merges its component/tokenizer
        reconstruction specs into ``cfg`` (so deploy rebuilds the module
        skeletons from ``config.yaml`` without the training-time ``model_path``)
        and copies its artifact files (tokenizer / processor) into ``output_dir``.
        Every backbone base declares the hook (default no-op), so no probing here.
        """
        for bb in self.backbones.values():
            bb.save_deploy_assets(output_dir, cfg)

    # --- Training: preprocessing ---

    @torch.no_grad()
    def preprocess(self, **kwargs) -> dict:
        """Encode raw frames/text into latents + context for training.

        Delegates to ``video_backbone.preprocess_input_for_train()``. External code
        (trainer) should call this instead of touching video_backbone directly.
        """
        return self.video_backbone.preprocess_input_for_train(**kwargs)

    def set_training_runtime(
        self,
        *,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        max_timestep_boundary: float = 1.0,
        min_timestep_boundary: float = 0.0,
    ) -> None:
        """Set forward-time training flags consumed by ``prepare_inputs``.

        Trainers call this once during construction. Keeping these on the
        architecture keeps ``prepare_inputs(batch)`` self-contained — the
        trainer no longer needs to thread these flags through every loss call.
        """
        self._use_gradient_checkpointing = bool(use_gradient_checkpointing)
        self._use_gradient_checkpointing_offload = bool(use_gradient_checkpointing_offload)
        self._max_timestep_boundary = float(max_timestep_boundary)
        self._min_timestep_boundary = float(min_timestep_boundary)

    # NOTE: decorator order matters — ``@staticmethod`` must be outermost. With
    # ``@torch.no_grad()`` above it, no_grad wraps the already-built staticmethod
    # object into a plain function, so ``self._extract_depth_group_pixels(x)``
    # silently passes ``self`` as the first argument and raises
    # "takes 1 positional argument but 2 were given". This helper is pure
    # PIL -> tensor conversion with no autograd ops, so no_grad is dropped.
    @staticmethod
    def _extract_depth_group_pixels(all_frames: list, *, frame_index: int = -1) -> torch.Tensor:
        """Selected (default: last) L-shaped frame of every sample as ``(B, 1, 3, H, W)`` float RGB.

        The multimodal readers already emit **one assembled canvas per frame**
        (see ``openwam.dataloader.transforms.multiview.assemble_multiview_layout``
        — robotwin folds its 3 cameras into a single 384x320 image), so the last
        frame of the window is exactly the composite the DA3 teacher resizes to
        504² and pools onto the 24x20 canvas grid (R-Q1).

        Values are kept on the 0-255 scale; :class:`DA3BackboneTeacher` detects
        that and divides before normalising.
        """
        from PIL import Image

        last_frames: list[torch.Tensor] = []
        for sample_index, frames in enumerate(all_frames):
            if frames is None or len(frames) == 0:
                raise ValueError(
                    f"depth_group is enabled but sample {sample_index} carries no video frames; "
                    "the DA3 teacher needs the last frame of the window."
                )
            last = frames[frame_index]
            if torch.is_tensor(last) and last.ndim == 4:  # (T, C, H, W) clip
                last = last[frame_index]

            if isinstance(last, Image.Image):
                # ``np.asarray`` on a PIL image is read-only; copy it so torch
                # owns a writable buffer (avoids the non-writable warning).
                tensor = torch.from_numpy(np.array(last.convert("RGB"), copy=True))
            elif isinstance(last, np.ndarray):
                tensor = torch.from_numpy(np.array(last, copy=True))
            elif torch.is_tensor(last):
                tensor = last
            else:
                raise TypeError(
                    f"depth_group: unsupported frame type {type(last).__name__!r} in sample {sample_index}; "
                    "expected PIL.Image, np.ndarray or torch.Tensor."
                )

            if tensor.ndim != 3:
                raise ValueError(
                    f"depth_group: sample {sample_index} frame must be 3D (H, W, C) or (C, H, W), "
                    f"got {tuple(tensor.shape)}."
                )
            if tensor.shape[-1] == 3:  # HWC -> CHW
                tensor = tensor.permute(2, 0, 1)
            elif tensor.shape[0] != 3:
                raise ValueError(
                    f"depth_group: sample {sample_index} frame must have 3 channels, got {tuple(tensor.shape)}."
                )
            last_frames.append(tensor.to(dtype=torch.float32))

        return torch.stack(last_frames, dim=0).unsqueeze(1).contiguous()

    @staticmethod
    def _extract_flow_group_frames(all_frames: list) -> torch.Tensor:
        """Whole window per sample as ``(B, T, 3, H, W)`` float RGB on 0-255.

        The flow teacher needs the *whole* window (it tracks points across it),
        unlike the depth teacher which only reads the last frame. The canvas is
        the same one the student sees, so the 480 tracked grid centres land on
        exactly the 480 query slots.
        """
        from PIL import Image

        clips: list[torch.Tensor] = []
        expected_t: int | None = None
        for sample_index, frames in enumerate(all_frames):
            if frames is None or len(frames) == 0:
                raise ValueError(
                    f"flow_group is enabled but sample {sample_index} carries no video frames; "
                    "the tracker needs the whole window."
                )
            clip = [frames[i] for i in range(frames.shape[0])] if torch.is_tensor(frames) else list(frames)
            if expected_t is None:
                expected_t = len(clip)
            elif len(clip) != expected_t:
                raise ValueError(
                    f"flow_group: sample {sample_index} has {len(clip)} frames but the first sample has "
                    f"{expected_t}; the tracker needs a rectangular (B, T, 3, H, W)."
                )

            converted: list[torch.Tensor] = []
            for frame_index, frame in enumerate(clip):
                if isinstance(frame, Image.Image):
                    tensor = torch.from_numpy(np.array(frame.convert("RGB"), copy=True))
                elif isinstance(frame, np.ndarray):
                    tensor = torch.from_numpy(np.array(frame, copy=True))
                elif torch.is_tensor(frame):
                    tensor = frame
                else:
                    raise TypeError(
                        f"flow_group: unsupported frame type {type(frame).__name__!r} at "
                        f"sample {sample_index} frame {frame_index}; expected PIL.Image, np.ndarray or torch.Tensor."
                    )
                if tensor.ndim != 3:
                    raise ValueError(
                        f"flow_group: sample {sample_index} frame {frame_index} must be 3D (H, W, C) or "
                        f"(C, H, W), got {tuple(tensor.shape)}."
                    )
                if tensor.shape[-1] == 3:  # HWC -> CHW
                    tensor = tensor.permute(2, 0, 1)
                elif tensor.shape[0] != 3:
                    raise ValueError(
                        f"flow_group: sample {sample_index} frame {frame_index} must have 3 channels, "
                        f"got {tuple(tensor.shape)}."
                    )
                converted.append(tensor.to(dtype=torch.float32))
            shapes = {tuple(t.shape) for t in converted}
            if len(shapes) != 1:
                raise ValueError(
                    f"flow_group: sample {sample_index} frames disagree on shape {sorted(shapes)}; "
                    "the tracker needs one canvas size per window."
                )
            clips.append(torch.stack(converted, dim=0))

        shapes = {tuple(c.shape) for c in clips}
        if len(shapes) != 1:
            raise ValueError(
                f"flow_group: samples disagree on (T, C, H, W) {sorted(shapes)}; "
                "use a batch of equally sized windows."
            )
        return torch.stack(clips, dim=0).contiguous()

    def prepare_inputs(self, batch: list[dict]) -> dict:
        """Aggregate a list of dataset samples into a batched inputs dict.

        The returned dict is designed to be
        unpacked directly into ``compute_loss`` via ``**inputs``.

        Args:
            batch: List of dataset samples (each a dict). A single dict is
                accepted as well and treated as a one-sample batch.

        Returns:
            Dict with all preprocessed video latents, text embeddings, action
            tensors, masks, and forward-time flags ready for ``compute_loss``.
        """
        from openwam.dataloader.transforms.pipeline import FirstFrameConditioningTransform
        from openwam.model.architectures.utils.common import downsample_video_mask_to_latent

        if isinstance(batch, dict):
            batch = [batch]

        if not hasattr(self, "_pipeline_transform_instance"):
            self._pipeline_transform_instance = FirstFrameConditioningTransform()
        samples = [self._pipeline_transform_instance.apply(s) for s in batch]

        _dtype = self.dtype
        _device = self.device

        all_frames: list = []
        all_prompts: list = []
        all_vace_videos: list = []
        all_ref_images: list = []
        all_actions: list = []
        all_proprios: list = []
        all_proprio_masks: list = []
        all_action_masks: list = []
        all_video_masks: list = []

        for sample in samples:
            all_frames.append(sample["video"])
            all_prompts.append(sample["prompt"])
            all_vace_videos.append(sample.get("vace_video"))
            all_ref_images.append(sample.get("first_frame_image"))

            action = sample.get("action")
            if action is not None:
                if isinstance(action, np.ndarray):
                    action = torch.from_numpy(action)
                action = action.to(dtype=_dtype, device=_device).unsqueeze(0)
            all_actions.append(action)

            # Carry proprio whenever the sample provides it — the main-stream
            # proprio-context path consumes it downstream, so the bridge into
            # ``inputs`` is not gated on a single consumer's flag.
            proprio = sample.get("proprio")
            if proprio is not None:
                if isinstance(proprio, np.ndarray):
                    proprio = torch.from_numpy(proprio)
                proprio = proprio.to(dtype=_dtype, device=_device)
                if proprio.ndim == 1:
                    pass
                elif proprio.ndim == 2 and proprio.shape[0] == 1:
                    proprio = proprio[0]
                else:
                    raise ValueError(f"sample['proprio'] must be [D] or [1, D], got shape {tuple(proprio.shape)}")
            all_proprios.append(proprio)

            # Collect per-sample proprio_mask. Two accepted shapes:
            #   * 1D ``(1,) bool`` — legacy "is the proprio token enabled".
            #   * 2D ``(1, D) bool`` — per-dim mask; sample-level enable is
            #     ``pmask.any(dim=-1)``. Used by RoboCOIN/EgoDex/RoboTwin/OXE
            #     after the 2D mask migration.
            # Default for readers that don't emit the field: all True (1,).
            # (Mixed 1-D / 2-D ranks across a batch are reconciled just before
            # the stack below, so the bare (1,) default is safe.)
            pmask = sample.get("proprio_mask")
            if pmask is None:
                pmask = torch.ones(1, dtype=torch.bool)
            else:
                if isinstance(pmask, np.ndarray):
                    pmask = torch.from_numpy(pmask)
                pmask = pmask.to(dtype=torch.bool)
                if pmask.ndim == 0:
                    pmask = pmask.unsqueeze(0)
            all_proprio_masks.append(pmask)

            amask = sample.get("action_mask", None)
            vmask = sample.get("video_mask", None)
            if isinstance(amask, np.ndarray):
                amask = torch.from_numpy(amask)
            if isinstance(vmask, np.ndarray):
                vmask = torch.from_numpy(vmask)
            all_action_masks.append(amask)
            all_video_masks.append(vmask)

        ref_flags = [r is not None for r in all_ref_images]
        if any(ref_flags) and not all(ref_flags):
            raise ValueError("Mixed reference images in batch: all samples must be consistent.")

        student_frames = all_frames
        _any_ood_applied = False
        _b0_anchor_enabled = False
        if self.training:
            _aux_spec = (
                getattr(self, "gemo_group_spec", None)
                or getattr(self, "depth_group_spec", None)
                or getattr(self, "flow_group_spec", None)
                or getattr(self, "dino_group_spec", None)
                or getattr(self, "vjepa_group_spec", None)
            )
            _ood_prob = float(getattr(_aux_spec, "student_ood_aug_prob", 0.0) or 0.0) if _aux_spec is not None else 0.0
            _future_blur_prob = (
                float(getattr(_aux_spec, "student_ood_future_blur_prob", 0.0) or 0.0) if _aux_spec is not None else 0.0
            )
            _rich_dr = bool(getattr(_aux_spec, "student_ood_rich_dr", False)) if _aux_spec is not None else False
            _clutter_prob_raw = (
                float(getattr(_aux_spec, "student_ood_clutter_prob", -1.0)) if _aux_spec is not None else -1.0
            )
            _clutter_prob = None if _clutter_prob_raw < 0.0 else _clutter_prob_raw
            _blur_prob_raw = (
                float(getattr(_aux_spec, "student_ood_blur_prob", -1.0)) if _aux_spec is not None else -1.0
            )
            _blur_kw = {} if _blur_prob_raw < 0.0 else {"blur_prob": _blur_prob_raw}
            _b0_anchor_enabled = _aux_spec is not None and (
                float(getattr(_aux_spec, "b0_anchor_action_weight", 0.0) or 0.0) > 0.0
                or float(getattr(_aux_spec, "b0_anchor_video_weight", 0.0) or 0.0) > 0.0
            )
            if _ood_prob > 0.0:
                from openwam.dataloader.transforms.video import apply_asymmetric_ood_student_aug

                new_student_frames = []
                for clip in all_frames:
                    if float(torch.rand(()).item()) < _ood_prob:
                        new_student_frames.append(
                            apply_asymmetric_ood_student_aug(
                                clip,
                                future_blur_prob=_future_blur_prob,
                                rich_dr=_rich_dr,
                                clutter_prob=_clutter_prob,
                                **_blur_kw,
                            )
                        )
                        _any_ood_applied = True
                    else:
                        new_student_frames.append(clip)
                student_frames = new_student_frames

        preprocessed = self.preprocess(
            frames=student_frames,
            text=all_prompts,
            vace_videos=all_vace_videos,
            ref_images=all_ref_images if ref_flags[0] else None,
        )
        if _b0_anchor_enabled:
            if _any_ood_applied:
                clean_pre = self.preprocess(
                    frames=all_frames,
                    text=None,
                    vace_videos=all_vace_videos,
                    ref_images=all_ref_images if ref_flags[0] else None,
                )
                preprocessed["_b0_anchor_clean_input_latents"] = clean_pre["input_latents"]
                if clean_pre.get("first_frame_latents") is not None:
                    preprocessed["_b0_anchor_clean_first_frame_latents"] = clean_pre["first_frame_latents"]
            else:
                preprocessed["_b0_anchor_clean_input_latents"] = preprocessed["input_latents"]
                if preprocessed.get("first_frame_latents") is not None:
                    preprocessed["_b0_anchor_clean_first_frame_latents"] = preprocessed["first_frame_latents"]

        action_data = torch.cat(all_actions, dim=0) if all_actions[0] is not None else None

        inputs = {
            **preprocessed,
            "latents": None,
            "cfg_scale": 1,
            "cfg_merge": False,
            "tiled": False,
            "use_gradient_checkpointing": self._use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self._use_gradient_checkpointing_offload,
            "max_timestep_boundary": self._max_timestep_boundary,
            "min_timestep_boundary": self._min_timestep_boundary,
            "actions": action_data,
        }

        # Depth-group (R-P1): the DA3 teacher reads the *last* frame of the
        # video window, which the dataloader already emits as a single L-shaped
        # composite canvas (robotwin: 3 cameras -> one 384x320 image). The key
        # is added **only** when the arm is enabled — when disabled it must not
        # exist at all (not even as None), which is what keeps the official
        # path bit-identical (R1 / V1).
        if getattr(self, "depth_group_spec", None) is not None:
            inputs["depth_group_pixels"] = self._extract_depth_group_pixels(all_frames)
        # Same rule for the flow arm: the key exists only when the arm is on,
        # which is what keeps the disabled path bit-identical (R1).
        if getattr(self, "flow_group_spec", None) is not None:
            inputs["flow_group_frames"] = self._extract_flow_group_frames(all_frames)
        # Semantic arm: reuses the depth arm's *last-frame* canvas extraction on
        # purpose - both arms must see the same pixels for the geometry-vs-
        # semantics comparison to be single-variable. The extra view axis is
        # squeezed because DINOv3 takes a plain (B, 3, H, W).
        if getattr(self, "dino_group_spec", None) is not None:
            dino_pixels = self._extract_depth_group_pixels(all_frames)
            if dino_pixels.dim() == 5 and dino_pixels.shape[1] == 1:
                dino_pixels = dino_pixels[:, 0]
            inputs["dino_group_pixels"] = dino_pixels
        # GeMo-WAM flagship arm (P03): needs both last-frame canvas pixels (DA3)
        # and full 9-frame window (CoTracker3) on the shared 480 query slots.
        if getattr(self, "gemo_group_spec", None) is not None:
            # Direct Video-Trunk REPA (v7) aligns VideoDiT's own first-frame (t=0) hidden
            # states, so DA3 supervises frame 0 for exact spatio-temporal alignment.
            _gemo_frame_idx = 0 if bool(getattr(self.gemo_group_spec, "direct_video_repa", False)) else -1
            inputs["depth_group_pixels"] = self._extract_depth_group_pixels(all_frames, frame_index=_gemo_frame_idx)
            inputs["flow_group_frames"] = self._extract_flow_group_frames(all_frames)
        # V-JEPA 2.1 implicit world-latent arm (P05): needs full clip frames.
        if getattr(self, "vjepa_group_spec", None) is not None:
            inputs["vjepa_group_frames"] = self._extract_flow_group_frames(all_frames)

        # Bridge proprio into inputs whenever the batch carries it (not gated on
        # uses_proprioception): the main-stream proprio-context path reads
        # inputs["proprio"]. Consumers that don't need it simply ignore it.
        if all_proprios[0] is not None:
            inputs["proprio"] = torch.stack(all_proprios, dim=0).contiguous()
            # Reconcile mixed 1-D (1,) / 2-D (1, D) proprio_masks before stacking:
            # promote any 1-D enable-flag to (1, D) (broadcasts the sample-level
            # flag across all dims) so a batch mixing a 2-D reader mask with a
            # 1-D default/external mask doesn't raise on rank mismatch. All-1-D
            # and all-2-D batches are left untouched.
            if len({m.ndim for m in all_proprio_masks}) > 1:
                pdim = max((m.shape[-1] for m in all_proprio_masks if m.ndim == 2), default=1)
                all_proprio_masks = [
                    m if m.ndim == 2 else m.reshape(m.shape[0], 1).expand(m.shape[0], pdim) for m in all_proprio_masks
                ]
            inputs["proprio_mask"] = torch.stack(all_proprio_masks, dim=0).contiguous()

        if all_action_masks[0] is not None:
            inputs["action_is_pad"] = torch.stack([~m for m in all_action_masks], dim=0).to(device=_device)
        if all_video_masks[0] is not None:
            # ``latent[0]`` is a clean conditioning frame (and must be excluded
            # from the loss mask) when either:
            #   (a) the input batch carries ``first_frame_latents`` (Wan TI2V
            #       / cosmos_predict25 TI2V — per-batch signal), in which case
            #       ``base.compute_loss`` will clean-replace ``latents[:, :, 0:1]``
            #       on every step; or
            #   (b) the backbone's *configuration* always reserves ``latent[0]``
            #       for conditioning (only TI2V via the
            #       ``fuse_vae_embedding_in_latents`` / per-token-t=0 path
            #       today).
            # Wan I2V: side-channel ``y`` carries the first-frame reference;
            # ``latent[0]`` itself is fully noised on both train and deploy
            # and must be supervised — NOT in the skip list.
            # Wan VACE: first-frame condition rides on ``vace_context``;
            # video latents are fully noised, ``latent[0]`` enters the loss
            # as a predicted frame. NOT in the skip list.
            # CosmosPredict25 T2V: no first-frame conditioning at all — both
            # signals off.
            skip_first = inputs.get("first_frame_latents") is not None or self.video_backbone.needs_first_frame_skip
            # Pass the backbone's temporal_compression so the tail-grouping
            # divisor matches the actual latent-T produced by the encoder.
            # The default 4 in ``downsample_video_mask_to_latent`` is the Wan
            # VAE legacy; for V-JEPA / other encoders it would silently emit
            # a wrong-length mask. See VideoBackbone.temporal_compression for
            # the source-of-truth contract.
            temporal_factor = int(self.video_backbone.temporal_compression)
            latent_masks = [
                downsample_video_mask_to_latent(~m, temporal_factor=temporal_factor, skip_first=skip_first)
                for m in all_video_masks
            ]
            inputs["video_is_pad"] = torch.stack(latent_masks, dim=0).to(device=_device)

        return inputs

    # --- Training: loss computation ---

    # ------------------------------------------------------------------
    # Depth-group distillation hooks (T5).
    #
    # Both default to ``None`` so the official ``compute_loss`` path is
    # bit-for-bit untouched (R1) — only an architecture that opts into the
    # depth-group arm overrides them.
    # ------------------------------------------------------------------

    def _depth_group_targets(self, inputs: dict) -> Optional[list]:
        """Frozen-teacher targets for the 3D stream, or ``None`` when disabled.

        Called **before** the joint forward so a teacher failure (missing
        weights, bad pixels, OOM) aborts the step before any student compute.
        """
        return None

    def _depth_group_loss_terms(self, targets, device) -> Optional[tuple]:
        """``(loss_3d, [per-layer losses], [layer ids])`` or ``None``.

        Called **after** the joint forward, because it needs the readout
        predictions the forward produced.
        """
        return None

    # ------------------------------------------------------------------
    # Flow-group arm (aux_stream plugin #2). Same two hooks, different target.
    # Defaults are no-ops so every other architecture keeps the official path.
    # ------------------------------------------------------------------

    def _flow_group_targets(self, inputs: dict):
        """Frozen-teacher motion targets, or ``None`` when the arm is off."""
        return None

    def _flow_group_loss_terms(self, targets, device) -> Optional[tuple]:
        """``(loss_flow, [per-layer losses], {metric: float})`` or ``None``."""
        return None

    def _dino_group_targets(self, inputs: dict):
        """Frozen DINOv3 semantic targets; ``None`` on the base architecture."""
        return None

    def _dino_group_loss_terms(self, targets, device) -> Optional[tuple]:
        """``(loss_dino, [per-layer losses], {metric: float})`` or ``None``."""
        return None

    def _gemo_group_targets(self, inputs: dict):
        """Frozen DA3 + CoTracker3 targets for GeMo-WAM; ``None`` on base."""
        return None

    def _gemo_group_loss_terms(self, targets, device) -> Optional[tuple]:
        """``(loss_gemo, {metric: float})`` or ``None``."""
        return None

    def _vjepa_group_targets(self, inputs: dict):
        """Frozen V-JEPA 2.1 targets; ``None`` on base."""
        return None

    def _vjepa_group_loss_terms(self, targets, device) -> Optional[tuple]:
        """``(loss_vjepa, [per-layer losses], {metric: float})`` or ``None``."""
        return None

    def compute_loss(
        self,
        *,
        actions: Optional[torch.Tensor] = None,
        lambda_video: float = 1.0,
        lambda_action: float = 1.0,
        lambda_3d: float = 0.0,
        lambda_flow: float = 0.0,
        lambda_dino: float = 0.0,
        lambda_gemo: float = 0.0,
        lambda_vjepa: float = 0.0,
        **inputs,
    ) -> dict:
        """Compute joint video-action flow matching loss.

        This is the single entry point for training loss computation.
        Handles timestep sampling, noise injection, forward pass, and
        loss calculation internally.

        Callers should produce ``inputs`` via ``self.prepare_inputs(batch)``
        (preferred) or assemble it manually with the same keys: the output of
        ``self.preprocess()`` plus any of ``actions / proprio /
        action_is_pad / video_is_pad / use_gradient_checkpointing[_offload] /
        max_timestep_boundary / min_timestep_boundary``.

        Args:
            actions: (B, T_action, action_dim) ground truth actions. May also
                be passed via ``inputs["actions"]``.
            lambda_video: Weight for video loss term.
            lambda_action: Weight for action loss term.
            lambda_3d: Weight for the depth-group distillation term. ``0``
                (default) disables it entirely — no teacher forward, no extra
                keys in the result (R1).
            **inputs: Preprocessed video/text tensors plus forward-time flags.

        Returns:
            dict with keys: loss, loss_video, loss_action. When the depth-group
            arm is active (``lambda_3d != 0`` and the architecture opted in) it
            also carries ``loss_3d`` and one ``loss_3d_q{layer}`` per readout
            layer.
        """
        vb = self.video_backbone
        action_scheduler = self.action_backbone.scheduler
        _dtype = self.dtype
        _device = self.device

        if actions is None:
            actions = inputs.pop("actions", None)
        else:
            inputs.pop("actions", None)

        max_tb = int(inputs.pop("max_timestep_boundary", 1) * len(vb.scheduler.timesteps))
        min_tb = int(inputs.pop("min_timestep_boundary", 0) * len(vb.scheduler.timesteps))
        B = inputs["input_latents"].shape[0]

        # --- Sample video timesteps ---
        video_timestep_ids = torch.randint(min_tb, max_tb, (B,))
        if self.training:
            _aux_spec_ts = (
                getattr(self, "gemo_group_spec", None)
                or getattr(self, "depth_group_spec", None)
                or getattr(self, "flow_group_spec", None)
                or getattr(self, "dino_group_spec", None)
                or getattr(self, "vjepa_group_spec", None)
            )
            _hn_prob = (
                float(getattr(_aux_spec_ts, "high_noise_future_video_prob", 0.0) or 0.0)
                if _aux_spec_ts is not None
                else 0.0
            )
            if _hn_prob > 0.0:
                _hn_min_sigma = float(getattr(_aux_spec_ts, "high_noise_future_video_min_sigma", 0.85) or 0.85)
                _high_idx = torch.nonzero(vb.scheduler.sigmas >= _hn_min_sigma, as_tuple=False).flatten()
                if _high_idx.numel() > 0:
                    _hn_mask = torch.rand((B,)) < _hn_prob
                    if bool(_hn_mask.any()):
                        _pick = _high_idx[torch.randint(0, _high_idx.numel(), (B,))]
                        video_timestep_ids = torch.where(_hn_mask, _pick.to(video_timestep_ids.dtype), video_timestep_ids)

        video_timesteps = vb.scheduler.timesteps[video_timestep_ids].to(dtype=_dtype, device=_device)
        video_sigmas = vb.scheduler.sigmas[video_timestep_ids].to(dtype=_dtype, device=_device)

        # --- Add video noise (flow-matching: linear interp + velocity target) ---
        video_noise = torch.randn_like(inputs["input_latents"])
        sigma_bc = video_sigmas.view(B, 1, 1, 1, 1)
        inputs["latents"] = (1 - sigma_bc) * inputs["input_latents"] + sigma_bc * video_noise
        video_target = video_noise - inputs["input_latents"]

        if inputs.get("first_frame_latents") is not None:
            inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]

        # --- Prepare action noise ---
        noisy_actions, action_target, action_timesteps, action_timestep_ids, action_sigmas, a_sigma_bc = (
            None,
            None,
            None,
            None,
            None,
            None,
        )
        if lambda_action > 0 and actions is not None:
            action_timestep_ids = torch.randint(0, len(action_scheduler.timesteps), (B,))

            action_timesteps = action_scheduler.timesteps[action_timestep_ids].to(dtype=_dtype, device=_device)
            action_sigmas = action_scheduler.sigmas[action_timestep_ids].to(dtype=_dtype, device=_device)

            actions = actions.to(dtype=_dtype, device=_device)
            if actions.dim() == 2:
                actions = actions.unsqueeze(0)

            action_noise = torch.randn_like(actions)
            if action_sigmas.dim() == 1:
                a_sigma_bc = action_sigmas.view(B, 1, 1)
            else:
                a_sigma_bc = action_sigmas.unsqueeze(-1)
            noisy_actions = action_scheduler.add_noise(actions, action_noise, a_sigma_bc)
            action_target = action_scheduler.training_target(actions, action_noise)

        # --- Depth-group: frozen-teacher targets, before any student compute ---
        # (R-P1) The teacher reads ``inputs["depth_group_pixels"]``; that key
        # must not exist when the arm is disabled, which is what makes the
        # disabled path bit-identical to the official one.
        depth_group_targets = None
        if lambda_3d != 0:
            depth_group_targets = self._depth_group_targets(inputs)

        # --- Flow-group: frozen-tracker targets, also before student compute ---
        flow_group_targets = None
        if lambda_flow != 0:
            flow_group_targets = self._flow_group_targets(inputs)

        # --- Semantic-group: frozen DINOv3 targets, also before student compute ---
        dino_group_targets = None
        if lambda_dino != 0:
            dino_group_targets = self._dino_group_targets(inputs)

        # --- GeMo-WAM flagship: frozen DA3 + CoTracker3 targets ---
        gemo_group_targets = None
        if lambda_gemo != 0:
            gemo_group_targets = self._gemo_group_targets(inputs)

        vjepa_group_targets = None
        if lambda_vjepa != 0:
            vjepa_group_targets = self._vjepa_group_targets(inputs)

        # --- Joint forward pass ---
        b0_clean_input_latents = inputs.pop("_b0_anchor_clean_input_latents", None)
        b0_clean_first_frame_latents = inputs.pop("_b0_anchor_clean_first_frame_latents", None)
        forward_inputs = dict(inputs)
        proprio = forward_inputs.pop("proprio", None)
        proprio_mask = forward_inputs.pop("proprio_mask", None)
        use_grad_ckpt = forward_inputs.pop("use_gradient_checkpointing", False)
        use_grad_ckpt_offload = forward_inputs.pop("use_gradient_checkpointing_offload", False)
        # Padding masks are kept in `inputs` for loss-side masking but dropped
        # from `forward_inputs` so they don't leak into vb.prepare(). Per FastWAM
        # MoT design, attention itself does not consume sample-level padding.
        forward_inputs.pop("action_is_pad", None)
        forward_inputs.pop("video_is_pad", None)

        # Route per-sample proprio_mask through pipeline_inputs to
        # ``_append_proprio_context_token``. Internal-only key; pop'd there.
        if proprio_mask is not None:
            forward_inputs["_proprio_sample_mask"] = proprio_mask

        # Zero-extra-VRAM B0-Anchored clean teacher forward (v8): run frozen base
        # weights (LoRA bypassed via ``disable_lora``) on clean latents with the
        # EXACT same video/action noise & timesteps so the OOD student learns to
        # match B0's exact clean-frame action & video velocity (zero forgetting!).
        _anchor_spec = (
            getattr(self, "gemo_group_spec", None)
            or getattr(self, "depth_group_spec", None)
            or getattr(self, "flow_group_spec", None)
            or getattr(self, "dino_group_spec", None)
            or getattr(self, "vjepa_group_spec", None)
        )
        _b0_anchor_act_w = (
            float(getattr(_anchor_spec, "b0_anchor_action_weight", 0.0) or 0.0) if _anchor_spec is not None else 0.0
        )
        _b0_anchor_vid_w = (
            float(getattr(_anchor_spec, "b0_anchor_video_weight", 0.0) or 0.0) if _anchor_spec is not None else 0.0
        )
        b0_anchor_vid_pred = None
        b0_anchor_act_pred = None
        if self.training and b0_clean_input_latents is not None and (_b0_anchor_act_w > 0.0 or _b0_anchor_vid_w > 0.0):
            from openwam.model.architectures.utils.lora import disable_lora

            anchor_fwd = dict(forward_inputs)
            anchor_latents = (1 - sigma_bc) * b0_clean_input_latents + sigma_bc * video_noise
            if b0_clean_first_frame_latents is not None:
                anchor_latents = anchor_latents.clone()
                anchor_latents[:, :, 0:1] = b0_clean_first_frame_latents
                anchor_fwd["first_frame_latents"] = b0_clean_first_frame_latents
            anchor_fwd["input_latents"] = b0_clean_input_latents
            anchor_fwd["latents"] = anchor_latents
            with torch.no_grad(), disable_lora(self):
                b0_anchor_vid_pred, b0_anchor_act_pred = self(
                    noisy_actions if lambda_action > 0 else None,
                    action_timesteps if lambda_action > 0 else None,
                    proprio=proprio,
                    use_gradient_checkpointing=False,
                    use_gradient_checkpointing_offload=False,
                    **anchor_fwd,
                    timestep=video_timesteps,
                )

        # Use ``self(...)`` (not ``self.forward(...)``) so ``nn.Module.__call__``
        # is invoked and any architecture-level forward-pre-hooks fire.
        video_noise_pred, action_noise_pred = self(
            noisy_actions if lambda_action > 0 else None,
            action_timesteps if lambda_action > 0 else None,
            proprio=proprio,
            use_gradient_checkpointing=use_grad_ckpt,
            use_gradient_checkpointing_offload=use_grad_ckpt_offload,
            **forward_inputs,
            timestep=video_timesteps,
        )

        # --- Aux streams: project the collected features and score them ---
        depth_group_terms = (
            self._depth_group_loss_terms(depth_group_targets, _device)
            if depth_group_targets is not None
            else None
        )
        flow_group_terms = (
            self._flow_group_loss_terms(flow_group_targets, _device) if flow_group_targets is not None else None
        )
        dino_group_terms = (
            self._dino_group_loss_terms(dino_group_targets, _device) if dino_group_targets is not None else None
        )
        gemo_group_terms = (
            self._gemo_group_loss_terms(gemo_group_targets, _device) if gemo_group_targets is not None else None
        )
        vjepa_group_terms = (
            self._vjepa_group_loss_terms(vjepa_group_targets, _device) if vjepa_group_targets is not None else None
        )
        # Release unused aux readout graphs immediately when lambda_aux == 0.0
        for _terms, _pred_attr in (
            (depth_group_terms, "_depth_group_predictions"),
            (flow_group_terms, "_flow_group_predictions"),
            (dino_group_terms, "_dino_group_predictions"),
            (gemo_group_terms, "_gemo_group_predictions"),
            (vjepa_group_terms, "_vjepa_group_predictions"),
        ):
            if _terms is None and getattr(self, _pred_attr, None) is not None:
                setattr(self, _pred_attr, None)

        def _attach_aux(result: dict, total: torch.Tensor) -> dict:
            """Fold every enabled auxiliary term into ``result``.

            No-op when both arms are disabled, which keeps the official path
            bit-identical (R1).
            """
            if depth_group_terms is not None:
                loss_3d, per_layer, layer_ids = depth_group_terms
                total = total + lambda_3d * loss_3d
                result["loss_3d"] = (lambda_3d * loss_3d).detach()
                for layer_id, term in zip(layer_ids, per_layer, strict=True):
                    result[f"loss_3d_q{layer_id}"] = term.detach()
            if flow_group_terms is not None:
                loss_flow, per_layer, metrics = flow_group_terms
                total = total + lambda_flow * loss_flow
                result["loss_flow"] = (lambda_flow * loss_flow).detach()
                for name, value in metrics.items():
                    result[f"flow_{name}"] = value
                for index, term in enumerate(per_layer):
                    result[f"loss_flow_q{index}"] = term.detach()
            if dino_group_terms is not None:
                loss_dino, per_layer, metrics = dino_group_terms
                total = total + lambda_dino * loss_dino
                result["loss_dino"] = (lambda_dino * loss_dino).detach()
                for name, value in metrics.items():
                    result[f"dino_{name}"] = value
                for index, term in enumerate(per_layer):
                    result[f"loss_dino_q{index}"] = term.detach()
            if gemo_group_terms is not None:
                loss_gemo, metrics = gemo_group_terms
                total = total + lambda_gemo * loss_gemo
                result["loss_gemo"] = (lambda_gemo * loss_gemo).detach()
                for name, value in metrics.items():
                    result[f"gemo_{name}"] = value
            if vjepa_group_terms is not None:
                loss_vjepa, per_layer, metrics = vjepa_group_terms
                total = total + lambda_vjepa * loss_vjepa
                result["loss_vjepa"] = (lambda_vjepa * loss_vjepa).detach()
                for name, value in metrics.items():
                    result[f"vjepa_{name}"] = value
                for index, term in enumerate(per_layer):
                    result[f"loss_vjepa_q{index}"] = term.detach()
            if _b0_anchor_act_w > 0.0 and b0_anchor_act_pred is not None and action_noise_pred is not None:
                loss_b0_act = self._compute_action_loss(
                    action_noise_pred,
                    b0_anchor_act_pred.detach(),
                    action_timestep_ids,
                    action_scheduler,
                    inputs,
                    _device,
                )
                total = total + _b0_anchor_act_w * loss_b0_act
                result["loss_b0_anchor_act"] = (_b0_anchor_act_w * loss_b0_act).detach()
            if _b0_anchor_vid_w > 0.0 and b0_anchor_vid_pred is not None and video_noise_pred is not None:
                loss_b0_vid = self._compute_video_loss(
                    video_noise_pred,
                    b0_anchor_vid_pred.detach(),
                    video_timestep_ids,
                    inputs,
                    _device,
                )
                total = total + _b0_anchor_vid_w * loss_b0_vid
                result["loss_b0_anchor_vid"] = (_b0_anchor_vid_w * loss_b0_vid).detach()
            result["loss"] = total
            return result

        # --- Video loss ---
        # --- Video loss ---
        # T6: the depth-group arm contracts the video stream down to the single
        # conditioning first frame, so the 9-frame ``video_target`` no longer
        # matches the 1-frame ``video_noise_pred`` and ``_compute_video_loss``
        # would raise on its shape check. In that mode the video term is
        # weight-zero by construction, so it is skipped rather than computed
        # and multiplied by zero.
        # R1: the skip is gated on ``lambda_video == 0`` AND an active aux
        # spec, so a disabled architecture keeps the official path exactly
        # (including its ``0 * loss_video`` arithmetic). Either aux plugin
        # (depth_group / flow_group) contracts the stream, so both qualify.
        _aux_spec = (
            getattr(self, "depth_group_spec", None)
            or getattr(self, "flow_group_spec", None)
            or getattr(self, "dino_group_spec", None)
            or getattr(self, "gemo_group_spec", None)
            or getattr(self, "vjepa_group_spec", None)
        )
        video_stream_contracted = (
            lambda_video == 0
            and _aux_spec is not None
            and getattr(_aux_spec, "timestep_mode", "zero") == "zero"
        )
        if video_stream_contracted:
            loss_video = torch.zeros((), device=_device, dtype=_dtype)
        else:
            loss_video = self._compute_video_loss(
                video_noise_pred,
                video_target,
                video_timestep_ids,
                inputs,
                _device,
            )

        if lambda_action == 0 or action_noise_pred is None:
            return _attach_aux(
                {
                    "loss": lambda_video * loss_video,
                    "loss_video": lambda_video * loss_video.detach(),
                    "loss_action": torch.tensor(0.0, device=loss_video.device),
                },
                lambda_video * loss_video,
            )

        # --- Action loss ---
        loss_action = self._compute_action_loss(
            action_noise_pred,
            action_target,
            action_timestep_ids,
            action_scheduler,
            inputs,
            _device,
        )

        if lambda_video == 0:
            loss = lambda_action * loss_action
            if (
                depth_group_terms is None
                and flow_group_terms is None
                and dino_group_terms is None
                and gemo_group_terms is None
                and vjepa_group_terms is None
                and video_noise_pred is not None
                and video_noise_pred.requires_grad
            ):
                # Touch video_noise_pred with exact 0.0 weight so PyTorch non-reentrant
                # checkpointing pops saved video-stream frames during backward (0.0 grad impact).
                loss = loss + 0.0 * video_noise_pred.sum()
        else:
            loss = lambda_video * loss_video + lambda_action * loss_action

        result = {
            "loss": loss,
            "loss_video": lambda_video * loss_video.detach(),
            "loss_action": lambda_action * loss_action.detach(),
        }

        return _attach_aux(result, loss)

    def _compute_video_loss(self, noise_pred, target, timestep_ids, inputs, device):
        """Per-sample weighted video MSE loss."""
        import torch.nn.functional as F

        num_clean_prefix = int(inputs.get("num_clean_prefix_frames", 0) or 0)
        video_is_pad = inputs.get("video_is_pad")

        n_skip = 0
        if inputs.get("first_frame_latents") is not None:
            # TI2V (Wan + cosmos_predict25): trim the leading clean conditioning
            # latent(s) from the loss. Wan adapter emits
            # ``num_clean_prefix_frames=0`` (one implicit conditioning latent
            # at index 0); cosmos_predict25 wrapper emits ``num_clean_prefix_frames=1``
            # (explicit count). Both should drop exactly the conditioning
            # latent(s), so use ``max(prefix, 1)``. VACE never enters this
            # branch — its conditioning rides on ``vace_context``, the video
            # latent path is fully noised + fully supervised.
            n_skip = max(num_clean_prefix, 1)
        elif num_clean_prefix > 0:
            # Clean-prefix flagged without first_frame_latents: trim prefix
            # plus the first VAE-conditioning latent that
            # ``downsample_video_mask_to_latent`` also excludes from the mask.
            n_skip = num_clean_prefix + 1
        elif video_is_pad is not None and video_is_pad.shape[-1] < noise_pred.shape[2]:
            # Production tail-mask convention (no ref-prefix backbone such as
            # I2V): ``video_is_pad`` is sized to T_lat minus the leading
            # conditioning latents. Trim noise_pred / target to match.
            n_skip = noise_pred.shape[2] - video_is_pad.shape[-1]

        if n_skip > 0:
            noise_pred = noise_pred[:, :, n_skip:]
            target = target[:, :, n_skip:]

        vb = self.video_backbone
        tw = vb.scheduler.linear_timesteps_weights[timestep_ids].to(dtype=torch.float32, device=device)

        per_element = F.mse_loss(noise_pred.float(), target.float(), reduction="none")
        per_frame = per_element.mean(dim=(1, 3, 4))

        if video_is_pad is not None:
            if video_is_pad.shape[-1] != noise_pred.shape[2]:
                raise ValueError(
                    f"video_is_pad length {video_is_pad.shape[-1]} does not match "
                    f"trimmed noise_pred T={noise_pred.shape[2]} (n_skip={n_skip}). "
                    "Expected mask sized to T_lat minus leading conditioning latents."
                )
            video_is_pad = video_is_pad.to(device=per_frame.device, dtype=torch.bool)
            valid_mask = ~video_is_pad
            per_frame = per_frame * valid_mask.float()
            valid_count = valid_mask.float().sum(dim=1).clamp(min=1)
            per_sample = per_frame.sum(dim=1) / valid_count
        else:
            per_sample = per_frame.mean(dim=1)

        return (per_sample * tw).mean()

    def _compute_action_loss(self, noise_pred, target, timestep_ids, scheduler, inputs, device):
        """Per-sample weighted action MSE loss.

        Supports two action_is_pad shapes:
          * **(B, T) bool** — legacy per-timestep mask (pre-2D migration).
            Each masked timestep contributes 0 to per-sample loss; per_sample =
            sum_t(loss_t) / N_valid_t, where loss_t = mean over D dims.
          * **(B, T, D) bool** — 2-D mask covering both time AND per-dim
            validity (new default for RoboCOIN/EgoDex/RoboTwin/OXE). Each
            (t, d) cell contributes only when mask[t, d] is True; per_sample =
            sum_{t,d}(loss_{t,d}) / N_valid_cells.

        The two paths are *mathematically equivalent* whenever the 2D mask
        is a broadcast of the 1D time mask across all D dims (i.e. every
        valid timestep has every dim valid): both reduce to
        sum_{t,d}(loss_{t,d}) / (N_valid_t * D). This equivalence is covered by
        the 2-D action-mask regression tests.

        A (T, 2) per-hand mask is handled by the legacy 2D path
        (rank-3 mask, per-element broadcasting), unchanged by this migration.
        """
        import torch.nn.functional as F

        tw = scheduler.training_weight(timestep_ids).to(dtype=torch.float32, device=device)
        if tw.ndim != 1:
            raise ValueError(f"action loss weights must be per-sample [B], got shape {tuple(tw.shape)}")
        per_element = F.mse_loss(noise_pred.float(), target.float(), reduction="none")

        action_is_pad = inputs.get("action_is_pad")

        if action_is_pad is None:
            per_sample = per_element.mean(dim=(1, 2))
            return (per_sample * tw).mean()

        action_is_pad = action_is_pad.to(device=per_element.device, dtype=torch.bool)
        valid_mask_f = (~action_is_pad).float()

        # New default path: (B, T, D) per-element mask that exactly matches
        # per_element's shape. Used by RoboCOIN/EgoDex/RoboTwin/OXE after the
        # 2D mask migration.
        if valid_mask_f.shape == per_element.shape:
            weighted = per_element * valid_mask_f
            per_sample = weighted.sum(dim=(1, 2)) / valid_mask_f.sum(dim=(1, 2)).clamp(min=1)
            return (per_sample * tw).mean()

        # Legacy fallback path. Handles:
        #   (a) 1D ``(B, T)`` per-timestep mask (pre-migration contract; still
        #       valid for any reader that didn't migrate).
        #   (b) ``(B, T, K)`` mask whose K dim does NOT match per_element's D
        #       (e.g. predictor stub used in tests where pred ∈ R^{T×2} but
        #       reader emits 14-dim mask; OR a per-hand mask). Collapse
        #       to per-step via ``any(dim=-1)`` so "any dim valid → timestep
        #       contributes" — preserves legacy semantics.
        if valid_mask_f.ndim == 3:
            valid_mask_f = (valid_mask_f > 0).any(dim=-1).float()
        per_step = per_element.mean(dim=2)
        per_step = per_step * valid_mask_f
        valid_count = valid_mask_f.sum(dim=1).clamp(min=1)
        per_sample = per_step.sum(dim=1) / valid_count
        return (per_sample * tw).mean()

    # --- Inference: generation ---

    def _resolve_inactive_action_dims(
        self, active_action_mask: Optional[Tensor], device: torch.device
    ) -> Optional[Tensor]:
        """Resolve which unified-action dims must ride the analytic noise path.

        An explicit ``active_action_mask`` wins; otherwise the active indices
        are inferred from the attached unify normalizer's scatter map (its
        absence, or a width mismatch with ``action_dim``, disables pinning).
        Returns a bool ``(action_dim,)`` mask of INACTIVE dims, or ``None``
        when every dim is active.
        """
        if active_action_mask is None:
            normalizer = getattr(self, "normalizer", None)
            active_action_indices = getattr(normalizer, "_dst_index", None)
            unified_action_dim = getattr(normalizer, "_unify_dim", None)
            if (
                active_action_indices is not None
                and unified_action_dim is not None
                and int(unified_action_dim) == self.action_dim
            ):
                active_action_indices = torch.as_tensor(active_action_indices, device=device, dtype=torch.long)
                if active_action_indices.numel() and (
                    int(active_action_indices.min()) < 0 or int(active_action_indices.max()) >= self.action_dim
                ):
                    raise ValueError(
                        f"Unified action indices must be within [0, {self.action_dim}); "
                        f"got {active_action_indices.tolist()}."
                    )
                active_action_mask = torch.zeros(self.action_dim, device=device, dtype=torch.bool)
                active_action_mask[active_action_indices] = True

        if active_action_mask is None:
            return None
        active_action_mask = torch.as_tensor(active_action_mask, device=device, dtype=torch.bool)
        if active_action_mask.shape != (self.action_dim,):
            raise ValueError(
                f"active_action_mask must have shape ({self.action_dim},); got {tuple(active_action_mask.shape)}."
            )
        inactive_action_dims = ~active_action_mask
        if not bool(inactive_action_dims.any()):
            return None
        return inactive_action_dims

    @torch.no_grad()
    def generate(
        self,
        schedule,
        prompt: str,
        *,
        vace_video=None,
        first_frame_image=None,
        num_frames: int = 49,
        action_num_frames: Optional[int] = None,
        height: int = 384,
        width: int = 320,
        seed: int = 42,
        tiled: bool = True,
        input_video_latents: Optional[Tensor] = None,
        num_inference_steps: int = 50,
        shift: float = 5.0,
        tile_size: tuple = None,
        tile_stride: tuple = None,
        dit_cache=None,
        decode_video: bool = True,
        profile: bool = False,
        vace_cache: Optional[dict] = None,
        prompt_embed_cache: Optional[dict] = None,
        proprio: Optional[Tensor] = None,
        cfg_scale: float = 1.0,
        cfg_merge: bool = False,
        active_action_mask: Optional[Tensor] = None,
        use_aux_kv_prefill: bool = False,
        **extra_pipeline_inputs: Any,
    ) -> dict:
        """Execute joint video-action denoising driven by a schedule.

        This is the single entry point for inference. External code
        (engine) should call this instead of touching video_backbone directly.

        Args:
            num_frames: Video frame count passed to the video backbone. For
                RoboTwin this is the post-``video_stride`` count seen during
                training, not the raw action window length.
            action_num_frames: Raw state/action window length. Generated
                action chunk length is ``action_num_frames - 1``. Defaults to
                ``num_frames`` for datasets whose video/action rates match.
            active_action_mask: Optional ``(action_dim,)`` boolean mask for the
                benchmark being generated. Inactive unified-action dimensions
                stay on their analytic zero-padding noise path. When omitted,
                the mask is inferred from the attached unified normalizer.

        Returns:
            dict with ``video`` (list of PIL images or None) and
            ``actions`` ((T, action_dim) numpy array).
        """
        import time

        from tqdm import tqdm

        # Defensive: deploy/model_loader.py:161 already flips eval at load,
        # but ad-hoc callers (notebooks, mid-training eval callbacks) might
        # invoke `generate()` without going through that path. Idempotent
        # — guards CFG dropout (e.g. CosmosPredict25 §14.7) and any other
        # training-only behavior from firing during inference.
        self.eval()

        vb = self.video_backbone
        device = self.device
        dtype = self.dtype

        t0 = time.time()

        # §15 — validate CFG up front. CFG vs dit_cache (§15.D6): cond/uncond
        # use the same cache key, so re-running uncond off a cond-tagged hit
        # would silently corrupt the velocity prediction. MVP keeps it simple
        # — disable the cache whenever CFG is on; future work can add a
        # (cond, uncond) slot. CFG is applied by the denoising loop below, not
        # forwarded to the backbone preprocess (Wan does no CFG at inference).
        cfg_scale_f = float(cfg_scale)
        if cfg_scale_f < 1.0:
            raise ValueError(f"cfg_scale must be >= 1.0; got {cfg_scale!r}.")
        if cfg_scale_f > 1.0:
            dit_cache = None

        action_num_frames = int(action_num_frames if action_num_frames is not None else num_frames)

        # CFG knobs ARE forwarded so a CFG-capable backbone (CosmosPredict25)
        # can materialise ``inputs_shared['uncond_context']`` from its own
        # encoder; the denoising loop below then applies CFG via
        # ``cfg_scale_f`` / ``cfg_merge``. Wan does no CFG at inference and
        # swallows these via ``**kw``, so its behaviour is unchanged.
        inputs_shared = vb.preprocess_input_for_inference(
            prompt=prompt,
            vace_video=vace_video,
            first_frame_image=first_frame_image,
            num_frames=num_frames,
            height=height,
            width=width,
            seed=seed,
            num_inference_steps=num_inference_steps,
            shift=shift,
            tiled=tiled,
            vace_cache=vace_cache,
            prompt_embed_cache=prompt_embed_cache,
            cfg_scale=cfg_scale,
            cfg_merge=cfg_merge,
        )

        if profile:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            logger.info("[WAM_PROFILE] pipeline_prep: %.3fs", time.time() - t0)

        if input_video_latents is not None:
            inputs_shared["latents"] = input_video_latents
        # Architecture-specific pipeline inputs (e.g. tri_system's vlm_inputs /
        # vlm_hidden / vlm_attention_mask) are forwarded as-is. Subclasses
        # extract what they recognize in their forward(); unrelated architectures
        # never see these keys because callers only pass them via super().generate.
        for key, value in extra_pipeline_inputs.items():
            if value is not None:
                inputs_shared[key] = value
        ref_latents = inputs_shared.get("first_frame_latents")
        if ref_latents is not None:
            latents = inputs_shared["latents"].clone()
            latents[:, :, : ref_latents.shape[2]] = ref_latents
            inputs_shared["latents"] = latents
        if self.uses_proprioception:
            if proprio is None:
                raise ValueError("use_proprioception=True requires `proprio` during generation.")
            inputs_shared["proprio"] = proprio.to(device=device, dtype=dtype)

        action_latents = torch.randn(
            1,
            action_num_frames - 1,
            self.action_dim,
            device=device,
            dtype=dtype,
            generator=torch.Generator(device=device).manual_seed(seed),
        )

        # Unified-action checkpoints scatter raw actions into a larger zero-padded
        # space.  The inactive dimensions may be excluded from the training loss,
        # so their predicted flow is unconstrained.  Keep those dimensions on the
        # analytic forward-noise path instead of feeding unconstrained updates back
        # into the next denoising step.
        inactive_action_noise = None
        inactive_action_dims = self._resolve_inactive_action_dims(active_action_mask, device)

        num_train_ts_v = float(self.video_scheduler.num_train_timesteps)
        num_train_ts_a = float(self.action_scheduler.num_train_timesteps)

        t_loop = time.time()

        # P07 opt-in exact 1-pass Aux-KV Prefill fast path: when enabled (and no CFG /
        # video decoding), run the 5B video+aux trunk ONCE before the denoising loop and
        # execute only the lightweight 32-token ActionDiT inside the loop.
        aux_kv_cache = None
        if use_aux_kv_prefill and cfg_scale_f == 1.0 and not decode_video and hasattr(self, "prefill_aux_kv"):
            kv_inputs = dict(inputs_shared)
            kv_inputs.pop("proprio", None)
            kv_inputs["timestep"] = torch.zeros((1,), dtype=dtype, device=device)
            aux_kv_cache = self.prefill_aux_kv(proprio=proprio, **kv_inputs)

        for i in tqdm(range(len(schedule) - 1), desc="Joint denoising"):
            t_v, t_a = schedule[i]
            t_v_next, t_a_next = schedule[i + 1]

            sigma_v = t_v / num_train_ts_v
            sigma_a = t_a / num_train_ts_a
            sigma_v_next = t_v_next / num_train_ts_v
            sigma_a_next = t_a_next / num_train_ts_a

            video_stepping = sigma_v != sigma_v_next
            action_stepping = sigma_a != sigma_a_next

            if not video_stepping and not action_stepping:
                continue

            # A frozen stream (sigma plateau, e.g. linear_offset delay) still rides
            # the forward context: under a v→a-visible attention mask, dropping
            # its tokens would change the other stream's prediction. Freezing
            # only gates the *update* below, never the forward inputs.
            v_timestep = torch.tensor([t_v], dtype=dtype, device=device)
            a_timestep = torch.tensor([t_a], dtype=dtype, device=device)

            if aux_kv_cache is not None:
                noise_pred = None
                action_noise_pred = (
                    self.forward_action_with_kv_cache(
                        action_latents,
                        a_timestep,
                        aux_kv_cache,
                        proprio=proprio,
                        context=inputs_shared.get("context"),
                        context_mask=inputs_shared.get("context_mask"),
                        seq_lens=inputs_shared.get("seq_lens"),
                    )
                    if action_stepping
                    else None
                )
            elif (
                dit_cache is not None
                and video_stepping
                and not dit_cache.should_recompute(sigma_v, require_action=action_stepping)
            ):
                # Reuse cached predictions from the previous joint forward.
                # Joint denoising can only skip the whole DiT call when the
                # action prediction was cached together with video prediction.
                noise_pred = dit_cache.get_cached()
                action_noise_pred = dit_cache.get_cached_action() if action_stepping else None
            else:
                if cfg_scale_f > 1.0:
                    # _forward_with_cfg runs its own cudagraph_mark_step_begin()
                    # before each inner forward (1 for cfg_merge, 2 for sequential).
                    noise_pred, action_noise_pred = self._forward_with_cfg(
                        action_latents=action_latents,
                        a_timestep=a_timestep,
                        inputs_shared=inputs_shared,
                        v_timestep=v_timestep,
                        cfg_scale=cfg_scale_f,
                        cfg_merge=bool(cfg_merge),
                    )
                else:
                    torch.compiler.cudagraph_mark_step_begin()
                    noise_pred, action_noise_pred = self.forward(
                        action_latents,
                        a_timestep,
                        **inputs_shared,
                        timestep=v_timestep,
                    )
                if dit_cache is not None and video_stepping:
                    dit_cache.update(noise_pred, sigma_v, action_noise_pred)

            if video_stepping and noise_pred is not None:
                new_latents = inputs_shared["latents"] + noise_pred * (sigma_v_next - sigma_v)
                ref_latents = inputs_shared.get("first_frame_latents")
                if ref_latents is not None:
                    new_latents = new_latents.clone()
                    new_latents[:, :, : ref_latents.shape[2]] = ref_latents
                inputs_shared["latents"] = new_latents

            if action_stepping and action_noise_pred is not None:
                if inactive_action_dims is not None and inactive_action_noise is None:
                    sigma_a_f = float(sigma_a)
                    if sigma_a_f <= 0.0:
                        raise ValueError("Cannot initialize inactive action noise from a non-positive sigma.")
                    inactive_action_noise = action_latents[..., inactive_action_dims].detach().clone() / sigma_a_f
                action_latents = self.action_scheduler.flow_step(
                    action_noise_pred, sigma_a, sigma_a_next, action_latents
                )
                if inactive_action_dims is not None:
                    action_latents[..., inactive_action_dims] = inactive_action_noise * float(sigma_a_next)

        if profile:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            logger.info("[WAM_PROFILE] denoising_loop: %.3fs", time.time() - t_loop)

        # VAE decode. Fail-fast when the backbone is wired to an irreversible
        # external encoder — silently returning None would mask a config
        # mismatch (caller asked for pixels but the encoder cannot produce them).
        if decode_video:
            _assert_decode_video_supported(vb)
            video_frames = vb.decode_video(inputs_shared["latents"], tiled=tiled)
        else:
            video_frames = None

        actions = action_latents.squeeze(0).float().cpu().numpy()
        normalizer = getattr(self, "normalizer", None)
        if normalizer is not None:
            actions = normalizer.unnormalize(actions)

        return {"video": video_frames, "actions": actions}

    @torch.no_grad()
    def generate_best_of_k(
        self,
        schedule,
        prompt: str,
        *,
        num_candidates: int = 4,
        vace_video=None,
        first_frame_image=None,
        num_frames: int = 49,
        action_num_frames: Optional[int] = None,
        height: int = 384,
        width: int = 320,
        seed: int = 42,
        tiled: bool = True,
        input_video_latents: Optional[Tensor] = None,
        num_inference_steps: int = 50,
        shift: float = 5.0,
        dit_cache=None,
        decode_video: bool = False,
        profile: bool = False,
        vace_cache: Optional[dict] = None,
        prompt_embed_cache: Optional[dict] = None,
        proprio: Optional[Tensor] = None,
        cfg_scale: float = 1.0,
        cfg_merge: bool = False,
        active_action_mask: Optional[Tensor] = None,
        use_aux_kv_prefill: bool = False,
        **extra_pipeline_inputs: Any,
    ) -> dict:
        """Sample ``K`` candidate action chunks and select the consensus Best-of-K chunk (P04 + P07).

        When ``num_candidates <= 1`` this delegates directly to :meth:`generate` (R1).
        When ``use_aux_kv_prefill=True`` (and ``cfg_scale == 1.0``, ``not decode_video``),
        the 5B video+aux trunk runs **ONCE** (`B=1`), its KV cache is zero-copy expanded
        to batch size ``K``, and all ``K`` candidate action trajectories are denoised in
        parallel (`72x` fewer 5B trunk token-forwards for `K=4` vs vanilla B0 Best-of-4!).
        """
        k_cand = int(num_candidates)
        if k_cand <= 1:
            return self.generate(
                schedule,
                prompt,
                vace_video=vace_video,
                first_frame_image=first_frame_image,
                num_frames=num_frames,
                action_num_frames=action_num_frames,
                height=height,
                width=width,
                seed=seed,
                tiled=tiled,
                input_video_latents=input_video_latents,
                num_inference_steps=num_inference_steps,
                shift=shift,
                dit_cache=dit_cache,
                decode_video=decode_video,
                profile=profile,
                vace_cache=vace_cache,
                prompt_embed_cache=prompt_embed_cache,
                proprio=proprio,
                cfg_scale=cfg_scale,
                cfg_merge=cfg_merge,
                active_action_mask=active_action_mask,
                use_aux_kv_prefill=use_aux_kv_prefill,
                **extra_pipeline_inputs,
            )

        from openwam.model.architectures.dual_system.aux_verifier import score_action_medoid_consistency_pure

        # Fast Batched P07 KV-Prefill path: 1 trunk forward + batched B=K ActionDiT denoising
        if use_aux_kv_prefill and float(cfg_scale) == 1.0 and not decode_video and hasattr(self, "prefill_aux_kv"):
            self.eval()
            vb = self.video_backbone
            device = self.device
            dtype = self.dtype
            act_nf = int(action_num_frames if action_num_frames is not None else num_frames)

            inputs_shared = vb.preprocess_input_for_inference(
                prompt=prompt,
                vace_video=vace_video,
                first_frame_image=first_frame_image,
                num_frames=num_frames,
                height=height,
                width=width,
                seed=seed,
                num_inference_steps=num_inference_steps,
                shift=shift,
                tiled=tiled,
                vace_cache=vace_cache,
                prompt_embed_cache=prompt_embed_cache,
                cfg_scale=cfg_scale,
                cfg_merge=cfg_merge,
            )
            if input_video_latents is not None:
                inputs_shared["latents"] = input_video_latents
            for key, value in extra_pipeline_inputs.items():
                if value is not None:
                    inputs_shared[key] = value
            ref_latents = inputs_shared.get("first_frame_latents")
            if ref_latents is not None:
                latents = inputs_shared["latents"].clone()
                latents[:, :, : ref_latents.shape[2]] = ref_latents
                inputs_shared["latents"] = latents
            if self.uses_proprioception:
                if proprio is None:
                    raise ValueError("use_proprioception=True requires `proprio` during generation.")
                inputs_shared["proprio"] = proprio.to(device=device, dtype=dtype)

            kv_inputs = dict(inputs_shared)
            kv_inputs.pop("proprio", None)
            kv_inputs["timestep"] = torch.zeros((1,), dtype=dtype, device=device)
            aux_kv_cache = self.prefill_aux_kv(proprio=proprio, **kv_inputs)

            # Build K distinct per-seed initial action noises matching serial generate(seed=seed+k)
            action_latents = torch.cat(
                [
                    torch.randn(
                        1,
                        act_nf - 1,
                        self.action_dim,
                        device=device,
                        dtype=dtype,
                        generator=torch.Generator(device=device).manual_seed(int(seed) + idx),
                    )
                    for idx in range(k_cand)
                ],
                dim=0,
            )

            inactive_action_noise = None
            inactive_action_dims = self._resolve_inactive_action_dims(active_action_mask, device)
            num_train_ts_a = float(self.action_scheduler.num_train_timesteps)

            for i in range(len(schedule) - 1):
                _t_v, t_a = schedule[i]
                _t_v_next, t_a_next = schedule[i + 1]
                sigma_a = t_a / num_train_ts_a
                sigma_a_next = t_a_next / num_train_ts_a
                if sigma_a == sigma_a_next:
                    continue
                a_timestep = torch.full((k_cand,), t_a, dtype=dtype, device=device)
                action_noise_pred = self.forward_action_with_kv_cache(
                    action_latents,
                    a_timestep,
                    aux_kv_cache,
                    proprio=proprio,
                    context=inputs_shared.get("context"),
                    context_mask=inputs_shared.get("context_mask"),
                    seq_lens=inputs_shared.get("seq_lens"),
                )
                if inactive_action_dims is not None and inactive_action_noise is None:
                    sigma_a_f = float(sigma_a)
                    if sigma_a_f <= 0.0:
                        raise ValueError("Cannot initialize inactive action noise from a non-positive sigma.")
                    inactive_action_noise = action_latents[..., inactive_action_dims].detach().clone() / sigma_a_f
                action_latents = self.action_scheduler.flow_step(
                    action_noise_pred, sigma_a, sigma_a_next, action_latents
                )
                if inactive_action_dims is not None:
                    action_latents[..., inactive_action_dims] = inactive_action_noise * float(sigma_a_next)

            normalizer = getattr(self, "normalizer", None)
            candidates_np = []
            for idx in range(k_cand):
                act_i = action_latents[idx].float().cpu().numpy()
                if normalizer is not None:
                    act_i = normalizer.unnormalize(act_i)
                candidates_np.append(act_i)
            batched_used = True
        else:
            candidates_np = []
            for idx in range(k_cand):
                out_i = self.generate(
                    schedule,
                    prompt,
                    vace_video=vace_video,
                    first_frame_image=first_frame_image,
                    num_frames=num_frames,
                    action_num_frames=action_num_frames,
                    height=height,
                    width=width,
                    seed=int(seed) + idx,
                    tiled=tiled,
                    input_video_latents=input_video_latents,
                    num_inference_steps=num_inference_steps,
                    shift=shift,
                    dit_cache=dit_cache,
                    decode_video=decode_video,
                    profile=profile,
                    vace_cache=vace_cache,
                    prompt_embed_cache=prompt_embed_cache,
                    proprio=proprio,
                    cfg_scale=cfg_scale,
                    cfg_merge=cfg_merge,
                    active_action_mask=active_action_mask,
                    use_aux_kv_prefill=False,
                    **extra_pipeline_inputs,
                )
                candidates_np.append(out_i["actions"])
            batched_used = False

        medoid_scores = score_action_medoid_consistency_pure([c.reshape(-1).tolist() for c in candidates_np])
        best_idx = max(range(k_cand), key=lambda idx: medoid_scores[idx])
        return {
            "video": None,
            "actions": candidates_np[best_idx],
            "best_of_k": {
                "num_candidates": k_cand,
                "best_idx": best_idx,
                "best_seed": int(seed) + best_idx,
                "medoid_scores": [round(float(s), 6) for s in medoid_scores],
                "batched_kv_prefill": batched_used,
            },
        }

    # --- §15: Classifier-Free Guidance helpers (inference-time) ---

    def _forward_with_cfg(
        self,
        *,
        action_latents: Optional[Tensor],
        a_timestep: Optional[Tensor],
        inputs_shared: dict,
        v_timestep: Tensor,
        cfg_scale: float,
        cfg_merge: bool,
    ) -> tuple:
        """Run cond + uncond forwards and combine via ``pred = uncond + s·(cond - uncond)``.

        Two paths gated on ``cfg_merge``:

        - ``cfg_merge=False`` (default): two sequential forwards. The cond
          branch consumes ``inputs_shared['context']`` unchanged; the uncond
          branch temporarily swaps in ``inputs_shared['uncond_context']`` and
          swaps back via ``try/finally``.
        - ``cfg_merge=True``: stack ``[uncond, cond]`` along batch axis 0 for
          all batch-shaped tensors in ``inputs_shared`` plus ``action_latents``
          and the timesteps, then chunk the merged output. One forward, ~B=2
          memory peak.

        Action and video streams share the same text context, so a single
        ``cfg_scale`` is applied to both ``noise_pred`` and (when present)
        ``action_noise_pred``.
        """
        uncond_context = inputs_shared.get("uncond_context")
        if not isinstance(uncond_context, Tensor):
            raise RuntimeError(
                "CFG combine requested but `inputs_shared['uncond_context']` is missing "
                "or not a tensor. `preprocess_input_for_inference` should populate it when "
                "cfg_scale > 1.0."
            )

        if cfg_merge:
            expanded, exp_al, exp_vt, exp_at = _expand_inputs_for_cfg(
                inputs_shared,
                action_latents=action_latents,
                v_timestep=v_timestep,
                a_timestep=a_timestep,
            )
            torch.compiler.cudagraph_mark_step_begin()
            merged_noise, merged_action = self.forward(exp_al, exp_at, **expanded, timestep=exp_vt)
            uncond_noise, cond_noise = merged_noise.chunk(2, dim=0)
            noise_pred = _combine_cfg(uncond_noise, cond_noise, cfg_scale)
            if isinstance(merged_action, Tensor):
                uncond_action, cond_action = merged_action.chunk(2, dim=0)
                action_noise_pred = _combine_cfg(uncond_action, cond_action, cfg_scale)
            else:
                action_noise_pred = None
            return noise_pred, action_noise_pred

        # Sequential path: cond → uncond → combine. Mark before each forward
        # so CUDA Graph tree sees both as distinct dispatch sites.
        torch.compiler.cudagraph_mark_step_begin()
        cond_noise, cond_action = self.forward(action_latents, a_timestep, **inputs_shared, timestep=v_timestep)
        saved_context = inputs_shared["context"]
        inputs_shared["context"] = uncond_context
        try:
            torch.compiler.cudagraph_mark_step_begin()
            uncond_noise, uncond_action = self.forward(action_latents, a_timestep, **inputs_shared, timestep=v_timestep)
        finally:
            inputs_shared["context"] = saved_context

        noise_pred = _combine_cfg(uncond_noise, cond_noise, cfg_scale)
        if isinstance(cond_action, Tensor) and isinstance(uncond_action, Tensor):
            action_noise_pred = _combine_cfg(uncond_action, cond_action, cfg_scale)
        else:
            # One side dropped the action stream; keep cond as-is.
            action_noise_pred = cond_action
        return noise_pred, action_noise_pred

    # --- Deploy helpers (combine action module + video backbone) ---

    def apply_compile_optimizations(self, compile_cfg) -> None:
        """Apply architecture-specific deploy-time compile optimizations."""
        _ = compile_enabled(compile_cfg, default=False, strict=True)
        vb_compile = getattr(getattr(self, "video_backbone", None), "apply_compile_optimizations", None)
        if callable(vb_compile):
            vb_compile(compile_cfg)

    @abstractmethod
    def forward(
        self,
        noisy_actions: Optional[Tensor],
        action_timestep: Optional[Tensor],
        *,
        proprio: Optional[Tensor] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        **pipeline_inputs,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Run the joint video + action forward.

        Each concrete architecture implements its own forward end-to-end —
        runs the video DiT block loop, captures or interleaves with the
        action stream as appropriate, and returns
        ``(video_noise_pred, action_noise_pred)``. When ``noisy_actions`` is
        None (CFG nega pass / video-only generation) the action term is
        None.
        """
        ...


# ----------------------------------------------------------------------
# §15 — Classifier-Free Guidance helpers (module-level so they stay
# stateless / testable without a full architecture instance).
# ----------------------------------------------------------------------


def _combine_cfg(uncond: Tensor, cond: Tensor, scale: float) -> Tensor:
    """Linear CFG combine: ``uncond + scale·(cond - uncond)``.

    Matches upstream Cosmos formula in
    ``cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py:484-488``.
    """
    return uncond + float(scale) * (cond - uncond)


# Keys in ``inputs_shared`` that carry a leading batch axis and therefore
# need duplication when stacking ``[uncond, cond]`` for cfg_merge=True.
_CFG_BATCH_AXIS_KEYS: tuple = (
    "latents",
    "input_latents",
    "proprio",
    "first_frame_latents",
    "seq_lens",
    "context_mask",
    # cosmos_predict25 TI2V emits ``condition_mask`` of shape (B, 1, T_lat, H_lat, W_lat)
    # in ``_finalize_ti2v_inputs`` and the wrapper cats it to ``x_in`` along
    # dim=1; cfg_merge=True must double B here or that cat shape-mismatches.
    "condition_mask",
)


def _expand_inputs_for_cfg(
    inputs_shared: dict,
    *,
    action_latents: Optional[Tensor],
    v_timestep: Tensor,
    a_timestep: Optional[Tensor],
) -> Tuple[dict, Optional[Tensor], Tensor, Optional[Tensor]]:
    """Stack ``[uncond, cond]`` along batch axis for the cfg_merge=True path.

    Returns ``(expanded_inputs_shared, action_latents, v_timestep, a_timestep)``
    where the inputs_shared copy has:

    - ``context`` replaced by ``cat([uncond_context, cond_context], dim=0)``
    - ``uncond_context`` cleared (downstream forwards don't read it)
    - every other batch-axis tensor in ``_CFG_BATCH_AXIS_KEYS`` duplicated

    Scalar / None entries are passed through unchanged.
    """
    uncond_context = inputs_shared["uncond_context"]
    cond_context = inputs_shared["context"]
    expanded = dict(inputs_shared)
    expanded["context"] = torch.cat([uncond_context, cond_context], dim=0)
    expanded["uncond_context"] = None

    # proprio can come in raw 1D ``(D,)`` shape (the architecture's
    # ``_compute_proprio`` normalises inside forward); cfg_merge
    # stacks BEFORE forward so we must normalise to ``(B, D)`` first,
    # otherwise ``cat([(D,), (D,)], dim=0)`` lands on ``(2·D,)`` and the
    # last-dim check downstream raises. Mirrors the (B, 1, D) → (B, D)
    # squeeze the architecture itself does.
    proprio = expanded.get("proprio")
    if isinstance(proprio, Tensor):
        if proprio.ndim == 1:
            expanded["proprio"] = proprio.unsqueeze(0)
        elif proprio.ndim == 3 and proprio.shape[1] == 1:
            expanded["proprio"] = proprio[:, 0, :]

    for key in _CFG_BATCH_AXIS_KEYS:
        v = expanded.get(key)
        if isinstance(v, Tensor):
            expanded[key] = torch.cat([v, v], dim=0)
    al = torch.cat([action_latents, action_latents], dim=0) if isinstance(action_latents, Tensor) else None
    vt = torch.cat([v_timestep, v_timestep], dim=0) if isinstance(v_timestep, Tensor) else v_timestep
    at = torch.cat([a_timestep, a_timestep], dim=0) if isinstance(a_timestep, Tensor) else None
    return expanded, al, vt, at
