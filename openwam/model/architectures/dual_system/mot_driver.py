"""DualSystem MoT (Mixture-of-Transformers) driver: per-layer mixed attention
across a video backbone and an action backbone.

Each backbone runs the prefix of one DiT block (``pre_attn_at_layer``) to yield
Q/K/V; the driver concatenates the two modalities along the sequence dimension,
runs a single mixed self-attention with a joint mask, splits the result, and
feeds each slice through that modality's block suffix (``post_attn_at_layer``).
Inspired by FastWAM-Joint's ``MoT.forward`` + ``_build_mot_attention_mask``
(``references/FastWAM/src/fastwam/models/wan22/{mot.py,fastwam_joint.py}``).
The driver owns no parameters — a plain Python class, absent from ``state_dict``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from openwam.model.architectures.utils.common import compute_video_tokens_per_frame
from openwam.model.architectures.utils.mask_modes import (
    ACTION_SEES_VIDEO,
    build_cross_modal_attention_mask,
    build_depth_group_attention_mask,
    set_video_attention_mask_mode,
    validate_attention_mask_mode,
    widen_mask_for_prefix_kv,
)

if TYPE_CHECKING:
    from openwam.model.action_backbone.base import ActionDiTBackbone
    from openwam.model.architectures.base import ActionState
    from openwam.model.architectures.dual_system.depth_group import DepthGroupSpec
    from openwam.model.video_backbone.base import BlockLoopState, VideoBackbone


@dataclass
class AuxKVCache:
    """Layer-wise cached K/V tensors for causal ``[V_0 | Aux]`` 1-pass prefill (P07).

    Valid strictly when ``aux_sees_action=False`` (so neither ``V_0`` nor ``Aux``
    depends on ``action_latents``), ``not training``, 1-frame contracted video
    at ``t=0``, and deterministic query noise (``inference_noise_mode != 'step'``).
    """

    k_by_layer: tuple[Tensor, ...]
    v_by_layer: tuple[Tensor, ...]
    s_video_and_aux: int
    s_video_only: int
    s_aux: int
    prefix_kv_len: int
    depth_group_collector: dict[int, Tensor]
    vstate_final: "BlockLoopState"
    aux_injection_start_layer: int = 0


class DualSystemMoTDriver:
    """Drives joint self-attention across a video backbone and an action backbone.

    Validates structural compatibility at construction time:

    - ``vb.num_layers == ab.num_layers`` (one joint attention per layer)
    - ``vb.num_heads == ab.num_heads`` and ``vb.head_dim == ab.head_dim``
      (so concatenated Q/K/V can run through a single attention; FastWAM's
      "two experts share the per-head attention space" pattern)

    Hidden dim (``vb.dim`` vs ``ab.dim``) does **not** need to match — each
    backbone owns its own Q/K/V projections that map their residual streams
    into the shared ``num_heads * head_dim`` attention space.

    The cross-modal ``[Sv+Sa, Sv+Sa]`` mask is built once per
    :meth:`run_joint_loop` and reused across layers. ``v↔v`` follows
    ``vb.video_attention_mask_mode``; ``a↔a`` is fully connected; the v↔a
    coupling follows ``attention_mask_mode`` — see :mod:`utils.mask_modes`
    for the four modes (default ``action_sees_video``, the FastWAM-Joint
    layout where video does not see action so video-KV prefill stays correct).
    """

    def __init__(
        self,
        vb: "VideoBackbone",
        ab: "ActionDiTBackbone",
        *,
        mot_checkpoint_mixed_attn: bool = True,
        attention_mask_mode: str = ACTION_SEES_VIDEO,
        video_attention_mask_mode: Optional[str] = None,
    ) -> None:
        if vb.num_layers != ab.num_layers:
            raise ValueError(
                f"DualSystemMoTDriver: video num_layers ({vb.num_layers}) must equal "
                f"action num_layers ({ab.num_layers}) for joint self-attention."
            )
        if vb.num_heads != ab.num_heads:
            raise ValueError(
                f"DualSystemMoTDriver: video num_heads ({vb.num_heads}) must equal "
                f"action num_heads ({ab.num_heads}). Per-head attention layout must match so "
                f"the concatenated Q/K/V can run through a single attention."
            )
        if vb.head_dim != ab.head_dim:
            raise ValueError(
                f"DualSystemMoTDriver: video head_dim ({vb.head_dim}) must equal action head_dim ({ab.head_dim})."
            )
        validate_attention_mask_mode(attention_mask_mode)

        self.vb = vb
        self.ab = ab
        self.num_layers = vb.num_layers
        self.num_heads = vb.num_heads
        self.head_dim = vb.head_dim
        self.mot_checkpoint_mixed_attn = bool(mot_checkpoint_mixed_attn)
        self.attention_mask_mode = attention_mask_mode

        # Allow the architecture / config to override the video v↔v sub-mode.
        # When None we defer to whatever ``vb.video_attention_mask_mode`` reports.
        set_video_attention_mask_mode(vb, video_attention_mask_mode)

    # ------------------------------------------------------------------
    # Mixed attention
    # ------------------------------------------------------------------

    def _build_attention_mask(
        self,
        s_video: int,
        s_action: int,
        video_tokens_per_frame: int,
        *,
        device: torch.device,
    ) -> Tensor:
        """Build the ``[Sv+Sa, Sv+Sa]`` cross-modal bool mask for the configured mode.

        Delegates to :func:`build_cross_modal_attention_mask`. ``v↔v`` follows
        ``vb.video_attention_mask_mode``; ``a↔a`` is fully connected; ``v↔a``
        follows ``attention_mask_mode`` (see :mod:`utils.mask_modes`).
        """
        return build_cross_modal_attention_mask(
            self.vb,
            s_video=s_video,
            s_action=s_action,
            video_tokens_per_frame=video_tokens_per_frame,
            mode=self.attention_mask_mode,
            device=device,
        )

    def _mixed_attention(
        self,
        q_cat: Tensor,
        k_cat: Tensor,
        v_cat: Tensor,
        attn_mask: Optional[Tensor],
    ) -> Tensor:
        """Single mixed self-attention over the concatenated [v, a] sequence.

        Inputs are ``(B, S, H*D)`` (the layout produced by ``pre_attn_at_layer``
        in both backbones). Output is the same layout. SDPA is used so an
        optional bool ``attn_mask`` (True = keep) can be honored.
        """
        n = self.num_heads
        q = rearrange(q_cat, "b s (n d) -> b n s d", n=n)
        k = rearrange(k_cat, "b s (n d) -> b n s d", n=n)
        v = rearrange(v_cat, "b s (n d) -> b n s d", n=n)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return rearrange(out, "b n s d -> b s (n d)", n=n)

    # ------------------------------------------------------------------
    # Per-layer step
    # ------------------------------------------------------------------

    def _video_tokens_per_frame(self, vstate: "BlockLoopState") -> int:
        """Tokens per video frame, derived from the spatial dims in vstate.

        Delegates to :func:`compute_video_tokens_per_frame`, which returns
        ``h * w`` from the spatial dims populated on ``vstate``.
        """
        return compute_video_tokens_per_frame(vstate, "DualSystemMoTDriver")

    def step(
        self,
        layer_id: int,
        vstate: "BlockLoopState",
        astate: "ActionState",
        attn_mask: Optional[Tensor] = None,
        *,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        s_aux: int = 0,
        action_aux_gate_alpha: Optional[Tensor] = None,
        aux_action_bridge: Optional[nn.Module] = None,
        aux_bridge_scale: float = 1.0,
    ) -> Tuple["BlockLoopState", "ActionState"]:
        if use_gradient_checkpointing and self.ab.training:
            return self._step_checkpointed(
                layer_id,
                vstate,
                astate,
                attn_mask=attn_mask,
                offload=use_gradient_checkpointing_offload,
                s_aux=s_aux,
                action_aux_gate_alpha=action_aux_gate_alpha,
                aux_action_bridge=aux_action_bridge,
                aux_bridge_scale=aux_bridge_scale,
            )
        return self._step_impl(
            layer_id,
            vstate,
            astate,
            attn_mask=attn_mask,
            s_aux=s_aux,
            action_aux_gate_alpha=action_aux_gate_alpha,
            aux_action_bridge=aux_action_bridge,
            aux_bridge_scale=aux_bridge_scale,
        )

    def _step_impl(
        self,
        layer_id: int,
        vstate: "BlockLoopState",
        astate: "ActionState",
        attn_mask: Optional[Tensor] = None,
        *,
        suppress_inner_attn_ckpt: bool = False,
        s_aux: int = 0,
        action_aux_gate_alpha: Optional[Tensor] = None,
        aux_action_bridge: Optional[nn.Module] = None,
        aux_bridge_scale: float = 1.0,
    ) -> Tuple["BlockLoopState", "ActionState"]:
        """Unwrapped per-layer body. See :meth:`step` for the public entry point.

        INVARIANT (consumed by :meth:`_step_checkpointed`): this method must
        only reassign the two layer-varying tensor fields ``vstate.hidden_states`` and
        ``astate.payload.x_action``. It MUST NOT mutate any layer-invariant
        field of ``vstate`` / ``astate`` in place — concretely, do not append
        to ``vace_hints``, write into ``extras``, or mutate ``context`` /
        ``freqs`` / ``t_mod``. ``_step_checkpointed`` runs this body inside
        ``torch.utils.checkpoint`` against shallow copies of the state
        objects; only ``x`` / ``x_action`` are isolated, everything else is
        shared by reference. In-place writes there would be re-applied on
        the backward recompute and silently corrupt the outer state without
        any test detecting it.
        """
        vb = self.vb
        ab = self.ab

        q_v, k_v, v_v, vpost = vb.pre_attn_at_layer(layer_id, vstate)
        q_a, k_a, v_a, apost = ab.pre_attn_at_layer(layer_id, astate)

        if q_v.dtype != q_a.dtype:
            raise RuntimeError(
                f"DualSystemMoTDriver: dtype mismatch at layer {layer_id} "
                f"(video={q_v.dtype}, action={q_a.dtype}). Both backbones "
                "must produce attention inputs in matching dtype."
            )
        if q_v.device != q_a.device:
            raise RuntimeError(
                f"DualSystemMoTDriver: device mismatch at layer {layer_id} (video={q_v.device}, action={q_a.device})."
            )

        s_video = q_v.shape[1]
        s_action = q_a.shape[1]
        k_cat = torch.cat([k_v, k_a], dim=1)
        v_cat = torch.cat([v_v, v_a], dim=1)

        if (action_aux_gate_alpha is not None or aux_action_bridge is not None) and s_aux > 0:
            # Flamingo-MoT Exact Zero-Shock Residual Gate (WU-4) / GeMoActionBridge (v6):
            # Decouple Action->Aux attention so Aux keys NEVER dilute Action's Softmax
            # denominator at Step 0 (exact 0.000000 B0 delta at init!).
            prefix_len = k_v.shape[1] - s_video
            s_vid_only = s_video - s_aux
            aux_col_start = prefix_len + s_vid_only
            aux_col_end = aux_col_start + s_aux

            mask_v = attn_mask[..., :s_video, :] if attn_mask is not None else None
            if self.mot_checkpoint_mixed_attn and ab.training and not suppress_inner_attn_ckpt:
                attn_v = torch.utils.checkpoint.checkpoint(
                    self._mixed_attention, q_v, k_cat, v_cat, mask_v, use_reentrant=False
                )
            else:
                attn_v = self._mixed_attention(q_v, k_cat, v_cat, mask_v)

            k_base = torch.cat([k_v[:, :aux_col_start], k_a], dim=1)
            v_base = torch.cat([v_v[:, :aux_col_start], v_a], dim=1)
            if attn_mask is not None:
                mask_a_base = torch.cat(
                    [
                        attn_mask[..., s_video:, :aux_col_start],
                        attn_mask[..., s_video:, aux_col_end:],
                    ],
                    dim=-1,
                )
            else:
                mask_a_base = None
            k_aux = k_v[:, aux_col_start:aux_col_end]
            v_aux = v_v[:, aux_col_start:aux_col_end]
            if aux_action_bridge is not None:
                k_aux, v_aux = aux_action_bridge.adapt_kv(k_aux, v_aux)

            attn_a_base = self._mixed_attention(q_a, k_base, v_base, mask_a_base)
            attn_a_aux = self._mixed_attention(q_a, k_aux, v_aux, attn_mask=None)
            if aux_action_bridge is not None:
                delta_a = aux_action_bridge.project_out(attn_a_aux)
                if aux_bridge_scale != 1.0:
                    delta_a = delta_a * aux_bridge_scale
                attn_a = attn_a_base + delta_a
            else:
                gate = torch.tanh(action_aux_gate_alpha).to(dtype=attn_a_base.dtype, device=attn_a_base.device)
                attn_a = attn_a_base + gate * attn_a_aux
        else:
            q_cat = torch.cat([q_v, q_a], dim=1)
            # Contract: `run_joint_loop` pre-builds ``attn_mask`` once per forward and
            # passes it in for every layer. _step_impl does NOT rebuild the mask
            # itself; any direct caller must pass the same pre-built mask.
            if self.mot_checkpoint_mixed_attn and ab.training and not suppress_inner_attn_ckpt:
                mixed = torch.utils.checkpoint.checkpoint(
                    self._mixed_attention, q_cat, k_cat, v_cat, attn_mask, use_reentrant=False
                )
            else:
                mixed = self._mixed_attention(q_cat, k_cat, v_cat, attn_mask)
            attn_v, attn_a = mixed.split([s_video, s_action], dim=1)

        vstate = vb.post_attn_at_layer(layer_id, vstate, attn_v.contiguous(), vpost)
        astate = ab.post_attn_at_layer(layer_id, astate, attn_a.contiguous(), apost)
        return vstate, astate

    def _step_checkpointed(
        self,
        layer_id: int,
        vstate: "BlockLoopState",
        astate: "ActionState",
        *,
        attn_mask: Optional[Tensor],
        offload: bool,
        s_aux: int = 0,
        action_aux_gate_alpha: Optional[Tensor] = None,
        aux_action_bridge: Optional[nn.Module] = None,
        aux_bridge_scale: float = 1.0,
    ) -> Tuple["BlockLoopState", "ActionState"]:
        """Run :meth:`_step_impl` under ``torch.utils.checkpoint``.

        ``_step_impl`` mutates ``vstate.hidden_states`` and ``astate.payload.x_action``
        as it walks the block, which is fine on forward but lethal on
        backward: ``torch.utils.checkpoint`` re-runs the closure during
        recompute, and that second mutation would clobber the post-forward
        value held by the outer state objects, leaving them pointing at a
        recomputed activation from an earlier layer once backward unwinds.

        We avoid that by giving the closure shallow copies of the state
        containers (``copy.copy`` on the dataclass / payload — same field
        references, fresh wrappers). Layer-invariant fields like
        ``context`` / ``freqs`` / ``t_mod`` / ``vace_hints`` / ``extras``
        are still shared by reference (cheap), but the two tensor fields
        the body writes (``x`` / ``x_action``) live on the local copies so
        recompute never touches the outer references the caller and the
        autograd graph hold. After the checkpoint returns we propagate the
        new tensor values onto the outer ``vstate`` / ``astate`` for the
        next layer's iteration in ``run_joint_loop``.
        """
        outer_payload = astate.payload

        # ``rope_freqs`` and ``time_mod`` look layer-invariant, but the
        # depth-group arm mutates them *outside* the layer loop: the 3D block
        # extends both to cover the appended query tokens, and ``extract``
        # truncates them back once the loop ends. Sharing the reference would
        # therefore let the post-loop (truncated) values leak into the
        # recompute, and the recomputed layer would mix 120-token modulation
        # with 600-token hidden states
        # ("the size of tensor a (600) must match the size of tensor b (120)").
        # Capture them by value at layer entry, where they are still extended.
        captured_freqs = vstate.rope_freqs
        captured_time_mod = vstate.time_mod

        def _run(vx: Tensor, ax: Tensor, gate_alpha: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
            local_vstate = copy.copy(vstate)
            local_astate = copy.copy(astate)
            local_payload = copy.copy(outer_payload)
            local_astate.payload = local_payload
            local_vstate.hidden_states = vx
            local_vstate.rope_freqs = captured_freqs
            local_vstate.time_mod = captured_time_mod
            local_payload.x_action = ax
            if gate_alpha is not None or aux_action_bridge is not None:
                self._step_impl(
                    layer_id,
                    local_vstate,
                    local_astate,
                    attn_mask=attn_mask,
                    suppress_inner_attn_ckpt=True,
                    s_aux=s_aux,
                    action_aux_gate_alpha=gate_alpha,
                    aux_action_bridge=aux_action_bridge,
                    aux_bridge_scale=aux_bridge_scale,
                )
            else:
                self._step_impl(
                    layer_id,
                    local_vstate,
                    local_astate,
                    attn_mask=attn_mask,
                    suppress_inner_attn_ckpt=True,
                )
            return local_vstate.hidden_states, local_payload.x_action

        vx0 = vstate.hidden_states
        ax0 = outer_payload.x_action

        if offload:
            with torch.autograd.graph.save_on_cpu():
                new_vx, new_ax = torch.utils.checkpoint.checkpoint(
                    _run, vx0, ax0, action_aux_gate_alpha, use_reentrant=False
                )
        else:
            new_vx, new_ax = torch.utils.checkpoint.checkpoint(
                _run, vx0, ax0, action_aux_gate_alpha, use_reentrant=False
            )

        vstate.hidden_states = new_vx
        outer_payload.x_action = new_ax
        return vstate, astate

    def run_joint_loop(
        self,
        vstate: "BlockLoopState",
        astate: "ActionState",
        *,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        depth_group: Optional["DepthGroupSpec"] = None,
        depth_group_collector: Optional[dict] = None,
        collect_aux_readouts: bool = True,
        action_aux_gate_alphas: Optional[Tensor] = None,
        drop_future_video_for_action: bool = False,
        aux_action_bridges: Optional[nn.Module] = None,
        aux_bridge_scale: float = 1.0,
        repa_readout_layers: Optional[frozenset] = None,
        repa_collector: Optional[dict] = None,
    ) -> Tuple["BlockLoopState", "ActionState"]:
        """Run the full per-layer loop over both modalities.

        Builds the joint attention mask once from the initial shapes and
        reuses it across all layers (token counts and tokens-per-frame are
        layer-invariant during one forward). The two ``use_gradient_*``
        flags are forwarded to :meth:`step` so each layer may opt into
        step-level activation checkpointing — see the class docstring of
        :meth:`step` for memory/compute trade-offs.

        Depth-group arm (R-P1 path 1): when ``depth_group`` is not ``None`` the
        video backbone's ``hidden_states`` already carries
        ``[video | 3D query block]`` (see
        :func:`~openwam.model.architectures.dual_system.depth_group.inject_depth_group_tokens`),
        so the joint mask switches to
        :func:`build_depth_group_attention_mask`, which needs the video span
        split into first-frame / future segments. After every layer in
        ``depth_group.readout_layers``, the 3D slice of ``hidden_states`` is
        copied into ``depth_group_collector`` for the readout heads.

        ``depth_group_collector`` is caller-owned and mandatory in depth-group
        mode — the driver never allocates a hidden output channel, so a missing
        collector fails loudly instead of silently dropping the 3D features.
        """
        # Resolve sequence shapes from the backbone-populated f/h/w fields.
        # ``vstate.hidden_states.shape[1]`` is identical to ``f*tokens_per_frame`` for
        # backbones that carry a 3D ``(B, S, D)`` state (Wan), but for
        # backbones whose ``state.hidden_states`` is natively 5D ``(B, T, H, W, D)``
        # (CosmosPredict25) ``shape[1]`` is just ``T`` — wrong. Going through f and
        # the shared ``compute_video_tokens_per_frame`` helper is the only
        # formulation that works for both layouts.
        tokens_per_frame = self._video_tokens_per_frame(vstate)
        s_video = int(vstate.grid_frames) * tokens_per_frame
        payload = astate.payload
        if payload is None or not hasattr(payload, "x_action"):
            raise RuntimeError(
                "DualSystemMoTDriver: astate.payload must expose `x_action` (populated by ActionDiT.prepare_state)."
            )
        s_action = payload.x_action.shape[1]
        device = vstate.hidden_states.device

        s_3d = 0
        readout_layers: frozenset[int] = frozenset()
        if depth_group is not None:
            s_3d = int(depth_group.num_query_tokens)
            if collect_aux_readouts and depth_group_collector is None:
                raise ValueError(
                    "DualSystemMoTDriver: depth_group mode requires a caller-owned `depth_group_collector` dict."
                )
            if vstate.hidden_states.shape[1] != s_video + s_3d:
                raise RuntimeError(
                    f"DualSystemMoTDriver: depth-group mode expects vstate.hidden_states to be "
                    f"[video | 3D] = {s_video + s_3d} tokens, got {vstate.hidden_states.shape[1]}. "
                    "Was inject_depth_group_tokens called before run_joint_loop?"
                )
            if collect_aux_readouts:
                readout_layers = frozenset(int(layer) for layer in depth_group.readout_layers)
                unknown = [layer for layer in readout_layers if not 0 <= layer < self.num_layers]
                if unknown:
                    raise ValueError(
                        f"DualSystemMoTDriver: depth-group readout layers {sorted(unknown)} fall outside "
                        f"the trunk's {self.num_layers} layers."
                    )
            effective_action_sees_future = bool(getattr(depth_group, "action_sees_future_video", False)) and (
                not drop_future_video_for_action
            )
            attn_mask = build_depth_group_attention_mask(
                self.vb,
                s_video_first=tokens_per_frame,
                s_video_future=max(s_video - tokens_per_frame, 0),
                s_3d=s_3d,
                s_action=s_action,
                video_tokens_per_frame=tokens_per_frame,
                device=device,
                aux_sees_action=bool(getattr(depth_group, "aux_sees_action", True)),
                action_sees_future_video=effective_action_sees_future,
                future_video_sees_aux=bool(getattr(depth_group, "future_video_sees_aux", True)),
            )
        else:
            attn_mask = self._build_attention_mask(
                s_video=s_video,
                s_action=s_action,
                video_tokens_per_frame=tokens_per_frame,
                device=device,
            )

        # Backbones may prepend prefix K/V tokens (keys without matching query
        # rows — e.g. Cosmos3's cached und text stream). ``_step_impl`` needs no
        # change: it splits the attention output by query lengths, and SDPA
        # handles the resulting rectangular mask.
        start_layer = int(getattr(depth_group, "aux_injection_start_layer", 0)) if depth_group is not None else 0
        early_attn_mask: Optional[Tensor] = None
        if start_layer > 0 and s_3d > 0:
            early_attn_mask = attn_mask.clone()
            # Hide unsupervised early-layer aux tokens from ActionDiT (P08)
            early_attn_mask[s_video + s_3d :, s_video : s_video + s_3d] = False
            early_attn_mask = widen_mask_for_prefix_kv(early_attn_mask, vstate)
        attn_mask = widen_mask_for_prefix_kv(attn_mask, vstate)

        for layer_id in range(self.num_layers):
            is_early = early_attn_mask is not None and layer_id < start_layer
            layer_mask = early_attn_mask if is_early else attn_mask
            layer_gate = None if is_early else (
                action_aux_gate_alphas[layer_id] if action_aux_gate_alphas is not None else None
            )
            layer_bridge = None if is_early else (
                aux_action_bridges.for_layer(layer_id) if aux_action_bridges is not None else None
            )
            vstate, astate = self.step(
                layer_id,
                vstate,
                astate,
                attn_mask=layer_mask,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                s_aux=s_3d,
                action_aux_gate_alpha=layer_gate,
                aux_action_bridge=layer_bridge,
                aux_bridge_scale=aux_bridge_scale,
            )
            if layer_id in readout_layers:
                # Post-block hidden states of the 3D slice, still on the graph.
                depth_group_collector[layer_id] = vstate.hidden_states[:, s_video:, :]
            if repa_readout_layers and repa_collector is not None and layer_id in repa_readout_layers:
                # Direct Video-Trunk REPA (v7): tap VideoDiT's own first-frame hidden states
                # (exact native spatial grid, zero extra aux tokens).
                repa_collector[layer_id] = vstate.hidden_states[:, :tokens_per_frame, :]
        return vstate, astate

    @torch.no_grad()
    def prefill_video_aux_kv(
        self,
        vstate: "BlockLoopState",
        *,
        depth_group: "DepthGroupSpec",
    ) -> AuxKVCache:
        """Run the 5B video+aux trunk ONCE and cache per-layer ``(K, V)`` for action steps (P07).

        Requires ``depth_group.aux_sees_action is False`` and 1-frame video ``vstate``
        so that ``[V_0 | Aux]`` has zero attention edges from ``Action``. Every action
        denoising step can then call :meth:`run_action_with_cached_kv` and obtain
        mathematically identical outputs while skipping the 5B video trunk completely.
        """
        if bool(getattr(depth_group, "aux_sees_action", True)):
            raise ValueError(
                "prefill_video_aux_kv requires depth_group.aux_sees_action=False "
                "(otherwise aux tokens depend on action_latents at every denoising step)."
            )
        tokens_per_frame = self._video_tokens_per_frame(vstate)
        s_video = int(vstate.grid_frames) * tokens_per_frame
        s_3d = int(depth_group.num_query_tokens)
        if vstate.hidden_states.shape[1] != s_video + s_3d:
            raise RuntimeError(
                f"prefill_video_aux_kv expected [video|aux]={s_video + s_3d} tokens, "
                f"got {vstate.hidden_states.shape[1]}."
            )
        device = vstate.hidden_states.device
        # Build the exact [video | aux] sub-mask (s_action=0) — identical to the top-left
        # (s_video+s_3d) x (s_video+s_3d) block of build_depth_group_attention_mask(aux_sees_action=False)!
        va_mask = build_depth_group_attention_mask(
            self.vb,
            s_video_first=tokens_per_frame,
            s_video_future=max(s_video - tokens_per_frame, 0),
            s_3d=s_3d,
            s_action=0,
            video_tokens_per_frame=tokens_per_frame,
            device=device,
            aux_sees_action=False,
        )
        va_mask = widen_mask_for_prefix_kv(va_mask, vstate)
        prefix_len = int(getattr(vstate, "prefix_kv_len", 0) or 0)
        readout_layers = frozenset(int(layer) for layer in depth_group.readout_layers)

        k_list: list[Tensor] = []
        v_list: list[Tensor] = []
        collector: dict[int, Tensor] = {}

        for layer_id in range(self.num_layers):
            q_v, k_v, v_v, vpost = self.vb.pre_attn_at_layer(layer_id, vstate)
            k_list.append(k_v.detach())
            v_list.append(v_v.detach())
            attn_v = self._mixed_attention(q_v, k_v, v_v, va_mask)
            vstate = self.vb.post_attn_at_layer(layer_id, vstate, attn_v.contiguous(), vpost)
            if layer_id in readout_layers:
                collector[layer_id] = vstate.hidden_states[:, s_video:, :].detach()

        return AuxKVCache(
            k_by_layer=tuple(k_list),
            v_by_layer=tuple(v_list),
            s_video_and_aux=s_video + s_3d,
            s_video_only=s_video,
            s_aux=s_3d,
            prefix_kv_len=prefix_len,
            depth_group_collector=collector,
            vstate_final=vstate,
            aux_injection_start_layer=int(getattr(depth_group, "aux_injection_start_layer", 0)),
        )

    @torch.no_grad()
    def run_action_with_cached_kv(
        self,
        astate: "ActionState",
        kv_cache: AuxKVCache,
        *,
        action_aux_gate_alphas: Optional[Tensor] = None,
    ) -> "ActionState":
        """Run ONLY ActionDiT across all layers attending to prefilled ``[V_0 | Aux]`` KV (P07)."""
        if len(kv_cache.k_by_layer) != self.num_layers:
            raise ValueError(
                f"AuxKVCache has {len(kv_cache.k_by_layer)} layers, expected {self.num_layers}."
            )
        aux_col_start = kv_cache.prefix_kv_len + kv_cache.s_video_only
        aux_col_end = aux_col_start + kv_cache.s_aux
        for layer_id in range(self.num_layers):
            q_a, k_a, v_a, apost = self.ab.pre_attn_at_layer(layer_id, astate)
            k_v = kv_cache.k_by_layer[layer_id]
            v_v = kv_cache.v_by_layer[layer_id]
            if k_v.dtype != q_a.dtype:
                k_v = k_v.to(dtype=q_a.dtype)
                v_v = v_v.to(dtype=q_a.dtype)
            # P07 Batched Best-of-K: zero-copy expand single-observation KV cache (B=1) to K action candidates!
            if k_v.shape[0] == 1 and q_a.shape[0] > 1:
                k_v = k_v.expand(q_a.shape[0], -1, -1)
                v_v = v_v.expand(q_a.shape[0], -1, -1)
            if kv_cache.s_aux > 0 and layer_id < kv_cache.aux_injection_start_layer:
                # P08 early layer: skip all cached aux keys for ActionDiT (exact match with early_attn_mask)
                k_base = torch.cat([k_v[:, :aux_col_start], k_a], dim=1)
                v_base = torch.cat([v_v[:, :aux_col_start], v_a], dim=1)
                attn_a = self._mixed_attention(q_a, k_base, v_base, attn_mask=None)
            elif action_aux_gate_alphas is not None and kv_cache.s_aux > 0:
                k_base = torch.cat([k_v[:, :aux_col_start], k_a], dim=1)
                v_base = torch.cat([v_v[:, :aux_col_start], v_a], dim=1)
                k_aux = k_v[:, aux_col_start:aux_col_end]
                v_aux = v_v[:, aux_col_start:aux_col_end]
                attn_a_base = self._mixed_attention(q_a, k_base, v_base, attn_mask=None)
                attn_a_aux = self._mixed_attention(q_a, k_aux, v_aux, attn_mask=None)
                gate = torch.tanh(action_aux_gate_alphas[layer_id]).to(dtype=attn_a_base.dtype, device=attn_a_base.device)
                attn_a = attn_a_base + gate * attn_a_aux
            else:
                k_cat = torch.cat([k_v, k_a], dim=1)
                v_cat = torch.cat([v_v, v_a], dim=1)
                attn_a = self._mixed_attention(q_a, k_cat, v_cat, attn_mask=None)
            astate = self.ab.post_attn_at_layer(layer_id, astate, attn_a.contiguous(), apost)
        return astate


__all__ = ["AuxKVCache", "DualSystemMoTDriver"]
