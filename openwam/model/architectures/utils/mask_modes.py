"""Cross-modal attention mask modes: visibility between video and action.

All four modes share two invariants: the v<->v sub-block is controlled
separately by ``video_attention_mask_mode``, and a<->a is always mutually
visible. The modes only decide whether (and how far) video and action can
see each other:

- ``mutual``             video sees action; action sees all of video
- ``action_sees_video``  video does not see action; action sees all of video
- ``video_sees_action``  video sees action; action sees only the first video frame
- ``isolated``           video does not see action; action sees only the first video frame (FastWAM-style)

In the two modes where video sees action, the first video frame (the clean
conditioning frame) does not attend to action.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

MUTUAL = "mutual"
ACTION_SEES_VIDEO = "action_sees_video"
VIDEO_SEES_ACTION = "video_sees_action"
ISOLATED = "isolated"
VALID_ATTENTION_MASK_MODES = (MUTUAL, ACTION_SEES_VIDEO, VIDEO_SEES_ACTION, ISOLATED)


def validate_attention_mask_mode(mode: str) -> str:
    if mode not in VALID_ATTENTION_MASK_MODES:
        raise ValueError(f"unknown attention_mask_mode '{mode}'. Choose from: {VALID_ATTENTION_MASK_MODES}.")
    return mode


def set_video_attention_mask_mode(video_backbone, mode: Optional[str]) -> None:
    """Best-effort override of the video v<->v mask sub-mode."""
    if mode is None:
        return
    try:
        video_backbone.video_attention_mask_mode = mode
    except AttributeError:
        # Custom test doubles may expose the minimal surface only;
        # production WanVideoBackbone supports this property.
        fallback = getattr(video_backbone, "video_attention_mask_mode", "<unavailable>")
        logger.warning(
            "video_attention_mask_mode='%s' supplied but %s does not expose a settable property; falling back to %s.",
            mode,
            type(video_backbone).__name__,
            fallback,
        )


def fill_cross_modal_va_blocks(
    mask: torch.Tensor,
    *,
    v_start: int,
    v_end: int,
    a_start: int,
    a_end: int,
    mode: str,
    video_tokens_per_frame: int,
) -> None:
    """Fill the v->a and a->v blocks in place.

    Both directions are assigned explicitly (nothing relies on the initial
    fill), so masks starting from zeros and from ones are equally correct.
    """
    s_video = v_end - v_start
    ff = min(video_tokens_per_frame, s_video)  # tokens in the first frame

    # a->v: does action see video?
    if mode in (ACTION_SEES_VIDEO, MUTUAL):
        mask[a_start:a_end, v_start:v_end] = True
    else:  # VIDEO_SEES_ACTION, ISOLATED: first frame only
        mask[a_start:a_end, v_start:v_end] = False
        mask[a_start:a_end, v_start : v_start + ff] = True

    # v->a: does video see action?
    if mode in (MUTUAL, VIDEO_SEES_ACTION):
        mask[v_start:v_end, a_start:a_end] = True
        mask[v_start : v_start + ff, a_start:a_end] = False  # except the first-frame rows
    else:  # ACTION_SEES_VIDEO, ISOLATED
        mask[v_start:v_end, a_start:a_end] = False


def build_cross_modal_attention_mask(
    video_backbone,
    *,
    s_video: int,
    s_action: int,
    video_tokens_per_frame: int,
    mode: str,
    device: torch.device,
    n_readonly_tail: int = 0,
) -> torch.Tensor:
    """Build the ``[video, action, tail]`` bool attention mask (True = visible).

    - v<->v: ``video_backbone.build_video_to_video_mask`` (driven by
      ``video_attention_mask_mode``)
    - a<->a: True
    - v<->a: per ``mode`` (see :func:`fill_cross_modal_va_blocks`)
    - read-only ``tail`` (tri-system understanding tokens / single-system state
      tokens, structurally the same): video and action see the tail; the tail
      sees only itself and never video/action.
    """
    validate_attention_mask_mode(mode)
    total = s_video + s_action + int(n_readonly_tail)
    mask = torch.zeros((total, total), dtype=torch.bool, device=device)

    mask[:s_video, :s_video] = video_backbone.build_video_to_video_mask(
        video_seq_len=s_video,
        video_tokens_per_frame=video_tokens_per_frame,
        device=device,
    )
    a_start, a_end = s_video, s_video + s_action
    mask[a_start:a_end, a_start:a_end] = True
    fill_cross_modal_va_blocks(
        mask,
        v_start=0,
        v_end=s_video,
        a_start=a_start,
        a_end=a_end,
        mode=mode,
        video_tokens_per_frame=video_tokens_per_frame,
    )

    if n_readonly_tail:
        tail_start = a_end
        mask[:tail_start, tail_start:] = True  # video + action see the tail
        mask[tail_start:, tail_start:] = True  # the tail sees only itself
    return mask


def widen_mask_for_prefix_kv(mask, state):
    """Prepend prefix-K/V key columns to a query×key mask.

    Some backbones return per-layer keys/values that carry a leading block with
    no matching query rows — Cosmos3's cached und (text) stream, declared via
    ``BlockLoopState.prefix_kv_len`` / ``prefix_kv_mask``. Every query row may
    attend that prefix (the video stream reads its own text natively; action
    rows reading text mirrors the cross-attention context the other variants
    provide), gated per sample by ``prefix_kv_mask`` when padding is present.

    Returns ``mask`` unchanged when the state declares no prefix, so callers can
    apply this unconditionally and backbones without a prefix stay byte-identical.

    Rank is preserved: a 2-D ``(S_q, S_k)`` mask widens to 2-D and a 4-D
    ``(B, 1, S_q, S_k)`` mask to 4-D. The batch axis is only introduced when a
    per-sample gate is actually present — ``prefix_kv_mask is None`` means every
    prefix key is real (every B=1 case, and any uniform-length batch), which
    keeps the cheap batch-shared 2-D mask instead of materializing B copies.
    Backbones must signal "no padding" with ``None`` rather than an all-True
    tensor: testing the tensor here would force a device sync and, inside the
    compiled MoT region, a dynamo graph break.
    """
    prefix = int(getattr(state, "prefix_kv_len", 0) or 0)
    if prefix <= 0:
        return mask
    rows = mask.shape[-2]
    prefix_mask = getattr(state, "prefix_kv_mask", None)
    if prefix_mask is None:
        pad_shape = (*mask.shape[:-1], prefix)
        pad = torch.ones(pad_shape, dtype=torch.bool, device=mask.device)
        return torch.cat([pad, mask], dim=-1)
    bsz = prefix_mask.shape[0]
    pad = prefix_mask.view(bsz, 1, 1, prefix).expand(bsz, 1, rows, prefix)
    base = mask if mask.dim() == 4 else mask.view(1, 1, rows, mask.shape[-1]).expand(bsz, 1, rows, mask.shape[-1])
    return torch.cat([pad, base], dim=-1)


def build_depth_group_attention_mask(
    video_backbone,
    *,
    s_video_first: int,
    s_video_future: int,
    s_3d: int,
    s_action: int,
    video_tokens_per_frame: int,
    device: torch.device,
    aux_sees_action: bool = True,
    action_sees_future_video: bool = False,
    future_video_sees_aux: bool = True,
) -> torch.Tensor:
    """Build the depth-group joint mask over ``[video | 3D | action]``.

    The depth-group arm splits the video stream into a conditioning first frame
    and (optionally) the future frames, and inserts a block of 3D query tokens
    between video and action. Visibility (rows = query, cols = key, ``True`` =
    attend):

    ============  ==========================  ==============  =========
    query \\ key  video first                 video future   3D / action
    ============  ==========================  ==============  =========
    video first   itself                      no             no
    video future  all video                   itself (+3D)   no
    3D            video first                 no             itself + action
    action        video first                 no             3D + itself
    ============  ==========================  ==============  =========

    The 3D block is bidirectional with itself and mutually visible with the
    action block; it does not see the video future (the future is what the 3D
    tokens are meant to anticipate) and the video future does not see the 3D
    tokens unless ``s_video_future`` is non-zero (the control arm).

    Args:
        video_backbone: The video backbone, used for its ``v<->v`` sub-mask.
        s_video_first: Token count of the conditioning first frame.
        s_video_future: Token count of the future video frames (0 in the
            depth-group arm).
        s_3d: Token count of the 3D query block.
        s_action: Token count of the action tokens.
        video_tokens_per_frame: Tokens per video frame (for the v<->v sub-mask).
        device: Target device.

    Returns:
        ``(s_video_first + s_video_future + s_3d + s_action)`` square bool mask.
    """
    counts = {
        "s_video_first": int(s_video_first),
        "s_video_future": int(s_video_future),
        "s_3d": int(s_3d),
        "s_action": int(s_action),
    }
    for name, value in counts.items():
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}.")
    if counts["s_video_first"] == 0:
        raise ValueError("s_video_first must be positive: the depth-group arm always conditions on a first frame.")
    if counts["s_video_future"] > 0 and counts["s_video_first"] % max(video_tokens_per_frame, 1) != 0:
        raise ValueError(
            f"s_video_first ({counts['s_video_first']}) must be a whole number of frames "
            f"(video_tokens_per_frame={video_tokens_per_frame})."
        )

    first = counts["s_video_first"]
    future = counts["s_video_future"]
    n_3d = counts["s_3d"]
    n_action = counts["s_action"]

    s_video = first + future
    total = s_video + n_3d + n_action
    mask = torch.zeros((total, total), dtype=torch.bool, device=device)

    # --- video <-> video ---
    # The first frame is the clean conditioning frame; the future frames (when
    # present) follow the backbone's own v<->v rule over the whole video span.
    mask[:s_video, :s_video] = video_backbone.build_video_to_video_mask(
        video_seq_len=s_video,
        video_tokens_per_frame=video_tokens_per_frame,
        device=device,
    )

    d_start = s_video
    d_end = d_start + n_3d
    a_start = d_end
    a_end = a_start + n_action

    # --- 3D / aux block ---
    mask[d_start:d_end, :first] = True          # aux sees the conditioning frame
    mask[d_start:d_end, d_start:d_end] = True    # aux is mutually visible with itself
    # P07 causal switch: when aux_sees_action=False, the aux stream depends strictly
    # on (V_0, text, proprio) — eliminating training-time action-shortcut leakage AND
    # enabling exact 1-pass [V_0 | Aux] KV prefill caching across all denoising steps.
    if aux_sees_action:
        mask[d_start:d_end, a_start:a_end] = True    # legacy default: aux sees action tokens

    # --- action block ---
    mask[a_start:a_end, :first] = True          # action sees the conditioning frame
    if action_sees_future_video and future > 0:
        # Mutual-GeMo warm-start preservation: keep B0's mutual Action<->FutureVideo
        # visibility intact so ActionDiT never loses future video dynamics at Step 0.
        mask[a_start:a_end, first:s_video] = True
    mask[a_start:a_end, d_start:d_end] = True    # action sees the 3D tokens
    mask[a_start:a_end, a_start:a_end] = True    # action is mutually visible with itself

    # --- future video frames ---
    if future > 0:
        # Future frames optionally attend the 3D block (the control arm mirrors WSA's
        # "subgoal 2D -> subgoal 3D" edge). Setting future_video_sees_aux=False together
        # with action_sees_future_video=True + Flamingo action_aux_residual_gate=True
        # guarantees EXACT 0.000000 Step-0 identity for BOTH video & action streams
        # when warm-starting from B0!
        if future_video_sees_aux:
            mask[first:s_video, d_start:d_end] = True
        if action_sees_future_video:
            mask[first:s_video, a_start:a_end] = True

    return mask


__all__ = [
    "MUTUAL",
    "ACTION_SEES_VIDEO",
    "VIDEO_SEES_ACTION",
    "ISOLATED",
    "VALID_ATTENTION_MASK_MODES",
    "validate_attention_mask_mode",
    "set_video_attention_mask_mode",
    "fill_cross_modal_va_blocks",
    "build_cross_modal_attention_mask",
    "build_depth_group_attention_mask",
    "widen_mask_for_prefix_kv",
]
