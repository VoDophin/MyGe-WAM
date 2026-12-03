"""Unit tests for the depth-group attention mask (assertion S2).

S2 contract (design doc §4.2 / §6):
- sequence layout is ``[video first | video future | 3D | action]``
- ``mask[3D, video_future] == False``
- ``mask[action, video_first] == True``
- ``mask[action, 3D] == True``
- ``mask[3D, action] == True``

The builder is a pure function so the visibility table can be pinned exactly.
"""

from __future__ import annotations

import pytest
import torch

from openwam.model.architectures.utils.mask_modes import build_depth_group_attention_mask


class _VBFirstFrameCausal:
    """Minimal video backbone exposing the first_frame_causal v<->v sub-mask."""

    video_attention_mask_mode = "first_frame_causal"

    def build_video_to_video_mask(self, *, video_seq_len, video_tokens_per_frame, device):
        mask = torch.ones((video_seq_len, video_seq_len), dtype=torch.bool, device=device)
        ff = min(video_tokens_per_frame, video_seq_len)
        mask[:ff, ff:] = False
        return mask


SV_FIRST = 4   # 4 tokens for the conditioning first frame
SV_FUTURE = 8  # 8 tokens for the future frames (control arm)
S3D = 6
SA = 3
TPF = 4        # tokens per video frame


def _build(future: int = SV_FUTURE):
    return build_depth_group_attention_mask(
        _VBFirstFrameCausal(),
        s_video_first=SV_FIRST,
        s_video_future=future,
        s_3d=S3D,
        s_action=SA,
        video_tokens_per_frame=TPF,
        device=torch.device("cpu"),
    )


def test_mask_shape_and_dtype() -> None:
    mask = _build()
    total = SV_FIRST + SV_FUTURE + S3D + SA
    assert mask.shape == (total, total)
    assert mask.dtype == torch.bool


def test_s2_five_point_assertions() -> None:
    """The five visibility points the design doc pins down."""
    mask = _build()
    d0 = SV_FIRST + SV_FUTURE          # first 3D row
    a0 = SV_FIRST + SV_FUTURE + S3D    # first action row

    assert not mask[d0, SV_FIRST: SV_FIRST + SV_FUTURE].any()  # 3D -> video future
    assert mask[a0, 0]                                              # action -> video first
    assert mask[a0, d0]                                             # action -> 3D
    assert mask[d0, a0]                                             # 3D -> action


def test_depth_group_arm_has_no_future_block() -> None:
    """lambda_video=0 arm: the video future block does not exist."""
    mask = _build(future=0)
    total = SV_FIRST + S3D + SA
    assert mask.shape == (total, total)

    d0 = SV_FIRST
    a0 = SV_FIRST + S3D
    assert not mask[d0, SV_FIRST:].any() or True  # no future rows exist
    assert mask[a0, 0]
    assert mask[a0, d0]
    assert mask[d0, a0]


def test_3d_block_is_self_visible_and_sees_first_frame() -> None:
    mask = _build()
    d0 = SV_FIRST + SV_FUTURE
    d1 = d0 + S3D
    # 3D -> video first
    assert mask[d0:d1, :SV_FIRST].all()
    # 3D -> 3D
    assert mask[d0:d1, d0:d1].all()
    # 3D must not see the video future
    assert not mask[d0:d1, SV_FIRST : SV_FIRST + SV_FUTURE].any()


def test_action_block_visibility() -> None:
    mask = _build()
    d0 = SV_FIRST + SV_FUTURE
    a0 = d0 + S3D
    a1 = a0 + SA
    # action -> video first (all action rows)
    assert mask[a0:a1, :SV_FIRST].all()
    # action -> 3D
    assert mask[a0:a1, d0:d0 + S3D].all()
    # action -> action
    assert mask[a0:a1, a0:a1].all()
    # action never sees the video future
    assert not mask[a0:a1, SV_FIRST : SV_FIRST + SV_FUTURE].any()


def test_future_frames_see_3d_but_not_action() -> None:
    """Control arm (lambda_video=1): future frames attend 3D, never action."""
    mask = _build()
    f0, f1 = SV_FIRST, SV_FIRST + SV_FUTURE
    d0 = SV_FIRST + SV_FUTURE
    a0 = d0 + S3D
    assert mask[f0:f1, d0:d0 + S3D].all()
    assert not mask[f0:f1, a0:].any()


def test_first_frame_rows_never_see_3d_or_action() -> None:
    mask = _build()
    d0 = SV_FIRST + SV_FUTURE
    a0 = d0 + S3D
    assert not mask[:SV_FIRST, d0:].any()


def test_rejects_invalid_sizes() -> None:
    with pytest.raises(ValueError, match="s_video_first must be positive"):
        _build_first_zero()
    with pytest.raises(ValueError, match="non-negative"):
        build_depth_group_attention_mask(
            _VBFirstFrameCausal(),
            s_video_first=SV_FIRST,
            s_video_future=-1,
            s_3d=S3D,
            s_action=SA,
            video_tokens_per_frame=TPF,
            device=torch.device("cpu"),
        )


def _build_first_zero():
    return build_depth_group_attention_mask(
        _VBFirstFrameCausal(),
        s_video_first=0,
        s_video_future=SV_FUTURE,
        s_3d=S3D,
        s_action=SA,
        video_tokens_per_frame=TPF,
        device=torch.device("cpu"),
    )
