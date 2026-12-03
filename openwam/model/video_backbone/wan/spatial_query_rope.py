"""Wan-native 3D spatial-temporal RoPE coordinate & frequency math for aux query tokens (P02).

Pure-Python coordinate & head-dimension partitioning helpers live here (without
eagerly importing ``torch``) so local stdlib gates can verify exact alignment
with Wan2.2 DiT's ``precompute_freqs_cis_3d`` (``wan/models/dit.py:103-116``).

Why this matters
----------------
Wan2.2 video tokens on a ``(12, 10)`` conditioning latent grid use factorized
3D complex RoPE ``(f, h, w)`` where ``head_dim=128`` splits into
``(22, 21, 21)`` complex pairs. Previously, the 480 auxiliary query tokens
(representing a ``24x20`` spatial grid at future time) received 1D RoPE
``0..479``, putting them in a completely mismatched positional space.

``rope_mode="spatial_3d"`` maps each row-major query slot ``(row, col)`` to
continuous Wan 3D coordinates:

    f_pos = temporal_index                  (default 1.0, right after t=0)
    h_pos = (row + 0.5) * (v_h / g_h) - 0.5
    w_pos = (col + 0.5) * (v_w / g_w) - 0.5

so every 2x2 sub-block of query tokens sits centered directly over its parent
video latent patch in Wan2.2's pretrained 3D attention geometry.
"""

from __future__ import annotations

import cmath
import math

VALID_ROPE_MODES = ("1d", "spatial_3d")


def wan3d_complex_pair_splits(head_dim: int) -> tuple[int, int, int]:
    """Return ``(f_pairs, h_pairs, w_pairs)`` matching Wan2.2 ``precompute_freqs_cis_3d``.

    For Wan2.2 ``head_dim=128`` this returns ``(22, 21, 21)`` (sum = 64),
    matching ``dim - 2*(dim//3) = 44`` and ``dim//3 = 42`` bit-for-bit.
    Also safely handles small mock ``head_dim`` values in unit tests so
    ``f_pairs + h_pairs + w_pairs == head_dim // 2`` always holds.
    """
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}.")
    total_pairs = head_dim // 2
    h_pairs = (head_dim // 3) // 2
    w_pairs = (head_dim // 3) // 2
    f_pairs = total_pairs - h_pairs - w_pairs
    return (f_pairs, h_pairs, w_pairs)


def compute_spatial_3d_query_coords(
    grid_hw: tuple[int, int],
    video_grid_hw: tuple[int, int],
    *,
    temporal_index: float = 1.0,
) -> list[tuple[float, float, float]]:
    """Row-major ``(f, h, w)`` coordinates of every query slot in Wan video-grid units."""
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    vh, vw = int(video_grid_hw[0]), int(video_grid_hw[1])
    if gh <= 0 or gw <= 0 or vh <= 0 or vw <= 0:
        raise ValueError(f"grid_hw={grid_hw} and video_grid_hw={video_grid_hw} must be positive.")
    scale_h = float(vh) / float(gh)
    scale_w = float(vw) / float(gw)
    t_val = float(temporal_index)
    coords: list[tuple[float, float, float]] = []
    for row in range(gh):
        h_pos = (row + 0.5) * scale_h - 0.5
        for col in range(gw):
            w_pos = (col + 0.5) * scale_w - 0.5
            coords.append((t_val, h_pos, w_pos))
    return coords


def rope_inner_product_score(
    coord_a: tuple[float, float, float],
    coord_b: tuple[float, float, float],
    *,
    head_dim: int = 128,
    theta: float = 10000.0,
) -> float:
    """Real inner product of unit-vector RoPE embeddings at two 3D coordinates (pure Python).

    Measures spatial-temporal proximity induced by RoPE: identical spatial
    coordinates achieve maximal score; distant patches achieve strictly lower score.
    """
    f_pairs, h_pairs, w_pairs = wan3d_complex_pair_splits(head_dim)
    total = 0.0
    for pos_a, pos_b, n_pairs in (
        (coord_a[0], coord_b[0], f_pairs),
        (coord_a[1], coord_b[1], h_pairs),
        (coord_a[2], coord_b[2], w_pairs),
    ):
        if n_pairs <= 0:
            continue
        dim_axis = 2 * n_pairs
        delta = pos_a - pos_b
        for i in range(n_pairs):
            inv_freq = 1.0 / (theta ** ((2.0 * i) / dim_axis))
            total += cmath.exp(1j * delta * inv_freq).real
    return total / (head_dim / 2.0)


def build_3d_spatial_query_freqs_torch(
    freqs,
    grid_hw: tuple[int, int],
    video_grid_hw: tuple[int, int],
    *,
    temporal_index: float = 1.0,
    theta: float = 10000.0,
):
    """Build Wan-compatible 3D complex RoPE frequencies ``(gh*gw, 1, head_dim//2)``."""
    import torch

    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    vh, vw = int(video_grid_hw[0]), int(video_grid_hw[1])
    head_dim = int(freqs.shape[-1]) * 2
    f_pairs, h_pairs, w_pairs = wan3d_complex_pair_splits(head_dim)

    device = freqs.device
    rows = torch.arange(gh, dtype=torch.float64, device=device)
    cols = torch.arange(gw, dtype=torch.float64, device=device)
    h_pos_1d = (rows + 0.5) * (float(vh) / float(gh)) - 0.5
    w_pos_1d = (cols + 0.5) * (float(vw) / float(gw)) - 0.5

    grid_h_pos = h_pos_1d.repeat_interleave(gw)  # (N,)
    grid_w_pos = w_pos_1d.repeat(gh)             # (N,)
    grid_f_pos = torch.full_like(grid_h_pos, float(temporal_index))

    def _axis_cis(pos: torch.Tensor, n_pairs: int) -> torch.Tensor:
        if n_pairs <= 0:
            return torch.empty((pos.shape[0], 0), dtype=torch.complex128, device=device)
        dim_axis = 2 * n_pairs
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim_axis, 2, dtype=torch.float64, device=device) / dim_axis))
        angles = torch.outer(pos, inv_freq)
        return torch.polar(torch.ones_like(angles), angles)

    f_cis = _axis_cis(grid_f_pos, f_pairs)
    h_cis = _axis_cis(grid_h_pos, h_pairs)
    w_cis = _axis_cis(grid_w_pos, w_pairs)
    combined = torch.cat([f_cis, h_cis, w_cis], dim=-1).view(gh * gw, 1, -1)
    return combined.to(dtype=freqs.dtype)


__all__ = [
    "VALID_ROPE_MODES",
    "build_3d_spatial_query_freqs_torch",
    "compute_spatial_3d_query_coords",
    "rope_inner_product_score",
    "wan3d_complex_pair_splits",
]
