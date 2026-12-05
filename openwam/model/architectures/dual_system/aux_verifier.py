"""Test-Time Representation-Guided Action Verifier (Proposal P04).

Zero-extra-training Best-of-K action chunk scoring using the auxiliary readout
heads already trained inside ``LV0``, ``Flow0``, ``LV1``, and ``GeMo-WAM``.

Two complementary physics-consistency signals (both work in pure Python/math
for local stdlib testing and in vectorized PyTorch for GPU inference):
1. **Cross-Layer Self-Consistency**: Adjacent / all-pairs cosine agreement
   across readout depths (e.g. DiT layers ``[14, 19, 24, 29]``). Action chunks
   that lie on the physical manifold yield concordant geometry/motion forecasts
   across depth, whereas hallucinated chunks produce noisy/divergent readouts.
2. **Action–Flow Kinematic Coherence**: Checks whether the net end-effector
   motion magnitude of a candidate action chunk aligns monotonically with the
   predicted scene/wrist motion magnitude from the flow readout head (penalizing
   "frozen scene while arm teleports" or "moving scene while arm stalls").
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class VerifierScore:
    candidate_index: int
    cross_layer_consistency: float
    kinematic_coherence: float
    total_score: float


def _cosine_1d(u: Sequence[float], v: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(u, v))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu <= 1e-12 or nv <= 1e-12:
        return 0.0
    return dot / (nu * nv)


def score_cross_layer_consistency_pure(preds_per_layer: Sequence[Sequence[Sequence[float]]]) -> list[float]:
    """Compute per-candidate cross-layer cosine consistency from nested lists.

    Args:
        preds_per_layer: ``L`` layers, each shaped ``(K, N*D)`` (or flattened ``(K, F)``
            feature vectors per candidate ``k in 0..K-1``).

    Returns:
        List of ``K`` consistency scores in ``[-1, 1]`` (higher = more consistent).
    """
    num_layers = len(preds_per_layer)
    if num_layers < 2:
        k = len(preds_per_layer[0]) if num_layers == 1 else 0
        return [1.0] * k
    k_count = len(preds_per_layer[0])
    scores: list[float] = []
    for k in range(k_count):
        pair_vals: list[float] = []
        for i in range(num_layers):
            for j in range(i + 1, num_layers):
                pair_vals.append(_cosine_1d(preds_per_layer[i][k], preds_per_layer[j][k]))
        scores.append(sum(pair_vals) / max(len(pair_vals), 1))
    return scores


def score_cross_layer_consistency_torch(preds_per_layer: Sequence[Any]):
    """Vectorized PyTorch cross-layer cosine agreement over ``L`` tensors of shape ``(K, N, D)``."""
    import torch
    import torch.nn.functional as F

    if len(preds_per_layer) < 2:
        k = preds_per_layer[0].shape[0] if preds_per_layer else 0
        dev = preds_per_layer[0].device if preds_per_layer else torch.device("cpu")
        return torch.ones(k, device=dev, dtype=torch.float32)

    # Layer-normalize each readout along feature dim D, then compute slot-averaged cosine across layers
    normed = [F.normalize(p.detach().float(), dim=-1) for p in preds_per_layer]
    pair_scores = []
    num_layers = len(normed)
    for i in range(num_layers):
        for j in range(i + 1, num_layers):
            cos_kn = (normed[i] * normed[j]).sum(dim=-1)  # (K, N)
            pair_scores.append(cos_kn.mean(dim=-1))        # (K,)
    return torch.stack(pair_scores, dim=0).mean(dim=0)     # (K,)


def score_kinematic_coherence_pure(
    action_displacement_norms: Sequence[float],
    predicted_flow_magnitudes: Sequence[float],
    *,
    eps: float = 1e-6,
) -> list[float]:
    """Score agreement between candidate action displacement and predicted flow magnitude.

    Normalized ratio stability score in ``(0, 1]``:
    ``exp(-|log((flow_k + eps) / (act_k + eps)) - median_log_ratio|)``
    so candidates whose predicted scene motion is wildly inconsistent with their
    own commanded arm motion are down-ranked cleanly without needing camera extrinsics.
    """
    if len(action_displacement_norms) != len(predicted_flow_magnitudes):
        raise ValueError("action_displacement_norms and predicted_flow_magnitudes must have equal length.")
    k = len(action_displacement_norms)
    if k == 0:
        return []
    log_ratios = [
        math.log((max(float(f), 0.0) + eps) / (max(float(a), 0.0) + eps))
        for a, f in zip(action_displacement_norms, predicted_flow_magnitudes)
    ]
    sorted_lr = sorted(log_ratios)
    mid = k // 2
    med = sorted_lr[mid] if k % 2 == 1 else 0.5 * (sorted_lr[mid - 1] + sorted_lr[mid])
    return [math.exp(-abs(lr - med)) for lr in log_ratios]


def select_best_of_k(
    cross_layer_scores: Sequence[float],
    kinematic_scores: Sequence[float] | None = None,
    *,
    w_consistency: float = 0.7,
    w_kinematic: float = 0.3,
) -> tuple[int, list[VerifierScore]]:
    """Combine consistency & kinematic scores and return ``(best_idx, all_scores)``."""
    k = len(cross_layer_scores)
    if k == 0:
        raise ValueError("Need at least one candidate to score.")
    if kinematic_scores is None:
        kin = [0.0] * k
        wk = 0.0
        wc = 1.0
    else:
        if len(kinematic_scores) != k:
            raise ValueError("kinematic_scores length must match cross_layer_scores.")
        kin = list(kinematic_scores)
        wc, wk = float(w_consistency), float(w_kinematic)

    scored = [
        VerifierScore(
            candidate_index=i,
            cross_layer_consistency=float(cross_layer_scores[i]),
            kinematic_coherence=float(kin[i]),
            total_score=wc * float(cross_layer_scores[i]) + wk * float(kin[i]),
        )
        for i in range(k)
    ]
    best = max(scored, key=lambda s: s.total_score)
    return best.candidate_index, scored


def score_action_medoid_consistency_pure(candidates: Sequence[Sequence[float]]) -> list[float]:
    """Score K candidate action vectors by proximity to the consensus medoid (pure Python).

    Ideal for P07 Batched Best-of-K (where [V_0|Aux] is prefilled once and K action
    trajectories are denoised in parallel): outlier hallucination trajectories sit
    far from the cluster mode and receive low scores ``exp(-d_i / median_d)``.
    """
    k = len(candidates)
    if k == 0:
        return []
    if k == 1:
        return [1.0]
    vecs = [[float(v) for v in c] for c in candidates]
    robust_dists: list[float] = []
    for i in range(k):
        dists_i = sorted(
            math.sqrt(sum((a - b) ** 2 for a, b in zip(vecs[i], vecs[j])))
            for j in range(k)
            if i != j
        )
        # Median distance to peers is robust to outlier hallucinations (unlike mean distance!)
        mid_idx = (len(dists_i) - 1) // 2
        robust_dists.append(dists_i[mid_idx])
    ordered = sorted(robust_dists)
    med = ordered[k // 2]
    scale = max(med, 1e-6)
    return [math.exp(-d / scale) for d in robust_dists]


def compute_best_of_k_trunk_budgets(
    *,
    num_candidates: int = 4,
    tokens_per_frame: int = 120,
    num_video_frames: int = 9,
    aux_tokens: int = 480,
    denoise_steps: int = 10,
) -> dict[str, dict[str, float]]:
    """Compare 5B Wan2.2 trunk token-forwards for Best-of-K sampling vs P07 Batched KV-Prefill."""
    k = int(num_candidates)
    b0_bestofk_trunk = k * denoise_steps * (tokens_per_frame * num_video_frames)
    gemo_serial_trunk = k * denoise_steps * (tokens_per_frame + aux_tokens)
    # P07 Batched Best-of-K: 1 prefill pass over [V_0 | Aux], zero-copy expanded across all K candidates!
    p07_batched_trunk = tokens_per_frame + aux_tokens
    return {
        "B0_BestOfK": {
            "num_candidates": k,
            "trunk_tokens_total": b0_bestofk_trunk,
            "trunk_reduction_vs_b0": 1.0,
        },
        "GeMo_FastInfer_Serial_BestOfK": {
            "num_candidates": k,
            "trunk_tokens_total": gemo_serial_trunk,
            "trunk_reduction_vs_b0": round(b0_bestofk_trunk / gemo_serial_trunk, 2),
        },
        "GeMo_P07_Batched_KVPrefill_BestOfK": {
            "num_candidates": k,
            "trunk_tokens_total": p07_batched_trunk,
            "trunk_reduction_vs_b0": round(b0_bestofk_trunk / p07_batched_trunk, 2),
        },
    }


__all__ = [
    "VerifierScore",
    "compute_best_of_k_trunk_budgets",
    "score_action_medoid_consistency_pure",
    "score_cross_layer_consistency_pure",
    "score_cross_layer_consistency_torch",
    "score_kinematic_coherence_pure",
    "select_best_of_k",
]
