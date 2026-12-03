"""Unit tests for Proposal P04 test-time representation-guided action verifier."""

from __future__ import annotations

from openwam.model.architectures.dual_system.aux_verifier import (
    score_cross_layer_consistency_pure,
    score_kinematic_coherence_pure,
    select_best_of_k,
)


def test_cross_layer_consistency_ranks_coherent_candidate_first() -> None:
    # Candidate 0: identical across 3 readout layers -> consistency 1.0
    # Candidate 1: contradictory / orthogonal across layers -> consistency ~0.0
    # Candidate 2: sign-flipped across layers -> negative consistency
    layer0 = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    layer1 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    layer2 = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    scores = score_cross_layer_consistency_pure([layer0, layer1, layer2])
    assert abs(scores[0] - 1.0) < 1e-12
    assert abs(scores[1] - 0.0) < 1e-12
    assert scores[0] > scores[1] > scores[2]


def test_kinematic_coherence_penalizes_outlier_hallucination() -> None:
    # 3 normal candidates have flow/action ~ 1.0; candidate 2 has 100x mismatch!
    acts = [1.0, 2.0, 2.0, 1.5]
    flows = [1.0, 2.1, 0.02, 1.4]
    k_scores = score_kinematic_coherence_pure(acts, flows)
    assert k_scores[2] < 0.05
    assert min(k_scores[0], k_scores[1], k_scores[3]) > 0.85

    best_idx, all_scores = select_best_of_k([0.8, 0.9, 0.92, 0.85], k_scores, w_consistency=0.7, w_kinematic=0.3)
    # Candidate 2 had slightly higher cross-layer score (0.92) but failed kinematic coherence!
    assert best_idx == 1
    assert len(all_scores) == 4


def test_torch_cross_layer_consistency_if_available() -> None:
    try:
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.aux_verifier import score_cross_layer_consistency_torch

    base = torch.randn(1, 480, 16)
    l0 = torch.cat([base, torch.randn(1, 480, 16)], dim=0)
    l1 = torch.cat([base, torch.randn(1, 480, 16)], dim=0)
    l2 = torch.cat([base, torch.randn(1, 480, 16)], dim=0)
    sc = score_cross_layer_consistency_torch([l0, l1, l2])
    assert sc.shape == (2,)
    assert float(sc[0]) > 0.999
    assert float(sc[0]) > float(sc[1]) + 0.5
