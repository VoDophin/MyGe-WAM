"""Unit tests for Proposal P01 causal probing module & CLI helpers."""

from __future__ import annotations

from openwam.model.architectures.dual_system.aux_probe import (
    AuxInterventionContext,
    AuxInterventionSpec,
    LayerAttentionRecord,
    build_lcanvas_view_slot_mask,
    compute_action_divergence,
    normalized_head_entropy,
    summarize_probe_report,
)
from scripts.probe_aux_reliance import parse_mode_spec


def test_lcanvas_view_masks_partition_480_slots_exactly() -> None:
    head = build_lcanvas_view_slot_mask((24, 20), "head")
    left = build_lcanvas_view_slot_mask((24, 20), "left")
    right = build_lcanvas_view_slot_mask((24, 20), "right")

    assert len(head) == len(left) == len(right) == 480
    assert sum(head) == 320  # rows 0..15, all 20 cols
    assert sum(left) == 80   # rows 16..23, cols 0..9
    assert sum(right) == 80  # rows 16..23, cols 10..19

    # Every single slot belongs to exactly one view (disjoint partition).
    for k in range(480):
        assert (int(head[k]) + int(left[k]) + int(right[k])) == 1

    # Boundary checks: row 15 col 19 is head; row 16 col 0 is left; row 16 col 10 is right.
    assert head[15 * 20 + 19] is True
    assert left[16 * 20 + 0] is True
    assert right[16 * 20 + 10] is True


def test_action_divergence_and_semantic_groups() -> None:
    clean = [[1.0] * 20 for _ in range(4)]
    # Perturb only left_xyz (dims 0..2) by +2.0
    perturbed = [[(3.0 if d < 3 else 1.0) for d in range(20)] for _ in range(4)]

    same = compute_action_divergence(clean, clean)
    assert same["l2_total"] == 0.0
    assert abs(same["cosine_similarity"] - 1.0) < 1e-12

    div = compute_action_divergence(clean, perturbed)
    assert abs(div["per_group_rmse"]["left_xyz"] - 2.0) < 1e-12
    assert div["per_group_rmse"]["right_xyz"] == 0.0
    assert div["per_group_rmse"]["left_gripper"] == 0.0
    assert div["max_abs"] == 2.0


def test_head_entropy_bounds() -> None:
    # Single specialized head -> entropy 0.0
    assert normalized_head_entropy([1.0, 0.0, 0.0, 0.0]) == 0.0
    # Uniform heads -> entropy 1.0
    assert abs(normalized_head_entropy([0.25, 0.25, 0.25, 0.25]) - 1.0) < 1e-12


def test_parse_mode_spec_and_markdown_summary() -> None:
    s1 = parse_mode_spec("view_zero:head", seed=7)
    assert s1 == AuxInterventionSpec(mode="view_zero", target_view="head", seed=7)
    assert s1.label == "view_zero:head"

    records = [
        LayerAttentionRecord(0, 0.4, 0.0, 0.35, 0.25, [0.7, 0.0], 0.0),
        LayerAttentionRecord(1, 0.3, 0.0, 0.45, 0.25, [0.45, 0.45], 1.0),
    ]
    div = {"zero": compute_action_divergence([[1.0] * 20], [[2.0] * 20])}
    md = summarize_probe_report(records, div, arm_name="LV0")
    assert "Causal Auxiliary-Representation Probe Report (`LV0`)" in md
    assert "peak layer `1`" in md
    assert "`zero`" in md


def test_torch_intervention_and_attention_recorder_if_available() -> None:
    try:
        import pytest  # noqa: F401
        import torch
    except ImportError:
        return

    from openwam.model.architectures.dual_system.aux_probe import (
        AuxAttentionRecorder,
        apply_aux_token_intervention,
    )

    tokens = torch.arange(480 * 4, dtype=torch.float32).view(1, 480, 4)
    z = apply_aux_token_intervention(tokens, AuxInterventionSpec(mode="zero"))
    assert torch.equal(z, torch.zeros_like(tokens))

    sh = apply_aux_token_intervention(tokens, AuxInterventionSpec(mode="shuffle", seed=123))
    assert not torch.equal(sh, tokens)
    assert torch.allclose(sh.sum(dim=1), tokens.sum(dim=1))

    vh = apply_aux_token_intervention(tokens, AuxInterventionSpec(mode="view_zero", target_view="head"))
    assert float(vh[:, :320, :].abs().sum()) == 0.0
    assert torch.equal(vh[:, 320:, :], tokens[:, 320:, :])

    # Dummy arch context restoration check
    class _FakeStream:
        def build_tokens(self, b):
            return tokens.expand(b, -1, -1)

    class _FakeArch:
        depth_group_stream = _FakeStream()

    arch = _FakeArch()
    with AuxInterventionContext(arch, AuxInterventionSpec(mode="zero")):
        out = arch.depth_group_stream.build_tokens(1)
        assert float(out.abs().sum()) == 0.0
    assert torch.equal(arch.depth_group_stream.build_tokens(1), tokens)

    # Dummy driver attention mass check
    class _FakeDriver:
        num_heads = 2

        def _mixed_attention(self, q_cat, k_cat, v_cat, attn_mask):
            return v_cat

    driver = _FakeDriver()
    # s_vf=2, s_vfut=0, s_aux=4, s_act=2 -> total 8
    q = torch.randn(1, 8, 8)
    k = torch.randn(1, 8, 8)
    v = torch.randn(1, 8, 8)
    mask = torch.ones(8, 8, dtype=torch.bool)
    rec = AuxAttentionRecorder(driver, s_video_first=2, s_video_future=0, s_aux=4, s_action=2)
    with rec:
        driver._mixed_attention(q, k, v, mask)
    assert len(rec.records) == 1
    r0 = rec.records[0]
    total_mass = r0.action_to_video_first + r0.action_to_aux + r0.action_to_action
    assert abs(total_mass - 1.0) < 1e-5
