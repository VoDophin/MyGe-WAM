"""Causal representation probing & test-time aux-token intervention (Proposal P01).

Answers two mechanistic questions without retraining or modifying saved weights:
1. **Attention Reliance (HeadLight-style)**: How much attention mass does
   ActionDiT allocate to the 480 auxiliary representation tokens vs. first-frame
   video vs. action-self across layers and heads?
2. **Causal Intervention**: When we zero out, spatially shuffle, or mask a single
   camera view (`head` / `left` / `right`) of the 480 aux tokens at test time,
   how strongly do predicted actions diverge (overall and per EEF group:
   xyz / rot6d / gripper)?

Design invariant (R1): Both :class:`AuxAttentionRecorder` and
:class:`AuxInterventionContext` operate strictly as temporary context managers
that restore the original methods on exit. They add zero parameters and zero
overhead to normal training or deployment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


# Standard RoboTwin 2.0 3-camera L-canvas partition on (24, 20) grid (384x320 / 16):
# - head  : rows [0, 16), cols [0, 20)  -> 320 slots (256x320 top band)
# - left  : rows [16, 24), cols [0, 10) ->  80 slots (128x160 bottom-left)
# - right : rows [16, 24), cols [10, 20)->  80 slots (128x160 bottom-right)
DEFAULT_LCANVAS_GRID_HW: tuple[int, int] = (24, 20)
DEFAULT_HEAD_ROWS_FRAC: float = 2.0 / 3.0

# RoboTwin 2.0 EEF 20-D raw action groups (and 80-D unified mapping indices)
ROBOTWIN_EEF_RAW_GROUPS: dict[str, tuple[int, ...]] = {
    "left_xyz": (0, 1, 2),
    "left_rot6d": (3, 4, 5, 6, 7, 8),
    "left_gripper": (9,),
    "right_xyz": (10, 11, 12),
    "right_rot6d": (13, 14, 15, 16, 17, 18),
    "right_gripper": (19,),
}

ROBOTWIN_EEF_UNIFIED80_GROUPS: dict[str, tuple[int, ...]] = {
    "left_xyz": (0, 1, 2),
    "left_rot6d": (3, 4, 5, 6, 7, 8),
    "left_gripper": (9,),
    "right_xyz": (34, 35, 36),
    "right_rot6d": (37, 38, 39, 40, 41, 42),
    "right_gripper": (43,),
}

VALID_INTERVENTION_MODES = ("none", "zero", "shuffle", "view_zero")
VALID_VIEWS = ("head", "left", "right")


@dataclass(frozen=True)
class AuxInterventionSpec:
    """Declarative specification for a test-time aux-token causal intervention."""

    mode: str = "none"
    target_view: str | None = None
    grid_hw: tuple[int, int] = DEFAULT_LCANVAS_GRID_HW
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in VALID_INTERVENTION_MODES:
            raise ValueError(
                f"AuxInterventionSpec.mode must be one of {VALID_INTERVENTION_MODES}, got {self.mode!r}."
            )
        if self.mode == "view_zero" and self.target_view not in VALID_VIEWS:
            raise ValueError(
                f"AuxInterventionSpec.target_view must be one of {VALID_VIEWS} when mode='view_zero', "
                f"got {self.target_view!r}."
            )

    @property
    def label(self) -> str:
        if self.mode == "view_zero":
            return f"view_zero:{self.target_view}"
        return self.mode


def build_lcanvas_view_slot_mask(
    grid_hw: tuple[int, int] = DEFAULT_LCANVAS_GRID_HW,
    view: str = "head",
    head_rows_frac: float = DEFAULT_HEAD_ROWS_FRAC,
) -> list[bool]:
    """Return a row-major boolean mask of length ``grid_h * grid_w`` for one L-canvas view.

    True marks slots belonging to ``view`` (``head`` | ``left`` | ``right``).
    Pure Python so it is usable in both stdlib tests and Torch hooks.
    """
    if view not in VALID_VIEWS:
        raise ValueError(f"view must be one of {VALID_VIEWS}, got {view!r}.")
    grid_h, grid_w = int(grid_hw[0]), int(grid_hw[1])
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"grid_hw must be positive, got {grid_hw}.")
    head_rows = round(grid_h * float(head_rows_frac))
    mid_col = grid_w // 2

    mask: list[bool] = []
    for row in range(grid_h):
        for col in range(grid_w):
            if view == "head":
                mask.append(row < head_rows)
            elif view == "left":
                mask.append(row >= head_rows and col < mid_col)
            else:  # right
                mask.append(row >= head_rows and col >= mid_col)
    return mask


def _to_2d_float_matrix(actions: Any) -> list[list[float]]:
    """Coerce a 2D action chunk ``(T, D)`` (list, numpy array, or torch Tensor) to nested floats."""
    if hasattr(actions, "detach"):
        actions = actions.detach().float().cpu().tolist()
    elif hasattr(actions, "tolist"):
        actions = actions.tolist()
    if not isinstance(actions, (list, tuple)) or len(actions) == 0:
        raise ValueError("actions must be a non-empty 2D sequence (T, D).")
    if isinstance(actions[0], (int, float)):
        return [[float(v) for v in actions]]
    return [[float(v) for v in row] for row in actions]


def compute_action_divergence(
    clean_actions: Any,
    intervened_actions: Any,
    *,
    action_groups: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Quantify action-chunk divergence caused by a test-time aux intervention.

    Works on plain Python lists, numpy arrays, or PyTorch tensors of shape ``(T, D)``.
    Automatically selects RoboTwin EEF semantic groups when ``D == 20`` or ``D == 80``.
    """
    a = _to_2d_float_matrix(clean_actions)
    b = _to_2d_float_matrix(intervened_actions)
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise ValueError(
            f"Action shape mismatch: clean=({len(a)}, {len(a[0])}) vs intervened=({len(b)}, {len(b[0])})."
        )
    t_steps = len(a)
    dim = len(a[0])

    sq_err = 0.0
    abs_err = 0.0
    max_abs = 0.0
    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    per_step_l2: list[float] = []

    for t in range(t_steps):
        step_sq = 0.0
        for d in range(dim):
            va, vb = a[t][d], b[t][d]
            diff = vb - va
            step_sq += diff * diff
            abs_err += abs(diff)
            if abs(diff) > max_abs:
                max_abs = abs(diff)
            dot += va * vb
            norm_a_sq += va * va
            norm_b_sq += vb * vb
        sq_err += step_sq
        per_step_l2.append(math.sqrt(step_sq))

    total_elems = t_steps * dim
    l2_total = math.sqrt(sq_err)
    rmse = math.sqrt(sq_err / total_elems)
    mae = abs_err / total_elems
    rel_l2 = l2_total / max(math.sqrt(norm_a_sq), 1e-12)
    denom_cos = math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq)
    cos_sim = (dot / denom_cos) if denom_cos > 1e-12 else 1.0

    groups = action_groups
    if groups is None:
        if dim == 20:
            groups = ROBOTWIN_EEF_RAW_GROUPS
        elif dim == 80:
            groups = ROBOTWIN_EEF_UNIFIED80_GROUPS

    per_group_rmse: dict[str, float] = {}
    if groups:
        for name, idxs in groups.items():
            valid_idxs = [i for i in idxs if 0 <= i < dim]
            if not valid_idxs:
                continue
            g_sq = sum((b[t][i] - a[t][i]) ** 2 for t in range(t_steps) for i in valid_idxs)
            per_group_rmse[name] = math.sqrt(g_sq / (t_steps * len(valid_idxs)))

    return {
        "T": t_steps,
        "D": dim,
        "l2_total": l2_total,
        "mean_step_l2": sum(per_step_l2) / t_steps,
        "rmse": rmse,
        "mae": mae,
        "max_abs": max_abs,
        "relative_l2": rel_l2,
        "cosine_similarity": cos_sim,
        "per_group_rmse": per_group_rmse,
    }


def normalized_head_entropy(per_head_mass: Sequence[float]) -> float:
    """Normalized Shannon entropy in [0, 1] over head aux-attention masses.

    Low entropy (~0) means a few specialized heads read the aux representation
    (HeadLight-style head specialization); high entropy (~1) means uniform attention.
    """
    n = len(per_head_mass)
    if n <= 1:
        return 0.0
    total = sum(max(float(m), 0.0) for m in per_head_mass)
    if total <= 1e-12:
        return 0.0
    ent = 0.0
    for m in per_head_mass:
        p = max(float(m), 0.0) / total
        if p > 1e-12:
            ent -= p * math.log(p)
    return ent / math.log(n)


def apply_aux_token_intervention(tokens, spec: AuxInterventionSpec):
    """Apply a causal intervention to ``(B, N, D)`` Torch aux tokens."""
    import torch

    if spec.mode == "none":
        return tokens
    if spec.mode == "zero":
        return torch.zeros_like(tokens)
    if spec.mode == "shuffle":
        gen = torch.Generator(device="cpu").manual_seed(int(spec.seed))
        perm = torch.randperm(tokens.shape[1], generator=gen).to(device=tokens.device)
        return tokens[:, perm, :].contiguous()
    if spec.mode == "view_zero":
        mask_list = build_lcanvas_view_slot_mask(spec.grid_hw, view=str(spec.target_view))
        if len(mask_list) != tokens.shape[1]:
            raise ValueError(
                f"View mask length {len(mask_list)} disagrees with aux token count {tokens.shape[1]}."
            )
        keep = torch.tensor([not m for m in mask_list], device=tokens.device, dtype=tokens.dtype)
        return tokens * keep.view(1, -1, 1)
    raise ValueError(f"Unsupported intervention mode: {spec.mode!r}")


class AuxInterventionContext:
    """Non-invasive context manager injecting a causal intervention on ``aux_stream.build_tokens``."""

    def __init__(self, architecture, spec: AuxInterventionSpec) -> None:
        self.architecture = architecture
        self.spec = spec
        self._stream = None
        self._orig_build_tokens = None

    def _find_active_stream(self):
        for attr in (
            "depth_group_stream",
            "flow_group_stream",
            "dino_group_stream",
            "gemo_group_stream",
            "vjepa_group_stream",
        ):
            stream = getattr(self.architecture, attr, None)
            if stream is not None:
                return stream
        return None

    def __enter__(self):
        self._stream = self._find_active_stream()
        if self._stream is None or self.spec.mode == "none":
            return self
        orig = self._stream.build_tokens
        self._orig_build_tokens = orig
        spec = self.spec

        def _wrapped(*args, **kwargs):
            tokens = orig(*args, **kwargs)
            return apply_aux_token_intervention(tokens, spec)

        self._stream.build_tokens = _wrapped
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._stream is not None and self._orig_build_tokens is not None:
            self._stream.build_tokens = self._orig_build_tokens
        self._stream = None
        self._orig_build_tokens = None


@dataclass
class LayerAttentionRecord:
    layer_index: int
    action_to_video_first: float
    action_to_video_future: float
    action_to_aux: float
    action_to_action: float
    per_head_action_to_aux: list[float] = field(default_factory=list)
    head_specialization_entropy: float = 0.0


class AuxAttentionRecorder:
    """Temporarily wraps ``DualSystemMoTDriver._mixed_attention`` to measure Action→Aux attention mass.

    Computes exact attention probabilities ONLY for the Action query rows
    (``s_action`` is small, typically 32), so memory overhead is tiny even for
    long video/aux key sequences.
    """

    def __init__(
        self,
        driver,
        *,
        s_video_first: int,
        s_video_future: int,
        s_aux: int,
        s_action: int,
    ) -> None:
        self.driver = driver
        self.s_video_first = int(s_video_first)
        self.s_video_future = int(s_video_future)
        self.s_aux = int(s_aux)
        self.s_action = int(s_action)
        self.records: list[LayerAttentionRecord] = []
        self._orig_mixed_attention = None

    def __enter__(self) -> "AuxAttentionRecorder":
        import torch
        from einops import rearrange

        self.records.clear()
        orig = self.driver._mixed_attention
        self._orig_mixed_attention = orig
        n_heads = int(self.driver.num_heads)

        s_vf = self.s_video_first
        s_v = s_vf + self.s_video_future
        s_va = s_v + self.s_aux
        s_act = self.s_action
        expected_q = s_va + s_act

        def _wrapped(q_cat, k_cat, v_cat, attn_mask):
            out = orig(q_cat, k_cat, v_cat, attn_mask)
            with torch.no_grad():
                # Support both full MoT (q_len == expected_q) AND P07 cached KV-Prefill (q_len == s_act, k_len >= expected_q)
                is_full_mot = q_cat.shape[1] == expected_q
                is_p07_cached = (q_cat.shape[1] == s_act) and (k_cat.shape[1] >= expected_q)
                if (is_full_mot or is_p07_cached) and s_act > 0:
                    prefix_kv = k_cat.shape[1] - expected_q
                    q_slice = q_cat[:, -s_act:, :] if is_full_mot else q_cat
                    q = rearrange(q_slice, "b s (n d) -> b n s d", n=n_heads).float()
                    k = rearrange(k_cat, "b s (n d) -> b n s d", n=n_heads).float()
                    scale = 1.0 / math.sqrt(q.shape[-1])
                    logits = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, Sa, Sk)
                    if attn_mask is not None:
                        m = attn_mask
                        if m.dim() == 2:
                            m_act = m[-s_act:, :].view(1, 1, s_act, -1)
                        elif m.dim() == 4:
                            m_act = m[:, :, -s_act:, :]
                        else:
                            m_act = None
                        if m_act is not None and m_act.dtype == torch.bool:
                            logits = logits.masked_fill(~m_act, float("-inf"))
                    probs = torch.softmax(logits, dim=-1)  # (B, H, Sa, Sk)
                    p0 = max(prefix_kv, 0)
                    mass_vf = float(probs[..., p0 : p0 + s_vf].sum(dim=-1).mean().item())
                    mass_vfut = (
                        float(probs[..., p0 + s_vf : p0 + s_v].sum(dim=-1).mean().item())
                        if self.s_video_future > 0
                        else 0.0
                    )
                    mass_aux_per_head = (
                        probs[..., p0 + s_v : p0 + s_va].sum(dim=-1).mean(dim=(0, 2)).tolist()
                        if self.s_aux > 0
                        else [0.0] * n_heads
                    )
                    mass_aux = sum(mass_aux_per_head) / max(len(mass_aux_per_head), 1)
                    mass_act = float(probs[..., p0 + s_va : p0 + expected_q].sum(dim=-1).mean().item())
                    self.records.append(
                        LayerAttentionRecord(
                            layer_index=len(self.records),
                            action_to_video_first=mass_vf,
                            action_to_video_future=mass_vfut,
                            action_to_aux=mass_aux,
                            action_to_action=mass_act,
                            per_head_action_to_aux=[float(v) for v in mass_aux_per_head],
                            head_specialization_entropy=normalized_head_entropy(mass_aux_per_head),
                        )
                    )
            return out

        self.driver._mixed_attention = _wrapped
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._orig_mixed_attention is not None:
            self.driver._mixed_attention = self._orig_mixed_attention
        self._orig_mixed_attention = None


def summarize_probe_report(
    attention_records: Sequence[LayerAttentionRecord],
    divergence_by_mode: Mapping[str, Mapping[str, Any]],
    *,
    arm_name: str = "unknown",
) -> str:
    """Render a concise Markdown summary of causal reliance & attention mass."""
    lines = [
        f"# Causal Auxiliary-Representation Probe Report (`{arm_name}`)",
        "",
    ]
    if attention_records:
        mean_vf = sum(r.action_to_video_first for r in attention_records) / len(attention_records)
        mean_aux = sum(r.action_to_aux for r in attention_records) / len(attention_records)
        mean_act = sum(r.action_to_action for r in attention_records) / len(attention_records)
        peak = max(attention_records, key=lambda r: r.action_to_aux)
        lines.extend(
            [
                "## 1. ActionDiT Cross-Stream Attention Mass",
                "",
                f"- Layers recorded: `{len(attention_records)}`",
                f"- Mean Action → First-Frame Video mass: **{mean_vf:.4f}**",
                f"- Mean Action → Aux-480 mass: **{mean_aux:.4f}** (peak layer `{peak.layer_index}`: **{peak.action_to_aux:.4f}**, head entropy `{peak.head_specialization_entropy:.3f}`)",
                f"- Mean Action → Action-Self mass: **{mean_act:.4f}**",
                "",
                "| Layer | Act→VideoFirst | Act→VideoFuture | Act→Aux480 | Act→Action | Head Entropy |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in attention_records:
            lines.append(
                f"| {r.layer_index} | {r.action_to_video_first:.4f} | {r.action_to_video_future:.4f} | "
                f"**{r.action_to_aux:.4f}** | {r.action_to_action:.4f} | {r.head_specialization_entropy:.3f} |"
            )
        lines.append("")

    if divergence_by_mode:
        lines.extend(
            [
                "## 2. Test-Time Causal Intervention Divergence (vs. `none` control)",
                "",
                "| Intervention | Mean Step L2 | RMSE | Relative L2 | Cosine Sim | Top Affected Group |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for mode_label, stats in divergence_by_mode.items():
            groups = stats.get("per_group_rmse") or {}
            top_g = max(groups.items(), key=lambda kv: kv[1]) if groups else None
            top_str = f"`{top_g[0]}` ({top_g[1]:.4f})" if top_g else "—"
            lines.append(
                f"| `{mode_label}` | {stats['mean_step_l2']:.4f} | {stats['rmse']:.4f} | "
                f"{stats['relative_l2']:.4f} | {stats['cosine_similarity']:.4f} | {top_str} |"
            )
        lines.append("")

    return "\n".join(lines)


__all__ = [
    "AuxAttentionRecorder",
    "AuxInterventionContext",
    "AuxInterventionSpec",
    "DEFAULT_LCANVAS_GRID_HW",
    "LayerAttentionRecord",
    "ROBOTWIN_EEF_RAW_GROUPS",
    "ROBOTWIN_EEF_UNIFIED80_GROUPS",
    "apply_aux_token_intervention",
    "build_lcanvas_view_slot_mask",
    "compute_action_divergence",
    "normalized_head_entropy",
    "summarize_probe_report",
]
