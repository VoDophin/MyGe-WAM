# Proposal P03 — MyGe-WAM (GeMo-WAM): Geometry-Motion Unified World-Action Model with Video-Prior Preservation

> Status: `PROPOSED` (Track B — Flagship Novel Method to Beat B0 88.9% + OOD SOTA)
> Core Thesis: Neither static 3D geometry alone (missing temporal dynamics) nor 2D flow alone (missing 3D structure) nor pixel video alone (fragile under visual OOD & slow at test time) is sufficient. Unifying **3D Geometry + Multi-Horizon Motion** inside a **Video-Prior-Preserved MoT** gives the best of all worlds.

---

## 1. Scientific Motivation

Synthesizing our codebase audit, 4-arm results, and 2025–2026 literature (*OpenWAM*, *FastWAM/Faster-WAM*, *PointWorld*, *3DFlowAction*):

| Representation | 3D Spatial Precision | Temporal Contact Dynamics | Visual OOD Invariance | Pretrained Wan2.2 Alignment |
|---|:---:|:---:|:---:|:---:|
| Pixel Video (`B0`) | Implicit (medium) | High | **Low** (appearance-sensitive) | **Native (100%)** |
| Last-Frame DA3 (`LV0`) | **High** | **Low** (single frame `t=T`) | **High** | Low (from scratch) |
| Multi-Horizon CoTracker3 (`Flow`) | Low (2D only) | **High** (`t=2,4,6,8`) | **High** | Low (from scratch) |
| **MyGe-WAM (Proposed)** | **High** | **High** | **High** | **Preserved** |

Currently, `DualSystemSelfAttnArchitecture` enforces **hard mutual exclusion** between `depth_group`, `flow_group`, and `dino_group` ([joint_self_attn.py:188-207](../../openwam/model/architectures/dual_system/joint_self_attn.py#L188-L207)), making it impossible to combine complementary physical targets.

---

## 2. Proposed Architecture: **MyGe-WAM (GeMo-WAM)**

### Innovation 1: Shared-Slot Multi-Head Physical World Prediction (Zero Extra Sequence Length!)
Instead of doubling the 480 query tokens (which would increase MoT attention cost quadratically), **reuse the exact same 480 view-decoupled, 3D-RoPE-aligned spatial-temporal query slots** (`24×20`) with **dual specialized linear readout heads** at layers `[14, 19, 24, 29]`:
- **Geometry Head** (`Linear(3072 -> 2048)`): Predicts future `t=T` view-decoupled DA3 3D geometric features (what the 3D scene looks like after the action chunk).
- **Dynamics / Motion Head** (`Linear(3072 -> 2K)`): Predicts multi-horizon 2D point displacements (`t=2, 4, 6, 8`) with view-normalized motion weighting (how objects & end-effectors move during the chunk).
- **Optional Pseudo-3D Scene Flow Extension**: Lift CoTracker3 2D tracks `(x_k, y_k)` using per-frame DA3 metric depth `z_k = D_k(x_k, y_k)` into **3D Scene Flow `(Δx, Δy, Δz)`** (`3K` channels) at zero simulator-GT cost!

### Innovation 2: Adaptive Geometry-Motion Gradient Balancing (GradNorm / EMA Scale Matching)
Instead of fragile hand-tuned `loss_scale`, maintain lightweight EMA gradient-norm / loss-ratio balancing between `L_geom` and `L_motion` (plus `L_action`), ensuring neither static geometry nor sparse motion dominates the shared 480-token representation.

### Innovation 3: Video-Prior Preservation with Fast Decoupled Inference (FastWAM × GeMo)
- **Training**: Keep `lambda_video > 0` (`timestep_mode="inherit"`, now fixed by P0!) — either constant (`lambda_video=0.5~1.0`) or **cosine-annealed video co-supervision** (`1.0 → 0.2`) so Wan2.2-5B retains its rich physical video prior while the 480 GeMo tokens absorb structured 3D geometry & dynamics.
- **Inference (Fast Path)**: Because the `build_depth_group_attention_mask` isolates future video frames from action tokens (`action` attends ONLY to `[first_frame, GeMo_480, action]`), at **test time we can drop the 8 future video latent frames completely** (`120 + 480 + T_a` instead of `1080 + 480 + T_a`), achieving **FastWAM-class low-latency inference** while benefiting from full video-prior + geometry + motion training!

> **WAIT — Look at that structural insight in `mask_modes.py:265-267`!**
> In `build_depth_group_attention_mask`, even in `lv1` (`future > 0`), `action` ONLY sees `first_frame`, `3D/aux`, and `action` — `action` NEVER attends to `future` video frames (`mask[a_start:a_end, first:s_video] == False`)!
> That means an `lv1` model trained with `lambda_video=1.0 + lambda_gemo > 0` is **architecturally guaranteed to run fast 1-frame inference (`future=0`) at deploy time with ZERO train-test attention mismatch for the action stream**!!

---

## 3. Research Milestones & Acceptance Criteria

1. **Wave 1–2 (Local Prototyping + CPU Tests)**:
   - Implement `MultiTargetAuxSpec` / `GeMoGroupStream` (`openwam/model/architectures/dual_system/gemo_group.py`) supporting simultaneous `geometry + motion` (and optional `semantics`) readout heads on shared 480 slots, with `R1` disabled-path bit-identical guarantee.
   - Implement `multiview_canvas.py` (view-decoupled splitting/reassembly) + 3D spatial query RoPE (`rope_mode="spatial_3d"`).
   - Write full CPU unit test suite (forward, backward gradient routing to both heads, `lv1` train -> `lv0` fast 1-frame inference equivalence check!).
2. **Wave 3+ (Cloud/Lab GPU Validation)**:
   - 50-step GPU smoke gate + step-0 gradient calibration.
   - 30k-step controlled training on RoboTwin 2.0 (`both`).
   - Full evaluation on `demo_clean` (target: **> 88.9%**, beating B0!) AND `demo_randomized` (target: **significant OOD margin over B0** + faster inference latency than B0!).
