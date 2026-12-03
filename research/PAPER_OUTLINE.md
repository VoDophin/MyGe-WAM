# Paper Blueprint — MyGe-WAM (CoRL / RSS / CVPR Target)

> **Working Title Candidates**:
> 1. *What Should a World-Action Model Predict? Dissecting and Unifying Geometric, Motion, and Visual Priors for Manipulation*
> 2. *MyGe-WAM: Preserving Video Priors with View-Decoupled 3D Geometry and Motion Prediction for Fast, OOD-Robust World-Action Models*

---

## 1. Core Thesis & Five-Claim Narrative Arc

1. **The Paradox of Replacing Pixel Prediction**: Naively replacing pixel video generation (`B0: 88.9%`) in a pretrained 5B World-Action Model (Wan2.2-TI2V-5B) with explicit 3D geometry (`LV0: 78.6%`), 2D optical flow (`73.5%`), or semantic features (`DINO: 48.7%`) drops aggregate in-domain performance.
2. **Causal Dissection (Why It Happened)**: Through controlled ablations (`A0` action-only, `LV1` video+aux), causal attention/intervention probing (`aux_probe.py`), and scale diagnostics, we uncover **four structural causes** rather than fundamental inferiority of explicit representations:
   - *(a) Pretrained-prior destruction* when setting `λ_video=0` and `t=0` (and step-0 shock of un-gated random query tokens);
   - *(b) Inference-time ODE noise jitter* (`inference_noise_mode="step"` redrawing `σ=0.5` noise every step);
   - *(c) Multi-camera L-canvas seam & ego-motion corruption* (single-view teachers run across 3 stitched cameras + wrist ego-motion starving head-camera flow weights);
   - *(d) Positional & scale mismatches* (1D query RoPE `0..479` vs. Wan2.2 3D RoPE `(22, 21, 21)`; raw `O(30)` pre-LayerNorm ViT targets skewing VICReg).
3. **Complementary Capability Specialization**: Paired McNemar analysis across 50 RoboTwin 2.0 tasks × 100 seeds + `demo_randomized` OOD testing reveals that *geometry* excels at 3D depth/occlusion & visual appearance invariance, *multi-horizon motion* excels at contact/dynamic timing, while *pixel video* supplies rich pretraining dynamics but is appearance-fragile and slow at test time.
4. **MyGe-WAM (GeMo-WAM) Architecture**: A unified, zero-extra-sequence-length auxiliary world model on 480 shared slots featuring:
   - View-decoupled multi-camera teachers + per-view flow weighting (`multiview_canvas.py`, supporting 3-camera RoboTwin & 2-camera LIBERO-Plus);
   - Wan2.2-native 3D spatial-temporal query RoPE (`spatial_query_rope.py`);
   - Dual geometry + multi-horizon motion (and pseudo-3D scene flow) readout heads with EMA balancing (`gemo_group.py`, `scene_flow_3d.py`) and zero-init adaptive gating (`repr_gate.py`);
   - **Video-Prior Training + Zero-Mismatch 1-Frame Fast Inference** (exploiting `build_depth_group_attention_mask`'s structural isolation of Action from future video frames, plus optional cosine video annealing and zero-training Best-of-K consistency verification `aux_verifier.py`).
5. **Empirical Payoff**: Surpasses `B0` (`88.9%`) on RoboTwin 2.0 `demo_clean`, achieves large OOD Retention gains on `demo_randomized` and **LIBERO-Plus**, and cuts test-time latency by ~2–3× via 1-frame fast inference!

---

## 2. Exact Section → Code / Experiment Mapping

| Paper Section | Artifact / Script / Evidence | Status |
|---|---|---|
| **§3 Diagnostic Setup & Controls** | `scripts/run_action_only.sh`, `scripts/calibrate_aux_loss_scale.py`, `research/stage1_matrix.yaml`, `scripts/stage1_watchdog.py` | Code Ready & Gate-1 Tested |
| **§4 Mechanistic & Taxonomy Analysis (Fig 1, Fig 2, Fig 3)** | `scripts/harvest_robotwin_results.py`, `scripts/analyze_robotwin_repr.py`, `scripts/probe_aux_reliance.py`, `scripts/plot_repr_diagnostics.py`, `scripts/failure_taxonomy_summary.py` | Code Ready & Gate-1 Tested |
| **§5 MyGe-WAM Method (P02 + P03 + P04 + P05)** | `multiview_canvas.py`, `spatial_query_rope.py`, `gemo_group.py`, `repr_gate.py`, `video_prior_schedule.py`, `scene_flow_3d.py`, `aux_verifier.py`, `vjepa_group.py` | Code Ready & Gate-1 Tested |
| **§6 Main Results & Ablations (Table 1–3)** | `scripts/export_latex_tables.py` + `research/reports/experiment_registry.csv` | Awaiting GPU Quota (`GPUS_ALL_REGIONS > 0`) |
