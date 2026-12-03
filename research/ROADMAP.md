# MyGe-WAM Long-Term Research & Engineering Roadmap

> **North Star**: Dual-track excellence aimed at top-tier robotics / AI conference publication (CoRL / ICRA / RSS / CVPR / NeurIPS) AND strong empirical performance surpassing OpenWAM Baseline B0 (**88.9%** on RoboTwin 2.0 `demo_clean`) while achieving superior OOD robustness (`demo_randomized`).
>
> **Track A (Diagnostic Rigor)**: Scientifically dissect *what* each world-model prediction target (Pixels/Video vs. 3D Geometry vs. 2D Motion/Flow vs. Semantics) teaches a Vision-Language-Action policy—and what it sacrifices.
>
> **Track B (Method Innovation — MyGe-WAM)**: Turn the diagnostic findings into a principled new representation & world-model architecture that resolves the observed bottlenecks (multiview seam distortion, 1D/3D RoPE mismatch, video-prior destruction, static-vs-dynamic trade-off) and beats B0.

---

## Phase 0 — Autonomous Workbench Bootstrap (Wave 0, Tonight)
- [x] Full codebase & experimental audit (bugs, confounds, architecture bottlenecks)
- [ ] Initialize Git & sync baseline + `agent/autonomous` branch to `https://github.com/VoDophin/MyGe-WAM`
- [ ] Establish Autonomous Research OS (`CHARTER.md`, `ROADMAP.md`, `LEDGER.md`, `CONTEXT.md`, `HANDOFF.md`, `LITERATURE.md`, `PROPOSALS/`)
- [ ] Register recurring nightly schedule (23:00 & 04:00 local time)

## Phase 1 — P0 Engineering Fixes & Control-Variable Hygiene (Weeks 1)
*Goal: Make the codebase bug-free, upstream-PR-ready, and scientifically controlled.*
- **M1.1**: Fix `lv1` (`lambda_video=1.0 + aux`) video-frame contraction bug in `joint_self_attn.py` & `base.py`, fix `train.sh` (`sampled` -> `inherit`) & `run_depth_group.sh` (`lv1` timestep_mode + `wandb.run_name`), unify `run_flow_group.sh` default `VARIANT=both`.
- **M1.2**: Fix DINOv3 anti-collapse & scale mismatch (`dinov3_teacher_port.py` target LayerNorm option, `dino_group_loss.py` all-layer VICReg + scale-calibrated `collapse_ratio`, 4-layer tap parity `[3, 6, 9, 12] -> [14, 19, 24, 29]`).
- **M1.3**: Standardize `inference_noise_mode` (`fixed` / `off` / `step`) explicitly in `configs/model/{depth,flow,dino}_group.yaml` + comprehensive unit tests.
- **M1.4**: Build step-0 trunk gradient-norm calibration tool (`scripts/calibrate_aux_loss_scale.py`) so `loss_scale` is scientifically measured rather than guessed at `1.0`.
- **M1.5**: Build RoboTwin 2.0 paired diagnostic & task-taxonomy analyzer (`scripts/analyze_robotwin_repr.py`) with McNemar exact test, bootstrap CIs, task capability axes, and failure taxonomy.

## Phase 2 — Zero-Retrain & Low-Cost Diagnostic Experiments (Weeks 1–2, Cloud / Lab GPU)
*Goal: Extract maximum scientific signal from existing checkpoints before expensive full retraining.*
- **M2.1**: Evaluate existing `LV0@20k`, `LV0_ns0@20k`, `flow@60k`, `dino@20k` across `inference_noise_mode ∈ {step, fixed, off}` on RoboTwin subset (zero training cost).
- **M2.2**: Run OOD evaluation (`demo_randomized`) on all 4 existing checkpoints to test the **Appearance-Invariance Hypothesis** (do Geometry/Motion degrade less than Pixel/Video B0 under visual domain shift?).
- **M2.3**: Implement **Causal Representation Probing** (`scripts/probe_aux_reliance.py`):
  - Measure ActionDiT → AuxToken cross-stream attention mass per layer;
  - Test-time aux-token zeroing / shuffling ablation to quantify true policy reliance vs. auxiliary regularization effect.
- **M2.4**: Reconstruct the full 50-task × 100-seed paired table (`task_table_final.csv`) and run `analyze_robotwin_repr.py` to discover task-level specialization patterns.

## Phase 3 — Closing the Controlled Matrix (Weeks 2–3, GPU)
*Goal: Eliminate every confound so Track A conclusions are airtight.*
- **M3.1**: Train **Action-Only Baseline (`A0`)**: `lambda_video=0.0`, no aux stream, same 30k steps & `both` dataset. Establishes the true lower bound.
- **M3.2**: Train **Controlled 30k Parity Arms**: `B0@30k`, `LV0@30k`, `Flow@30k (both)`, `DINO-v2fixed@30k`, with calibrated `loss_scale` and unified `inference_noise_mode`.
- **M3.3**: Train **Video + Aux Synergy Arms (`LV1`)**: `lambda_video=1.0 + lambda_3d=0.1` (and `Video + Flow`) using the fixed `inherit` path to determine whether explicit geometric/motion representations complement or duplicate pixel video flow-matching.

## Phase 4 — Novel Method Prototyping: **MyGe-WAM** (Weeks 3–6)
*Goal: Design, implement, and validate a principled method that surpasses B0 (88.9%) on clean AND randomized RoboTwin 2.0.*
- **P02 — View-Decoupled + 3D-RoPE Aligned Auxiliary World Model**:
  - Split the L-shaped 3-camera canvas (`head`, `left_wrist`, `right_wrist`) into per-view passes before running DA3 / DINOv3 / CoTracker3, eliminating cross-seam geometry/attention corruption;
  - Replace 1D query RoPE (`0..479`) with Wan-compatible **3D Spatial-Temporal RoPE `(t=future, h, w)`** aligned directly to the `12×10` video conditioning grid.
- **P03 — GeMo-WAM (Geometry + Motion Unified 3D Dynamics World-Action Model)**:
  - Unify DA3 (static 3D spatial geometry of future state) + CoTracker3 (multi-horizon 2D/3D point dynamics across `t=2,4,6,8`) into a **dual-factorized or gated multi-representation auxiliary stream** (resolving the current mutual-exclusion constraint);
  - Explore **Adaptive Representation Gating** (task/stage-conditioned weighting between geometry, motion, and lightweight video latent prediction) + **Video-Prior Preservation** (scheduled video-loss annealing or lightweight latent video co-supervision so Wan2.2's 5B pretraining prior is not discarded).
- **P04 — Test-Time Representation-Guided Action Sampling (Optional Stretch)**:
  - Leverage the trained auxiliary readout heads (geometry/motion consistency) for test-time best-of-N action chunk scoring / verifier-guided execution without extra policy training.

## Phase 5 — Upstream PRs & Paper Assembly (Weeks 6+)
- Split clean, battle-tested engineering improvements into upstream PR branches for `KarasuAk1/vla-repr` (after human testing).
- Generate publication-ready tables, failure taxonomies, attention heatmaps, and ablation plots.
