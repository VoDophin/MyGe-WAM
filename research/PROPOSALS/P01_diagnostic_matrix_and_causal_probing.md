# Proposal P01 — Closing the Diagnostic Matrix, OOD Generalization & Causal Representation Probing

> Status: `READY` (Track A — Foundation for Paper Story)
> Target Venue Contribution: Rigorous scientific dissection of *what* world-model representations teach manipulation policies.

---

## 1. Problem Statement & Motivation

Current four-arm results on RoboTwin 2.0 `demo_clean` (`B0: 88.9%`, `LV0: 78.6%`, `flow: 73.5%`, `DINO: 48.7%`) cannot yet support publishable causal claims because:
1. **Confounded baseline**: `B0` has `lambda_video=1.0`, while all three representation arms set `lambda_video=0.0`. There is no **Action-Only (`A0`)** lower bound and no **Video + Aux (`LV1`)** synergy arm.
2. **Unaligned training budgets & hyperparameters**: Steps are `14k/30k` vs `20k` vs `60k` vs `20k`; `loss_scale` was left uncalibrated at `1.0`; `inference_noise_mode` differed across arms (`step` vs `off`).
3. **Single aggregate metric**: Only overall ID (`demo_clean`) success rate is reported, masking *which capabilities* each representation boosts or sacrifices, and missing OOD (`demo_randomized`) visual robustness.

---

## 2. Falsifiable Hypotheses

- **H1 (Inference Jitter)**: Evaluating existing `LV0@20k` and `dino@20k` checkpoints with `inference_noise_mode=fixed` or `off` (instead of `step`) will improve success rate at zero retraining cost.
- **H2 (Representation Value over Action-Only)**: At matched 30k steps on `both`, `LV0` (3D geometry) and `flow` (2D motion) will significantly outperform `A0` (`lambda_video=0`, no aux), proving that auxiliary world representations inject real physical supervision even without video generation.
- **H3 (Capability Specialization)**: Paired McNemar analysis across the 50 RoboTwin tasks will show statistically significant divergence by task capability: `LV0` outperforming `flow` on 3D depth/occlusion/stacking tasks, and `flow` rivaling or outperforming `LV0` on dynamic/contact/articulation motion tasks.
- **H4 (OOD Appearance Invariance)**: Under `demo_randomized` (visual texture/lighting/background perturbations), `LV0` and `flow` will exhibit a higher **OOD Retention Ratio** (`SR_randomized / SR_clean`) than pixel-level `B0`, because geometric and motion representations discard distractor appearance features.
- **H5 (Causal Policy Reliance)**: Zeroing or shuffling the 480 aux tokens at test time will cause a larger drop on tasks aligned with that representation's specialty than on unrelated tasks, proving ActionDiT causally reads the predicted representation rather than treating the aux loss as pure weight regularization.

---

## 3. Experimental Matrix & Verification Plan

### Stage 1: Zero-Retrain Experiments (Immediate — Eval GPU Only)
1. **Inference noise ablation**: Evaluate existing `LV0@20k`, `LV0_ns0@20k`, `flow@60k`, `dino@20k` with `inference_noise_mode ∈ {step, fixed, off}` on 10 representative RoboTwin tasks × 50 seeds.
2. **OOD evaluation (`demo_randomized`)**: Evaluate existing `B0`, `LV0`, `flow`, `dino` on `demo_randomized` (50 tasks × 50–100 seeds) and run `scripts/analyze_robotwin_repr.py` to compute Retention Ratio and paired McNemar p-values.
3. **Reconstruct paired `task_table_final.csv`**: Parse existing `eval_result/` on pro6000 & 5880 into unified CSV and run `scripts/analyze_robotwin_repr.py`.
4. **Causal probing (`scripts/probe_aux_reliance.py`)**: Log per-layer ActionDiT → AuxToken attention weights + run test-time aux-token zeroing/shuffling on 10 tasks.

### Stage 2: Controlled Training Matrix (30k steps, `both`, calibrated `loss_scale`, `fixed` inference noise)
| Arm | `λ_video` | Aux Target | `λ_aux` | `timestep_mode` | Scientific Role |
|---|---:|---|---:|---|---|
| **`A0`** | 0.0 | None | 0.0 | — | True lower bound (action-only MoT without video prior) |
| **`B0`** | 1.0 | None | 0.0 | — | Video-prior baseline (verified 30k ckpt) |
| **`LV0`** | 0.0 | DA3 (fixed config) | 0.1 | `zero` | Pure 3D geometry world target |
| **`Flow0`** | 0.0 | CoTracker3 (calibrated `loss_scale`) | 0.1 | `zero` | Pure 2D motion world target |
| **`DINO0`** | 0.0 | DINOv3 (P0 fixed: 4-tap + LN + all-layer VICReg) | 0.1 | `zero` | Pure semantic world target |
| **`LV1-Depth`** | 1.0 | DA3 | 0.1 | `inherit` | Synergy test: Video + 3D geometry (now unblocked by P0 fix!) |
| **`LV1-Flow`** | 1.0 | CoTracker3 | 0.1 | `inherit` | Synergy test: Video + 2D motion |

---

## 4. Deliverables & Engineering Readiness
- [x] `lv1` code bug fixed (`joint_self_attn.py`, `base.py`, `train.sh`, `run_depth_group.sh`)
- [x] DINO 4-layer parity + target LayerNorm + all-layer VICReg fixed
- [x] `scripts/analyze_robotwin_repr.py` implemented & unit-tested
- [x] `scripts/calibrate_aux_loss_scale.py` implemented & math-tested
- [ ] Next Wave: Implement `scripts/probe_aux_reliance.py` (causal attention + test-time aux ablation hook) + unit tests!
