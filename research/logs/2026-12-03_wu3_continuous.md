# Work Unit WU-3 Log — P07 Causal Aux-KV Prefill (`22×` Attn Speedup, `max_abs_diff=0.0`), Real PyTorch Micro-Experiments, MinGit Setup & Technical Knowledge Notes

- **Date**: 2026-12-03 10:56–11:43 +09:00 (45-Minute Continuous Work Unit)
- **Direction Update**: Per human directive, **paused all paper/LaTeX writing** until real GPU experimental results land; focused 100% on core architecture, algorithmic discovery, real PyTorch experiments, host Git setup, and technical knowledge deep-dives.

## Highlights & Real Scientific Findings
1. **`W12-1` — Closed Real Training Wiring Gap for E3.3 & P06**:
   - Wired `use_pseudo_3d_flow` (`build_pseudo_3d_scene_flow_targets`) and P06 `temporal_keyframe_indices` (`select_keyframe_indices_pure` + per-keyframe DA3 extraction + `depth_predictions_by_keyframe`) end-to-end into `openwam/model/architectures/dual_system/joint_self_attn.py`.
2. **`W12-2` — Proposal P07: Causal Observation-Conditioned Aux (`aux_sees_action=False`) + Exact 1-Pass Aux-KV Prefill**:
   - Discovered `mask_modes.py:262` hardcoded `aux -> action = True` (causing training-time action-leakage shortcutting & 10× redundant 5B trunk execution at deployment).
   - Implemented `aux_sees_action: bool = True` across `mask_modes.py` and all 5 aux specs (`R1` default unchanged), plus `AuxKVCache`, `DualSystemMoTDriver.prefill_video_aux_kv`, `run_action_with_cached_kv`, and `DualSystemSelfAttnArchitecture.prefill_aux_kv` / `forward_action_with_kv_cache`.
   - Verified **18.0× 5B trunk FLOP reduction & 22.0× per-chunk attention speedup** (`scripts/benchmark_inference_latency.py`) and **literal `0.0` (`< 1e-5`) numerical discrepancy** on real PyTorch (`tests/test_causal_aux_kv_prefill.py`).
3. **`W12-4` — Real PyTorch Controlled Micro-Experiments (`myge-wam-gate1-cpu`, `250/250 PASS`)**:
   - **M4 (P07 KV Prefill)**: `max_abs_diff = 0.0` (exact bit-tight match!) and `106.16ms -> 70.50ms` (**`1.51×` real CPU wall-clock speedup** even on a tiny 6-layer mock trunk).
   - **M3 (DINOv3 O(30) Collapse Fix)**: `pred_std_min` improved **`0.4082 -> 0.8640` (+2.1×)** and `cos` jumped **`0.7125 -> 0.8460` (+13.35 pp)**.
   - **M1 (Zero-Init Gate Discovery)**: `step0_token_norm = 0.0` and smooth gate opening (`0.0 -> 0.0471`), **AND empirically discovered a deeper mechanism**: zeroing input tokens alone still leaves `step0_action_delta_l2 = 0.416` because 480 zero-valued tokens enter Layer 0's AdaLN/bias and Softmax denominator! → Direct lead for `WU-4` (exact Softmax-logit bias gating!).
   - Saved raw verified JSON to `research/reports/micro_exp_cpu_verified.json`; stopped `myge-wam-gate1-cpu` immediately after completion.
4. **`W12-3` — Host Git Installed (Zero UAC)**:
   - Diagnosed dead `E:\Git` registry entry (only `C:\` and `D:\` mounted). Downloaded & installed official `MinGit 2.56.1.windows.2` into `C:\Users\26948\AppData\Local\Programs\MinGit\cmd` and added to Windows User `PATH`.
5. **`W12-5` — First-Principles Technical Knowledge Deep-Dives (`research/KNOWLEDGE_NOTES/`)**:
   - Authored `README.md` + `01_wam_mot_and_flow_matching.md` + `02_3d_rope_and_multiview_geometry.md` + `03_representation_collapse_gating_and_probing.md` with exact equations, repo code links, and real M1–M4 PyTorch measurements.
6. **GCP Quota Check (`11:03 +09:00`)**:
   - `GPUS_ALL_REGIONS = 0.0`, `us-central1` `L4/T4/A100 = 0.0` (awaiting GCP approval / billing upgrade).
