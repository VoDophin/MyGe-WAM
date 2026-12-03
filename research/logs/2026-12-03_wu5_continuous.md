# Work Unit WU-5 Log — Deploy Engine P07 KV-Prefill, P08 Layer-Selective Injection, LIBERO Black-Tile Skip, Real Pretrained DINOv2 (`EXP-010`) & Wan 3D RoPE 4.38× Proof (`EXP-011`)

- **Date**: 2026-12-03 15:22–15:40 +09:00
- **Cloud PyTorch Gate**: **`254 passed, 0 failed` in 14.50s** on `myge-wam-gate1-cpu` (VM stopped immediately!).

## Highlights & Real Verified Experimental Outcomes (`EXP-008` .. `EXP-011`)
1. **`W14-1` — Production Deploy Wiring for P07 `aux_kv_prefill`**:
   - Wired `optimization.aux_kv_prefill: false` into `configs/deploy.yaml`, `openwam/deploy/engine.py` (`JointInferenceEngine`), and `openwam/deploy/server.py` (`--aux-kv-prefill`).
2. **`W14-2` — Proposal P08: Layer-Selective Aux Injection (`aux_injection_start_layer`)**:
   - Implemented across `DepthGroupSpec`, all 5 `*_spec_from_config`, and `DualSystemMoTDriver` (both `run_joint_loop` and P07 `run_action_with_cached_kv`).
   - **EXP-008 Proof**: Sweeping `start_layer ∈ {0, 2, 4, 6}` smoothly cut step-0 action shock `2.1781 → 1.2708 (-41.7%) → 0.2493 (-88.6%) → 0.0`, while `JointInferenceEngine` P07 KV-prefill matched full-trunk to **`max_abs_diff = 0.0`** across every setting (`1.46×–1.58×` CPU speedup).
3. **`W14-3` — LIBERO-Plus `active_views` Black-Tile Frozen Teacher Skipping**:
   - Wired `active_views` skipping into `DA3TeacherPort`, `FlowTeacherPort`, and `Dinov3TeacherPort`.
   - **EXP-009 Proof**: Cut frozen teacher forward passes `3 → 2` (**`-33.33%`**) with exact `0.0` DA3 features and `0` visible flow slots on the black right-wrist tile.
4. **`W14-4` — Real Pretrained DINOv2 (`EXP-010`) & Real Wan2.2 3D-vs-1D RoPE (`EXP-011`)**:
   - **EXP-010 (`vit_small_patch14_dinov2.lvd142m`)**: Confirmed real **33.3× inter-layer RMS growth** (`[0.030, 0.063, 0.175, 0.999]`); P0 LayerNorm + all-layer VICReg lifted `pred_std_min` **`0.4025 → 0.9043` (+2.25×)** and `cos` **`0.3078 → 0.3870` (+7.92 pp)**.
   - **EXP-011 (Real Wan `precompute_freqs_cis_3d` + `rope_apply` `(22,21,21)`, zero `slot_pe`, fresh random scene every step)**: `wan_rope_1d` stalled at `cos = 0.1482` (`mse -2.9%`), whereas **`wan_rope_spatial_3d` reached `cos = 0.6494` (`+50.12 pp / 4.38×`!) and dropped MSE `-36.6%` (`1.062 → 0.673`)**!
5. **`W14-5` – `W14-10` — Optimizer Differential LR/Zero-WD Gates, Live Gate Telemetry, EMA Resume & Knowledge Notes 06–08**:
   - Upgraded `optimizer_groups.py` + `openwam_trainer.py` + `configs/train.yaml` with `aux_lr` and `aux_gate_zero_wd=True` (`weight_decay=0.0` for `action_aux_gate_alpha` & `aux_gate.alpha`, preserving flat-list `R1`).
   - Added `collect_aux_gate_telemetry()` (shallow/deep Flamingo-MoT + per-view `repr_gate` metrics) and `unwrap_model` safety in `openwam_trainer.py:log_step`.
   - Added `GeMoLossBalancer.state_dict()` / `load_state_dict()` for seamless Spot/preempted resume continuity.
   - Completed Technical Knowledge Notes **#06** (4 Frozen Vision Teachers), **#07** (Optimizer Groups & Warm-Start Dynamics), and **#08** (End-to-End Tensor-Shape Walkthrough & FAQ).
