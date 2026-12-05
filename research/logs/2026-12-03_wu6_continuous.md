# Work Unit WU-6 Log — 3 Real Tooling Bugfixes, P07 Batched Best-of-4 (`5.58×` Real / `72×` 5B Trunk), `260/260 PASS`, `EXP-012..014` & Knowledge Note #09

- **Date**: 2026-12-03 19:16–19:48 +09:00
- **Mode Update**: Cancelled nighttime-only crons (`task-1637`, `task-1638`) per user directive ("不用管定时任务了 你全天都要跑"); updated `CHARTER.md` to All-Day Continuous 45-Minute Work Unit Mode.
- **Cloud PyTorch Gate**: **`260 passed, 0 failed` in 8.56s** on `myge-wam-gate1-cpu` (VM stopped immediately!).

## Highlights & Real Verified Experimental Outcomes (`EXP-012` .. `EXP-014`)
1. **`W15-1` — Deep Audits #14–#16 Caught & Fixed 3 Real Runtime Bugs**:
   - **`scripts/calibrate_aux_loss_scale.py`**: Fixed fatal `lambda_action=0.0` → `noisy_actions=None` crash (which skipped the MoT joint loop & aux readout!) via exact same-seed gradient subtraction `g_aux = g_joint - g_action`, and added `lambda_gemo` / `lambda_vjepa` 5-arm parity.
   - **`openwam/model/architectures/dual_system/aux_probe.py`**: Fixed `AuxAttentionRecorder` silently dropping all layers under rectangular P07 KV-Prefill (`q_len == s_action`).
   - **`scripts/probe_aux_reliance.py`**: Fixed `s_video_future` offset for `fast_inference_first_frame_only=True` (`GeMo-WAM`).
2. **`W15-2` — P07 Batched Best-of-K Zero-Copy KV Broadcast (`72×` 5B Trunk Reduction!)**:
   - Added zero-copy `B=1 -> K` KV expansion in `mot_driver.py:run_action_with_cached_kv` & context broadcasting in `joint_self_attn.py:forward_action_with_kv_cache`, plus robust median-medoid outlier rejection (`score_action_medoid_consistency_pure`) in `aux_verifier.py`.
3. **`W15-3` — Real PyTorch Empirical Verification (`EXP-012`..`EXP-014`)**:
   - **EXP-012**: Full MoT vs P07 KV-Prefill attention mass diff = **`0.0`** across all 6 layers; counterfactual divergence scales cleanly `zero (0.0031) > head (0.0022) > left (0.0014) > right (0.0007)`.
   - **EXP-013**: Serial 4× full-trunk 10-step (`412.45 ms`) → P07 Batched `B=4` KV-Prefill (`73.88 ms`) = **`5.58×` real CPU wall-clock speedup**, **`max_abs_diff = 2.4e-7`**, **`72.0×`** theoretical 5B Wan2.2 trunk FLOP reduction vs B0 Best-of-4!
   - **EXP-014**: End-to-end Step-0 trunk grad-norm calibration on `GeMo-WAM`: `||g_act||=0.0773`, `||g_gemo||=0.3461` (`ratio=4.48`) → exact recommended `loss_scale=0.05586`.
4. **`W15-4` — Knowledge Note #09**: Authored `research/KNOWLEDGE_NOTES/09_test_time_scaling_batched_kv_and_causal_probing.md`.
