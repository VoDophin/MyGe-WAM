# Wave A Log — Continuous Autonomous Sprint (W1-1 through W3-3)

- **Date**: 2026-12-02 23:00–23:25 (Local Time)
- **Trigger**: Scheduled Nightly Wave A (`0 23 * * *` Continuous Mode)
- **Milestones Completed**: **11 atomic tasks** (`W1-1`, `W1-2`, `W2-1`, `W2-2`, `W2-3`, `W3-1`, `W3-2`, `W3-3`, `W4-1`, `W4-2`, `W4-3`, `W4-4` — 12 queue rows)

## Summary of Code & Research Artifacts Delivered
1. **`W1-1` — P01 Causal Representation Probe**:
   - `openwam/model/architectures/dual_system/aux_probe.py`
   - `scripts/probe_aux_reliance.py`
   - `tests/test_aux_probe.py`
2. **`W1-2` — P02 View-Decoupled 3-Camera L-Canvas**:
   - `openwam/model/video_backbone/multiview_canvas.py`
   - Opt-in `per_view_canvas` wired into `da3_teacher_port.py`, `dinov3_teacher_port.py`, `flow_teacher_port.py`, `depth_group.py`, `depth_group_loss.py`, `flow_group.py` (`per_view_motion_weight`), `dino_group.py`, `joint_self_attn.py`.
   - `tests/test_multiview_canvas.py`
3. **`W2-1` — P02 Wan-Native 3D Spatial-Temporal Query RoPE**:
   - `openwam/model/video_backbone/wan/spatial_query_rope.py` (exact `head_dim=128 -> (22, 21, 21)` Wan2.2 3D complex pair alignment)
   - Wired opt-in `rope_mode="spatial_3d"` in `action_tokens.py`, `depth_group.py`, `flow_group.py`, `dino_group.py`.
   - `tests/test_spatial_3d_rope.py`
4. **`W2-2` — P03 Flagship `MyGe-WAM / GeMo-WAM`**:
   - `openwam/model/architectures/dual_system/gemo_group.py` (shared 480 query slots, dual DA3 + CoTracker3 readout heads, `GeMoLossBalancer`, `fast_inference_first_frame_only` zero-mismatch 1-frame eval)
   - Wired cleanly into `joint_self_attn.py`, `base.py`, `openwam_trainer.py`, `training_utils.py`, `configs/train.yaml` (`lambda_gemo: 0.0`, `R1` preserved!).
   - `configs/model/gemo_group.yaml`, `scripts/run_gemo_group.sh`, `tests/test_gemo_group.py`
5. **`W2-3` — Cloud GPU Gate-1 Runner**:
   - `scripts/cloud_gate1_runner.sh` (with `AUTO_SHUTDOWN=1` cost-protection trap)
6. **`W3-1` & `W3-2` — P04 Test-Time Aux Verifier & Experiment Assets**:
   - `research/PROPOSALS/P04_test_time_aux_verifier.md`
   - `openwam/model/architectures/dual_system/aux_verifier.py` + `tests/test_aux_verifier.py`
   - `research/robotwin_dev10_taxonomy.json` + `research/reports/experiment_registry.csv`
7. **`W3-3` — Stage 0 E0.1 Multi-Tag RoboTwin Result Harvester**:
   - `scripts/harvest_robotwin_results.py` + `tests/test_harvest_robotwin_results.py`
8. **`W4-1` — E3.3 Pseudo-3D Scene Flow Target Builder**:
   - `openwam/model/architectures/dual_system/scene_flow_3d.py` (`(dx_grid, dy_grid, dlog_z)` scale-invariant 3D motion + loss)
9. **`W4-2` — Zero-Dependency SVG Paper Figure Generator**:
   - `scripts/plot_repr_diagnostics.py` (Paper Fig 1 6-axis capability radar + Fig 2 layer-wise attention curve) + `tests/test_plot_repr_diagnostics.py`
10. **`W4-3` — Scheduled Video-Prior Annealing**:
   - `openwam/model/architectures/dual_system/video_prior_schedule.py` + `tests/test_scene_flow_and_schedule.py`
11. **`W4-4` — Action-Only (`A0`) Launcher & Stage 1 Matrix Manifest**:
   - `scripts/run_action_only.sh` + `research/stage1_matrix.yaml`

## Verification Evidence
- `D:\miniconda\python.exe scripts/verify_local.py`: All 36 Python files `py_compile` PASS + all 28 pure-stdlib unit tests PASS + all 17 Research OS & experiment artifacts PASS.
- Git push skipped (host missing `git.exe`; ready via `scripts/init_myge_wam_git.ps1` once human installs Git).
