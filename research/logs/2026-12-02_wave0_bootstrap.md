# Wave 0 Log — Autonomous Research OS Bootstrap & P0 Fixes

- **Date**: 2026-12-02 (Local time ~22:20–22:50)
- **Branch**: `agent/autonomous`
- **Objective**: Bootstrap the layered autonomous research system for `MyGe-WAM`, fix P0 bugs identified in the codebase audit, build paired analysis & gradient calibration tools, synthesize 2025–2026 WAM literature, author Proposals P01–P03, set up Git/GitHub (`VoDophin/MyGe-WAM`), and configure 23:00 / 04:00 recurring schedules.

## Concrete Changes Made
1. **Research OS (`research/`)**:
   - `CHARTER.md` (L0–L3 layered constraints)
   - `ROADMAP.md` (5-phase dual-track roadmap)
   - `LEDGER.md`, `CONTEXT.md`, `HANDOFF.md`
   - `LITERATURE.md` (OpenWAM, DreamZero, FastWAM/Faster-WAM, HeadLight, WSA, PointWorld/3DFlowAction, Lift3D-VLA/VGGTWorld-VLA)
   - `PROPOSALS/P01_diagnostic_matrix_and_causal_probing.md`
   - `PROPOSALS/P02_view_decoupled_3d_rope_aux.md`
   - `PROPOSALS/P03_hybrid_geometry_motion_3d_flow.md`
2. **P0 Code & Config Fixes**:
   - `openwam/model/architectures/dual_system/joint_self_attn.py`: gate video latent contraction on `depth_group.timestep_mode == "zero"` so `lv1` (`inherit`) keeps all video frames; wire `normalize_targets` & `regularize_all_layers` for DINO.
   - `openwam/model/architectures/base.py`: align `video_stream_contracted` with `timestep_mode == "zero"`.
   - `openwam/model/video_backbone/dinov3_teacher_port.py`: add `normalize_targets` LayerNorm option.
   - `openwam/model/architectures/dual_system/dino_group.py` & `dino_group_loss.py`: add all-layer VICReg, `pred_std_min`, `ln_collapse_ratio`.
   - `train.sh`, `scripts/run_depth_group.sh`, `scripts/run_flow_group.sh`, `scripts/run_dino_group.sh`: fix `lv1` `inherit`, `FLOW_GROUP_VARIANT=both`, and `project.wandb.run_name`.
   - `configs/model/{depth,flow,dino}_group.yaml`: explicit `inference_noise_mode`; DINO 4-layer parity `[3,6,9,12] -> [14,19,24,29]` + `normalize_targets: true` + `regularize_all_layers: true`.
3. **New Tools & Tests**:
   - `scripts/analyze_robotwin_repr.py` + `tests/test_analyze_robotwin_repr.py`
   - `scripts/calibrate_aux_loss_scale.py`
   - `tests/test_aux_p0_fixes.py`

## Verification Evidence
- `py_compile` on all 9 modified/added `.py` files: **PASS (9/9)**.
- Pure-stdlib unit tests (`test_analyze_robotwin_repr.py` 5/5 tests, `calibrate_aux_loss_scale.compute_recommended_loss_scale`, launcher & YAML invariant assertions): **PASS**.
- Full PyTorch `pytest tests/` suite: **PENDING GPU/torch env** (`D:\miniconda\python.exe` on Windows host does not have `torch`/`pytest` installed).
