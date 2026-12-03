# Work Unit WU-2 Log — B0 Warm-Start, E3.3/P06 Integration, Deploy Audit #8, Stage-4 Pipeline, Paper `main.tex` & Cloud PyTorch 247/247

- **Date**: 2026-12-03 10:10–10:55 +09:00 (45-Minute Continuous Work Unit)
- **Milestones Completed**: **13 milestones** (`W10-1`, `W10-2`, `W10-3`, `W10-4`, `W10-5`, `W10-6`, `W11-1`, `W11-2`, `W11-3`, `W11-4`, `W11-5`, `W11-6`, `W11-7`)
- **Non-GPU Ledger Completion**: **53 / 53 (100%) `DONE`**; only 3 GPU-blocked tasks remain (`G1-2`, `G1-3`, `G2-1`).

## Highlights & Real Bugs Squashed
1. **`W10-1` & `W10-2` — B0 → Aux Warm-Start Bug Fix & Gradient Checkpointing Verification**:
   - Fixed `openwam/model/architectures/base.py` (`load_checkpoint(..., allow_missing_aux_stream=False)`) and `openwam/train/utils/ckpt_model_loader.py` so `finetune_ckpt_path` from a `B0` checkpoint cleanly initializes newly added aux streams (`depth/flow/dino/gemo/vjepa`) while keeping deploy paths strictly `allow_missing_aux_stream=False`.
   - Verified `use_gradient_checkpointing=True` under `lv1` + `spatial_3d` RoPE + `aux_gate` on real cloud PyTorch (`tests/test_warmstart_aux_and_gradckpt.py`).
2. **`W10-3`, `W10-5` & `W11-6` — E3.3 Pseudo-3D Scene Flow & P06 Multi-Horizon Keyframe 3D Geometry Wired into `GeMo-WAM`**:
   - Wired `use_pseudo_3d_flow` (`12-ch (dx, dy, dlog_z)`) and `temporal_keyframe_indices=(4, 8)` + inter-keyframe `ΔF` geometry-evolution loss opt-in into `GeMoGroupSpec`, `GeMoGroupStream`, and `gemo_group_combined_loss` (strictly preserving `R1` zero overhead when disabled).
   - Added `scripts/run_vjepa_group.sh` to achieve 100% 6-arm Stage 1–3 training launcher parity (`action_only`, `depth`, `flow`, `dino`, `gemo`, `vjepa`).
3. **`W11-4` — Deep Audit #8 (`server.py`, `engine.py`, `dit_cache.py`, `joint_self_attn.py`, `benchmarks/libero-plus/`)**:
   - Caught and fixed wasted MoT `torch.compile` setup + 500×/episode logger warning spam when any aux stream is active in `joint_self_attn.py` (with regression tests in `tests/test_deploy_aux_audit.py`).
   - Verified `DiTVelocityCache` (`dit_cache.py`) explicitly enforces `action_cos_sim >= cosine_threshold` even when 1-frame contracted video velocity has cosine similarity `1.0`.
4. **`W10-4`, `W11-1`, `W11-5`, `W11-7` — End-to-End Stage 0, Stage 4, Latency & Unified Dashboard Tooling**:
   - `scripts/run_stage0_eval_sweep.sh` + `research/dev10_tasks.txt` (automated E0.2 noise sweep + OOD + harvest/plot).
   - `scripts/run_stage4_libero_plus_eval.sh` + `scripts/analyze_libero_plus_repr.py` (7-perturbation LIBERO-Plus sweep + Appearance/Geometric decomposition + exact McNemar + Paper Table 3 LaTeX exporter).
   - `scripts/benchmark_inference_latency.py` (confirmed `GeMo_FastInfer_1frame` = `632` tokens vs `B0` = `1112` tokens → **`3.10×` lower MoT attention**; ready for live GPU ms/VRAM profiling).
   - `scripts/build_experiment_dashboard.py` → live `research/reports/DASHBOARD.md`.
5. **`W10-6` & `W11-3` — Manuscript Completion**:
   - Completed §2 Related Work, §4 Experimental Setup, §5 Ablation Skeleton, and NeurIPS/CoRL Reproducibility Checklist in `research/PAPER_DRAFT_SECTIONS.md`.
   - Created compilable LaTeX entry point `research/paper/main.tex` linking `references.bib` and auto-exported Table/Figure pipelines.

## Verification Evidence
- **Cloud Real PyTorch Gate (`myge-wam-gate1-cpu`)**:
  - Expanded 30+ file MyGe-WAM & upstream `depth/flow/dino` suite: **`247 passed, 0 failed` in 6.79s**.
  - Rechecked GCP `GPUS_ALL_REGIONS` quota at `10:29 +09:00`: still `0.0` (awaiting Google approval).
  - VM `myge-wam-gate1-cpu` stopped immediately after pytest (`STOPPING`/`TERMINATED`, zero idle spend).
- **Local Verification Gate (`D:\miniconda\python.exe scripts/verify_local.py`)**:
  - **62 Python files `py_compile` PASS + 53 local/E2E tests PASS + 30/30 Research OS docs PASS + PR hygiene PASS (`0 secrets / 0 hardcoded paths`)**.
