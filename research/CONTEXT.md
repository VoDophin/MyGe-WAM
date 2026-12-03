# MyGe-WAM Session Resume Brief (CONTEXT.md)

> **READ THIS + `research/HANDOFF.md` + `research/LEDGER.md` + `research/EXPERIMENT_LOG.md` FIRST AT THE START OF EVERY WAVE.**

- **Workspace**: `D:\vla-repr-main` (Windows local dev; lab GPU servers off-limits until human authorizes in `HANDOFF.md`)
- **Shared Repo (`origin`)**: `https://github.com/VoDophin/MyGe-WAM` (host `MinGit 2.56.1` installed at `C:\Users\26948\AppData\Local\Programs\MinGit\cmd`)
- **Upstream Reference**: `https://github.com/KarasuAk1/vla-repr`
- **Last Completed Wave**: **WU-5 (2026-12-03 15:22–15:40 — Deploy P07 KV-Prefill, P08 Layer-Selective Injection, LIBERO Black-Tile Skip, Real Pretrained DINOv2 `EXP-010`, Real Wan 3D RoPE 4.38× Proof `EXP-011`, `254/254 PASS`, Knowledge Note #06!)**
- **Human Focus Directive**: **PAUSE all paper/LaTeX writing** until real GPU experimental results land. Focus 100% on core architecture, algorithms, real experiments (`research/EXPERIMENT_LOG.md`), and technical knowledge tutorials (`research/KNOWLEDGE_NOTES/`).
- **Compute Status**:
  - GCP `GPUS_ALL_REGIONS = 0.0` (blocked for now); cached CPU Spot VM `myge-wam-gate1-cpu` stopped (`TERMINATED`).
  - **Google Colab Pro**: User is signed into Colab Pro and uploaded `myge_wam_colab_gpu_runner.ipynb` + `myge_wam_repo.tar.gz` in a browser tab (ready for `Ctrl+F9` to collect `GPU-EXP-001..004` CUDA latency & VRAM numbers!).
- **Recurring Schedule**: `01:30` & `06:30` local time (daemon crons; 45-min Work Unit mode).

## Verified Experimental Milestones (`EXP-000` .. `EXP-011` in `research/EXPERIMENT_LOG.md`)
- **EXP-005 (Flamingo-MoT Zero-Shock Gate)**: `step0_delta_l2 = 0.0000000`, `grad = 0.0928` (solves EXP-001 Softmax-denominator dilution).
- **EXP-007 & EXP-008 (`JointInferenceEngine` P07 KV-Prefill + P08 `aux_injection_start_layer`)**: **`max_abs_diff = 0.0`** across all `start_layer ∈ {0, 2, 4, 6}`, **`-88.6%`** step-0 shock at `start_layer=4`, **`1.49×–1.66×`** CPU speedup (`18×` 5B trunk / `22×` attn theory).
- **EXP-009 (LIBERO-Plus `active_views`)**: **`-33.33%`** frozen teacher calls (`3 → 2`), exact `0.0` / `visible=0` on right-wrist black tile.
- **EXP-010 (Real Pretrained `timm` DINOv2 `vit_small_patch14_dinov2.lvd142m`)**: Confirmed 33.3× inter-layer RMS growth; P0 fix lifted `pred_std_min` `0.4025 → 0.9043` (+2.25×) and `cos` `0.3078 → 0.3870` (+7.92 pp).
- **EXP-011 (Real Wan2.2 `precompute_freqs_cis_3d` + `rope_apply`, zero `slot_pe`)**: `wan_rope_spatial_3d` hit **`cos = 0.6494` (4.38× vs 1D `0.1482`!)** and **`-36.6%` MSE** (`1.062 → 0.673`).
- **Cloud PyTorch Gate**: **`254 passed, 0 failed` (14.50s)**; Local gate **`73` files `py_compile` PASS + `56` stdlib/E2E tests PASS**.
