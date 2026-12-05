# MyGe-WAM Session Resume Brief (CONTEXT.md)

> **READ THIS + `research/HANDOFF.md` + `research/LEDGER.md` + `research/EXPERIMENT_LOG.md` FIRST AT THE START OF EVERY WAVE.**

- **Workspace**: `D:\vla-repr-main` (Windows local dev) + **Authorized GPU Host**: `Host lyouyou` (`liujiarui@172.30.1.244`)
- **ABSOLUTE L0 GPU HOST STORAGE REDLINE (严禁越界！)**: On **ANY** user GPU host (`lyouyou` / `172.30.1.244` or any future host), **NEVER write ANY file/cache/temp/log to `/`, `/tmp`, or `$HOME` (`/home/liujiarui`)!** ALL files, checkouts, tmp, caches (`TMPDIR`, `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `WANDB_DIR`, `PYTHONPYCACHEPREFIX`), checkpoints, and logs MUST strictly reside under `/data/`! Local Windows large datasets go strictly in `E:\Data`.
- **ABSOLUTE L0 PROCESS SAFETY REDLINE (严禁越界！)**: **NEVER kill processes started by other users** (no `pkill`/`killall`; only manage PIDs explicitly spawned & logged by our own `/data/liujiarui/myge_wam/pids/` scripts, and only use genuinely idle GPUs with 0 processes!).
- **Shared Repo (`origin`)**: `https://github.com/VoDophin/MyGe-WAM` (host `MinGit 2.56.1` installed at `C:\Users\26948\AppData\Local\Programs\MinGit\cmd`)
- **Upstream Reference**: `https://github.com/KarasuAk1/vla-repr`
- **Last Completed Wave**: **WU-6 (2026-12-03 19:16–19:48 — 3 Real Tooling Bugfixes, P07 Batched Best-of-4 `5.58×` Real / `72×` 5B Trunk, `260/260 PASS`, `EXP-012..014`, Knowledge Note #09!)**
- **Human Directives**:
  - **All-Day Continuous Mode** (2026-12-03 19:16): Old `01:30`/`06:30` crons cancelled; operate continuously all day in 45-min Work Units.
  - **PAUSE all paper/LaTeX writing** until real GPU experimental data lands. Focus 100% on core architecture, algorithms, bug audits, real PyTorch experiments (`research/EXPERIMENT_LOG.md`), and technical knowledge guides (`research/KNOWLEDGE_NOTES/`).
- **Compute Status**:
  - GCP `GPUS_ALL_REGIONS = 0.0`; cached CPU Spot VM `myge-wam-gate1-cpu` stopped (`TERMINATED`).
  - Colab Pro browser subagent (`Model="flash"`) hit `unknown model key MODEL_PLACEHOLDER_M530: model not found` — awaiting human confirmation before switching browser subagent model to `inherit` (or human running [colab_selfcontained_cuda_bench.py](scripts/colab_selfcontained_cuda_bench.py) directly).

## Verified Experimental Milestones (`EXP-000` .. `EXP-014` in `research/EXPERIMENT_LOG.md`)
- **EXP-005 (Flamingo-MoT Zero-Shock Gate)**: `step0_delta_l2 = 0.0000000`, `grad = 0.0928`.
- **EXP-008 (`JointInferenceEngine` P07 KV-Prefill + P08 `aux_injection_start_layer`)**: `max_abs_diff = 0.0`, `-88.6%` shock at `L_start=4`.
- **EXP-009 (LIBERO-Plus `active_views`)**: `-33.33%` frozen teacher calls (`3 → 2`), exact `0.0` / `visible=0` on right-wrist black tile.
- **EXP-010 (Real Pretrained `timm` DINOv2)**: `pred_std_min 0.4025 → 0.9043` (+2.25×), `cos 0.3078 → 0.3870` (+7.92 pp).
- **EXP-011 (Real Wan2.2 `precompute_freqs_cis_3d` + `rope_apply`, zero `slot_pe`)**: `wan_rope_spatial_3d` **`cos = 0.6494` (4.38× vs 1D `0.1482`!)**, `-36.6%` MSE.
- **EXP-012 (Causal Probe + P07 KV)**: Full vs P07 KV attention mass diff **`0.0`**; clean view-area scaling on counterfactual interventions.
- **EXP-013 (P07 Batched Best-of-4)**: **`412.45ms → 73.88ms` (`5.58×` real CPU speedup!)**, `max_abs_diff = 2.4e-7`, **`72.0×`** theoretical 5B trunk reduction!
- **EXP-014 (Step-0 Grad Calibration)**: Fixed fatal `noisy_actions=None` crash; measured real `GeMo-WAM` ratio `4.48 →` recommended `loss_scale=0.05586`.
- **Cloud PyTorch Gate**: **`260 passed, 0 failed` (8.56s)**; Local gate **`77` files `py_compile` PASS + `61` stdlib/E2E tests PASS + `43/43` docs**.
