# MyGe-WAM Session Resume Brief (CONTEXT.md)

> **READ THIS + `research/HANDOFF.md` + `research/LEDGER.md` + `research/EXPERIMENT_LOG.md` FIRST AT THE START OF EVERY WAVE.**
> Long-horizon governance & experiment blueprint: `research/CHARTER.md`, `research/TASK_CONSTRAINTS.md`, `research/EXPERIMENT_PLAN.md`.

- **Workspace**: `D:\vla-repr-main` (Windows local dev; lab GPU servers off-limits until human authorizes in `HANDOFF.md`)
- **Shared Repo (`origin`)**: `https://github.com/VoDophin/MyGe-WAM`
- **Upstream Reference**: `https://github.com/KarasuAk1/vla-repr`
- **Active Branch**: `agent/autonomous` (keep personal note `结论.md` untracked & untouched)
- **Last Completed Wave**: **WU-4 (2026-12-03 11:59–13:17 — `EXPERIMENT_LOG.md`, Flamingo-MoT Exact `0.0` Zero-Shock Gate, `generate()` P07 KV-Prefill, `252/252 PASS`, Knowledge Notes 04–05!)**
- **Human Focus Directive**: **PAUSE all paper/LaTeX writing** until real GPU experimental data lands. Focus 100% on core architecture, algorithms, bug audits, real PyTorch experiments (`research/EXPERIMENT_LOG.md`), and technical knowledge guides (`research/KNOWLEDGE_NOTES/`).
- **GCP Project**: `project-ee47e65e-e3f6-4559-b5f` (`us-central1-a`, `GPUS_ALL_REGIONS=0` rechecked 12:00; user applying in Console; `myge-wam-gate1-cpu` stopped)
- **Recurring Schedule**: `01:30` & `06:30` local time (daemon crons; **45-minute Work Unit continuous mode**)

## Key Verified Outcomes Through WU-4
1. **Formal Lab Notebook**: `research/EXPERIMENT_LOG.md` logs every real executed experiment (`EXP-000`..`EXP-007`) with raw JSON evidence in `research/reports/`.
2. **EXP-005 (Flamingo-MoT Exact Zero-Shock Gate)**: Solved EXP-001 Softmax-denominator dilution (`0.0459` / `0.0435` → **`0.0000000`** exact zero shock, `step0_gate_grad_norm = 0.0928`, works under `use_gradient_checkpointing=True`).
3. **EXP-007 (`generate()` P07 Aux-KV Prefill)**: Wired into `BaseWAMArchitecture.generate(..., use_aux_kv_prefill=True)` — **`max_abs_diff = 0.0`** even with non-zero Flamingo gate, **`1.66×`** real CPU speedup (`18.0×` 5B trunk / `22.0×` chunk attn theory).
4. **Cloud PyTorch Gate**: **`252 passed, 0 failed` (8.01s)** on `myge-wam-gate1-cpu` (VM stopped).
5. **5 Technical Knowledge Notes**: `research/KNOWLEDGE_NOTES/01..05.md` + `README.md`.
6. **Host Git**: Official `MinGit 2.56.1.windows.2` installed at `C:\Users\26948\AppData\Local\Programs\MinGit\cmd` and in User `PATH`.

## Next Priorities (`WU-5` & GPU Unlock)
- **Once GCP `GPUS_ALL_REGIONS >= 1`**: Immediately launch 1×L4 Spot VM to run Stage 0 (`E0.1`–`E0.4`) + Step-0 gradient calibration (`G1-3`) + 50-step real Wan2.2-5B smoke test!
- **While waiting for GPU (`WU-5` ideas)**:
  1. Add `aux_injection_start_layer` (e.g. skip layers `0..13` where aux tokens are unsupervised) + test causal sensitivity (`EXP-008`).
  2. Wire `use_aux_kv_prefill` cleanly into `configs/deploy.yaml` & `openwam/deploy/engine.py` (`JointInferenceEngine`) so deployment servers can toggle it via CLI/YAML.
  3. Add Knowledge Note #06 (`06_cotracker3_da3_dinov3_vjepa_teachers.md` — deep dive into the 4 frozen vision foundation teachers' internal architectures).
