# MyGe-WAM Unified Experiment & Research Dashboard

> Generated: `2026-12-03 06:44:25 UTC` (auto-compiled from live repository state — zero fabricated metrics).

## 1. Engineering & Verification Progress (`LEDGER.md`)

| Metric | Value |
|---|---|
| Total Atomic Tasks | **76** |
| `DONE` | **73** (96.1% overall / **100.0%** of non-GPU tasks) |
| `READY` / `IN_PROGRESS` | 0 (None) |
| `NEEDS_GPU` (Code Ready, Awaiting GPU) | **3** (G1-2, G1-3, G2-1) |
| `BLOCKED` | 0 |

## 2. Recorded Experiment Registry (`experiment_registry.csv`)

- **Recorded runs**: 4 (stages: `{"HIST": 4}`)
- **Reference B0 Clean SR**: `88.9%`
- **Best Recorded Aux Arm**: `HIST-LV0-depth-both-s20k-seed42` = `78.6%` (Δ vs B0 = `-10.30 pp`)

| Run ID | Stage | Arm | Steps | `λ_vid` | `λ_aux` | Noise | Clean SR | OOD SR | Latency (ms) |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| `HIST-B0-baseline-both-s30k-seed42` | HIST | `B0` | 30000 | 1.0 | 0.00 | `none` | 88.90% | TBD | TBD |
| `HIST-LV0-depth-both-s20k-seed42` | HIST | `LV0` | 20000 | 0.0 | 0.10 | `step` | 78.60% | TBD | TBD |
| `HIST-Flow-cotracker-s60k-seed42` | HIST | `flow` | 60000 | 0.0 | 0.10 | `off` | 73.50% | TBD | TBD |
| `HIST-DINO-dinov3-both-s20k-seed42` | HIST | `dino` | 20000 | 0.0 | 0.10 | `step` | 48.70% | TBD | TBD |

## 3. Paper & Experiment Asset Readiness (12/12)

| Asset | Path | Status |
|---|---|---|
| Paper LaTeX Skeleton (`main.tex`) | `research/paper/main.tex` | ✅ READY |
| Paper Draft Sections (§1–§5 + Checklist) | `research/PAPER_DRAFT_SECTIONS.md` | ✅ READY |
| Verified BibTeX (`references.bib`) | `research/references.bib` | ✅ READY |
| Table Exporter (`export_latex_tables.py`) | `scripts/export_latex_tables.py` | ✅ READY |
| SVG Figure Generator (`plot_repr_diagnostics.py`) | `scripts/plot_repr_diagnostics.py` | ✅ READY |
| Failure Taxonomy Plotter (`failure_taxonomy_summary.py`) | `scripts/failure_taxonomy_summary.py` | ✅ READY |
| Causal Probe CLI (`probe_aux_reliance.py`) | `scripts/probe_aux_reliance.py` | ✅ READY |
| Latency Benchmarker (`benchmark_inference_latency.py`) | `scripts/benchmark_inference_latency.py` | ✅ READY |
| Stage 0 Automated Sweep (`run_stage0_eval_sweep.sh`) | `scripts/run_stage0_eval_sweep.sh` | ✅ READY |
| Stage 1 Watchdog (`stage1_watchdog.py`) | `scripts/stage1_watchdog.py` | ✅ READY |
| Stage 4 LIBERO-Plus Runner (`run_stage4_libero_plus_eval.sh`) | `scripts/run_stage4_libero_plus_eval.sh` | ✅ READY |
| Colab Turnkey GPU Notebook | `research/notebooks/myge_wam_gate1_colab.ipynb` | ✅ READY |
