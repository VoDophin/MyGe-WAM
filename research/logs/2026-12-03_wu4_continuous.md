# Work Unit WU-4 Log — Lab Notebook (`EXPERIMENT_LOG.md`), Flamingo-MoT Exact Zero-Shock Gate (`0.000000` Delta), `generate()` P07 KV-Prefill (`1.66×`, `0.0` Err), `252/252 PASS` & Knowledge Notes 04–05

- **Date**: 2026-12-03 11:59–13:17 +09:00
- **GCP Quota Check (`12:00`)**: `GPUS_ALL_REGIONS = 0.0` (provided step-by-step Billing Upgrade + `GPUS_ALL_REGIONS` + `us-central1` `PREEMPTIBLE_NVIDIA_L4_GPUS` application guide).

## Highlights & Real Verified Experimental Outcomes
1. **`W13-1` — Formal Experiment Lab Notebook (`research/EXPERIMENT_LOG.md`)**:
   - Created dedicated chronological experiment log recording `EXP-000` through `EXP-007` with exact commands, hardware, seeds, raw metrics, and root-cause analyses.
2. **`W13-2` — Solved EXP-001 Discovery: Flamingo-MoT Exact Zero-Shock Residual Gate (`action_aux_residual_gate`)**:
   - Implemented dual-branch decoupled Action attention `SDPA(Q_a, [K_v, K_a]) + tanh(beta_l) * SDPA(Q_a, K_aux)` across `mot_driver.py` (including `_step_checkpointed` and `run_action_with_cached_kv`), `joint_self_attn.py`, and all 5 aux specs (`R1` default `False`).
   - **EXP-005 Real PyTorch Proof**:
     - `none`: `step0_action_delta_l2 = 0.0459163`
     - `input_token_gate_only`: `step0_action_delta_l2 = 0.0434936` (Softmax denominator dilution!)
     - **`flamingo_mot_exact_residual_gate`**: **`step0_action_delta_l2 = 0.0000000`** (`max = 0.0`), **`step0_gate_grad_norm = 0.092799`** (stronger than input gate's `0.06916`!), smooth opening to `0.0276` in 15 steps!
3. **`W13-3` — Wired P07 `AuxKVCache` Auto Fast-Path into `BaseWAMArchitecture.generate()`**:
   - Added opt-in `use_aux_kv_prefill: bool = False` to `base.py:generate()`, seamlessly compatible with `action_aux_residual_gate=True`.
   - **EXP-007 Real PyTorch Proof**: 10-step `generate()` with non-zero Flamingo gate $\beta_l$ achieved **`max_abs_diff = 0.0`** and **`119.21 ms → 71.92 ms` (`1.66×` CPU speedup)**.
4. **`W13-4` — EXP-006 (Real Wan `precompute_freqs_cis_3d` + `rope_apply`) & Full `252/252` Cloud PyTorch Gate**:
   - Ran 33 test files on `myge-wam-gate1-cpu`: **`252 passed, 0 failed` in 8.01s**.
   - EXP-006 honestly showed random-init 256d `W_q, W_k` does not yet converge in 45 steps (`cos: 0.0225` vs `0.0111`), clarifying that `spatial_3d` RoPE's leverage relies on Wan2.2-5B's pretrained 3D-aligned `Q·K` heads (to be validated on GPU Stage 2).
   - Stopped `myge-wam-gate1-cpu` immediately after tests (`TERMINATED`).
5. **`W13-5` — Completed Technical Knowledge Handbook (5 Deep-Dives)**:
   - Added `04_training_infra_grad_ckpt_and_deploy.md` and `05_scientific_experiments_and_diagnosis.md` under `research/KNOWLEDGE_NOTES/`.
