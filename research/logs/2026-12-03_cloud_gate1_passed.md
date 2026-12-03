# Cloud Gate-1 Verification Log (GCP `myge-wam-gate1-cpu`)

- **Date**: 2026-12-03 03:02–03:18 (Local Time)
- **GCP Project**: `project-ee47e65e-e3f6-4559-b5f` (`us-central1-a`)
- **Instance**: `myge-wam-gate1-cpu` (`e2-standard-4` Spot, `--max-run-duration=2h`, `--instance-termination-action=STOP`)
- **Runtime**: ~16 minutes total (including PyTorch CPU + dependency setup), immediately stopped upon completion (~$0.01 compute cost!).

## Real Bug Caught by Cloud PyTorch Testing
- `configs/model/flow_group.yaml`: Unquoted `inference_noise_mode: off` was parsed by PyYAML (YAML 1.1) as boolean `False` instead of string `"off"`.
- **Fix applied & re-verified**: Quoted `inference_noise_mode: "off"` in `configs/model/flow_group.yaml` and updated `scripts/verify_local.py`.

## Final Verified PyTorch Test Evidence
1. **Local Stdlib Gate (`scripts/verify_local.py`)**: `39` Python files `py_compile` PASS + `29` pure-stdlib unit tests PASS + `18/18` Research OS docs PASS.
2. **Focused 19-File MyGe-WAM & Aux-Stream PyTorch Suite**:
   - **`159 passed, 0 failed`** in `5.98s`
   - Covered real PyTorch forward/backward tests for:
     - `test_aux_p0_fixes.py` (`lv1` full-video + aux loss, DINO all-layer VICReg + target LayerNorm, YAML & launcher parity)
     - `test_aux_probe.py` (`AuxAttentionRecorder` + `AuxInterventionContext` zero/shuffle/view_zero)
     - `test_aux_verifier.py` (vectorized Torch cross-layer consistency)
     - `test_multiview_canvas.py` (zero cross-seam leakage split/reassemble + per-view motion weights)
     - `test_spatial_3d_rope.py` (Wan2.2 3D complex RoPE `(22, 21, 21)`)
     - `test_gemo_group.py` (shared 480-slot dual-head DA3+CoTracker3 backprop + `lv1` train / `eval()` 1-frame fast inference contraction)
     - All upstream `test_depth_group_*.py`, `test_flow_group*.py`, `test_dino_group.py` (zero regressions!).
3. **Full OpenWAM Suite (`pytest tests/ -q --ignore=tests/docker`)**:
   - **`2,228 passed, 0 failed, 28 skipped`** (28 skipped = CUDA/weights/labtasker-only tests; the 9 initial `.sh` `os.X_OK` checks from Windows zip packaging all passed `15/15` immediately after `chmod +x`).
4. **Cost Control**: Instance `myge-wam-gate1-cpu` stopped immediately via `gcloud compute instances stop --async --quiet`.
