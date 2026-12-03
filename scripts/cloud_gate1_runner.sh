#!/usr/bin/env bash
# =============================================================================
# MyGe-WAM Cloud / GPU Turnkey Gate-1 Verification Runner
#
# Runs Gate 1 from research/TASK_CONSTRAINTS.md on any Linux GPU VM (GCP / Colab /
# lab node):
#   1. Environment & CUDA sanity check
#   2. Zero-dependency local verification gate (scripts/verify_local.py)
#   3. Focused MyGe-WAM & aux-stream PyTorch test suite
#   4. Full OpenWAM test suite (pytest tests/ -q)
#   5. Optional: step-0 trunk grad-norm calibration (when RUN_CALIBRATION=1)
#   6. Optional: safe auto-shutdown (when AUTO_SHUTDOWN=1) to prevent cloud cost leak
#
# Usage:
#   bash scripts/cloud_gate1_runner.sh
#   AUTO_SHUTDOWN=1 bash scripts/cloud_gate1_runner.sh
#   FULL_SUITE=0 bash scripts/cloud_gate1_runner.sh   # fast focused pytest only
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python3}"
FULL_SUITE="${FULL_SUITE:-1}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
LOG_DIR="${LOG_DIR:-research/logs/cloud_gate1}"
TS="$(date +%Y%m%d-%H%M%S)"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/gate1_${TS}.log"

cleanup_and_maybe_shutdown() {
    local exit_code=$?
    echo "[Gate-1] Finished with exit_code=${exit_code} at $(date -Iseconds)" | tee -a "${LOG_FILE}"
    if [[ "${AUTO_SHUTDOWN}" == "1" ]]; then
        echo "[Gate-1] AUTO_SHUTDOWN=1 -> scheduling host shutdown in 2 minutes to protect cloud budget." | tee -a "${LOG_FILE}"
        sudo shutdown -h +2 "MyGe-WAM Gate-1 finished (exit=${exit_code})" || true
    fi
    exit "${exit_code}"
}
trap cleanup_and_maybe_shutdown EXIT

{
    echo "============================================================"
    echo "MyGe-WAM Gate-1 Runner | host=$(hostname) | ts=${TS}"
    echo "============================================================"

    echo "[Step 1/4] GPU & Python environment check"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "(no GPU detected)"
    "${PYTHON_BIN}" check_env.py || true

    echo "[Step 2/4] Local stdlib gate (scripts/verify_local.py)"
    "${PYTHON_BIN}" scripts/verify_local.py

    echo "[Step 3/4] Focused MyGe-WAM & aux-stream PyTorch tests"
    "${PYTHON_BIN}" -m pytest -q \
        tests/test_aux_p0_fixes.py \
        tests/test_aux_probe.py \
        tests/test_multiview_canvas.py \
        tests/test_spatial_3d_rope.py \
        tests/test_gemo_group.py \
        tests/test_analyze_robotwin_repr.py \
        tests/test_depth_group_distill.py \
        tests/test_depth_group_first_frame.py \
        tests/test_depth_group_mask.py \
        tests/test_depth_group_query_stream.py \
        tests/test_depth_group_runtime.py \
        tests/test_flow_group.py \
        tests/test_flow_group_integration.py \
        tests/test_dino_group.py

    if [[ "${FULL_SUITE}" == "1" ]]; then
        echo "[Step 4/4] Full OpenWAM test suite"
        "${PYTHON_BIN}" -m pytest tests/ -q
    else
        echo "[Step 4/4] Skipped full suite (FULL_SUITE=0)"
    fi

    echo "[Gate-1] ALL CHECKS PASSED!"
} 2>&1 | tee "${LOG_FILE}"
