#!/usr/bin/env bash
# =============================================================================
# Stage-0 Automated Evaluation Sweep Runner (E0.2 Inference Noise + E0.3 OOD)
#
# Sweeps ``inference_noise_mode in {step, fixed, off}`` (and/or ``demo_clean`` vs
# ``demo_randomized``) on an existing OpenWAM checkpoint directory using:
#   1. scripts/patch_ckpt_inference_noise.py (auto-backup + safe YAML 1.1 quoting + restore trap)
#   2. scripts/deploy.py policy server (per noise mode)
#   3. benchmarks/robotwin/multi_eval.sh (Dev-10 by default, or "all" for Full-50)
#   4. scripts/harvest_robotwin_results.py + analyze_robotwin_repr.py + plot_repr_diagnostics.py
#
# Usage (on a GPU eval node with ROBOTWIN_PATH and ROBOTWIN_PYTHON set)::
#
#   CKPT_DIR=/data/ganzhiwen/openwam_eval/ckpt_lv0_orig \
#   ARM_NAME=LV0 \
#   MODES="step fixed off" \
#   DOMAINS="demo_clean demo_randomized" \
#   TASKS="research/dev10_tasks.txt" \
#   bash scripts/run_stage0_eval_sweep.sh
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

CKPT_DIR="${CKPT_DIR:?Set CKPT_DIR to a saved checkpoint directory}"
ARM_NAME="${ARM_NAME:-$(basename "${CKPT_DIR}")}"
MODES="${MODES:-step fixed off}"
DOMAINS="${DOMAINS:-demo_clean demo_randomized}"
TASKS="${TASKS:-research/dev10_tasks.txt}"
PORT="${PORT:-8848}"
GPU_ID="${GPU_ID:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ROBOTWIN_PATH="${ROBOTWIN_PATH:?Set ROBOTWIN_PATH to the RoboTwin repo root}"
OUT_DIR="${OUT_DIR:-research/reports/stage0_${ARM_NAME}_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "${OUT_DIR}"

SERVER_PID=""
cleanup() {
    if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "[Stage-0] Stopping policy server pid=${SERVER_PID}"
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
    if [[ -f "${CKPT_DIR}/config.yaml.orig" ]]; then
        echo "[Stage-0] Restoring original ${CKPT_DIR}/config.yaml"
        "${PYTHON_BIN}" scripts/patch_ckpt_inference_noise.py --ckpt-dir "${CKPT_DIR}" --restore || true
    fi
}
trap cleanup EXIT

HARVEST_ARGS=()

for mode in ${MODES}; do
    echo "============================================================"
    echo "[Stage-0] Sweeping arm=${ARM_NAME} inference_noise_mode=${mode}"
    echo "============================================================"
    "${PYTHON_BIN}" scripts/patch_ckpt_inference_noise.py --ckpt-dir "${CKPT_DIR}" --mode "${mode}"

    # Launch policy server for this patched noise mode
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" scripts/deploy.py \
        --ckpt-dir "${CKPT_DIR}" \
        --port "${PORT}" \
        > "${OUT_DIR}/server_${mode}.log" 2>&1 &
    SERVER_PID=$!

    # Wait briefly for WebSocket server port readiness
    sleep 15

    for domain in ${DOMAINS}; do
        TAG="${ARM_NAME}_${mode}_${domain}"
        echo "[Stage-0] Running multi_eval.sh: domain=${domain} tag=${TAG} tasks=${TASKS}"
        bash benchmarks/robotwin/multi_eval.sh \
            -m "${domain}" \
            -n "${TAG}" \
            -d "${CKPT_DIR}" \
            --port "${PORT}" \
            -g "${GPU_ID}" \
            "${TASKS}"
        HARVEST_ARGS+=(--spec "${ARM_NAME}_${mode}:${domain}:${ROBOTWIN_PATH}/eval_result:${TAG}")
    done

    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
done

echo "[Stage-0] Harvesting & analyzing all sweep outcomes -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/harvest_robotwin_results.py \
    "${HARVEST_ARGS[@]}" \
    --baseline "${ARM_NAME}_step" \
    --taxonomy-json research/robotwin_dev10_taxonomy.json \
    --output-csv "${OUT_DIR}/episodes.csv" \
    --audit-json "${OUT_DIR}/audit.json" \
    --analyze-md "${OUT_DIR}/diagnostic.md" \
    --task-table-csv "${OUT_DIR}/task_table.csv"

"${PYTHON_BIN}" scripts/plot_repr_diagnostics.py radar \
    --input "${OUT_DIR}/episodes.csv" \
    --domain demo_clean \
    --output "${OUT_DIR}/fig1_radar_clean.svg"

echo "[Stage-0] Done! Reports saved under ${OUT_DIR}"
