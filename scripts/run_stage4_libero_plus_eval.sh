#!/usr/bin/env bash
# Stage 4 Cross-Embodiment Generalization Sweep on LIBERO-Plus (7 Perturbation Axes).
#
# Evaluates one or more OpenWAM checkpoints (e.g. B0, LV0, GeMo-WAM, V-JEPA)
# through the canonical ``benchmarks/libero-plus/run_eval.sh`` entrypoint,
# preserving LIBERO-Plus's 2-camera (head + left wrist, black right tile)
# protocol and 7 perturbation categories:
#   Objects Layout, Camera Viewpoints, Robot Initial States,
#   Language Instructions, Light Conditions, Background Textures, Sensor Noise.
#
# Usage:
#   # Dry-run preview (prints exact commands without launching GPUs):
#   DRY_RUN=1 bash scripts/run_stage4_libero_plus_eval.sh \
#       B0=/path/to/b0_ckpt:checkpoint_step_10690.safetensors \
#       GeMo=/path/to/gemo_ckpt:checkpoint_step_10690.safetensors
#
#   # Real execution on GPUs 0,1:
#   GPUS=0,1 REPLICAS_PER_GPU=2 \
#   LIBERO_PLUS_PATH=/path/to/LIBERO-plus \
#   LIBERO_PLUS_PYTHON=/path/to/envs/libero-plus/bin/python \
#   SERVER_PYTHON=/path/to/envs/openwam/bin/python \
#       bash scripts/run_stage4_libero_plus_eval.sh \
#       B0=/path/to/b0_ckpt:checkpoint_step_10690.safetensors \
#       GeMo=/path/to/gemo_ckpt:checkpoint_step_10690.safetensors
#
# Notes:
#   - Supports passing extra ``run_all_suites.py`` args via ``EXTRA_ARGS``
#     (e.g., ``EXTRA_ARGS="--suites spatial object goal long --resume-superset"``).
#   - Never modifies checkpoints or benchmark scoring code.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRY_RUN="${DRY_RUN:-0}"
GPUS="${GPUS:-0}"
REPLICAS_PER_GPU="${REPLICAS_PER_GPU:-1}"
BASE_PORT="${BASE_PORT:-8920}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/stage4_libero_plus}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [[ $# -lt 1 ]]; then
    echo "Usage: bash scripts/run_stage4_libero_plus_eval.sh ARM=CKPT_DIR:CKPT_NAME [...]" >&2
    exit 2
fi

mkdir -p "${OUT_ROOT}"
MANIFEST="${OUT_ROOT}/stage4_manifest.tsv"
printf "arm\tckpt_dir\tckpt_name\toutput_dir\tstatus\n" > "${MANIFEST}"

idx=0
for spec in "$@"; do
    if [[ "${spec}" != *=*:* ]]; then
        echo "[ERROR] Invalid arm spec '${spec}'. Expected ARM=CKPT_DIR:CKPT_NAME" >&2
        exit 2
    fi
    ARM="${spec%%=*}"
    REST="${spec#*=}"
    CKPT_DIR="${REST%:*}"
    CKPT_NAME="${REST##*:}"
    RUN_TAG="stage4_${ARM}_$(date +%Y%m%d_%H%M%S)"
    ARM_OUT="${OUT_ROOT}/${ARM}"
    PORT=$((BASE_PORT + idx * 20))
    idx=$((idx + 1))

    echo "================================================================"
    echo "[Stage 4 LIBERO-Plus] arm=${ARM} port=${PORT} gpus=${GPUS}"
    echo "  ckpt_dir  = ${CKPT_DIR}"
    echo "  ckpt_name = ${CKPT_NAME}"
    echo "  out_dir   = ${ARM_OUT}"
    echo "================================================================"

    CMD=(
        bash "${REPO_ROOT}/benchmarks/libero-plus/run_eval.sh"
        "${CKPT_DIR}"
        "${CKPT_NAME}"
    )
    if [[ -n "${EXTRA_ARGS}" ]]; then
        # shellcheck disable=SC2206
        CMD+=(${EXTRA_ARGS})
    fi

    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "[DRY_RUN] GPUS=${GPUS} REPLICAS_PER_GPU=${REPLICAS_PER_GPU} BASE_PORT=${PORT} RUN_TAG=${RUN_TAG} OUTPUT_DIR=${ARM_OUT} ${CMD[*]}"
        printf "%s\t%s\t%s\t%s\tDRY_RUN\n" "${ARM}" "${CKPT_DIR}" "${CKPT_NAME}" "${ARM_OUT}" >> "${MANIFEST}"
    else
        GPUS="${GPUS}" \
        REPLICAS_PER_GPU="${REPLICAS_PER_GPU}" \
        BASE_PORT="${PORT}" \
        RUN_TAG="${RUN_TAG}" \
        OUTPUT_DIR="${ARM_OUT}" \
            "${CMD[@]}"
        printf "%s\t%s\t%s\t%s\tDONE\n" "${ARM}" "${CKPT_DIR}" "${CKPT_NAME}" "${ARM_OUT}" >> "${MANIFEST}"
    fi
done

echo "[Stage 4 LIBERO-Plus] Manifest written to ${MANIFEST}"
