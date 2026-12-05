#!/usr/bin/env bash
# L0-Compliant Phase-3 Training Launcher: B0 Warm-Start -> GeMo-WAM on `lyouyou` (<= 4 idle RTX 5090s).
#
# Strict L0 Redlines Enforced:
#   1. Sources `scripts/lyouyou_env.sh` -> ZERO writes to `/`, `/tmp`, `$HOME`, or `/data/ganzhiwen`.
#   2. Picks ONLY genuinely idle GPUs (0 compute apps, <500 MiB used), capped strictly at <= 4 GPUs.
#   3. Adjusts `gradient_accumulation_steps` automatically so effective batch size stays 16
#      (e.g. 4 GPUs -> grad_accum=4, 2 GPUs -> grad_accum=8, 1 GPU -> grad_accum=16).
#   4. Never kills any process not spawned by this script.
#
# Usage:
#   bash scripts/run_lyouyou_train_gemo_from_b0.sh --max-gpus 4 --max-steps 6000 --variant clean_50

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/lyouyou_env.sh"

MAX_GPUS="4"
EXPLICIT_GPUS=""
MAX_STEPS="6000"
VARIANT="clean_50"
SAVE_STEPS="1500"
EXPERIMENT="robotwin_gemo_from_b0_5090"
DETACH="true"
RUN_NAME="gemo_from_b0_5090_$(date +%Y%m%d_%H%M%S)"
EXTRA_OVERRIDES=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --max-gpus) MAX_GPUS="$2"; shift 2 ;;
        --gpus) EXPLICIT_GPUS="$2"; shift 2 ;;
        --max-steps) MAX_STEPS="$2"; shift 2 ;;
        --variant) VARIANT="$2"; shift 2 ;;
        --save-steps) SAVE_STEPS="$2"; shift 2 ;;
        --experiment) EXPERIMENT="$2"; shift 2 ;;
        --run-name) RUN_NAME="$2"; shift 2 ;;
        --foreground) DETACH="false"; shift 1 ;;
        --) shift; EXTRA_OVERRIDES+=("$@"); break ;;
        *) EXTRA_OVERRIDES+=("$1"); shift ;;
    esac
done

# Hard cap at 4 GPUs per user directive
if (( MAX_GPUS > 4 )); then
    MAX_GPUS=4
fi

if [[ -n "${EXPLICIT_GPUS}" ]]; then
    IDLE_GPUS="${EXPLICIT_GPUS}"
else
    IDLE_GPUS="$(pick_idle_gpus "${MAX_GPUS}")"
fi
IFS=',' read -ra GPU_ARR <<< "${IDLE_GPUS}"
NUM_GPUS="${#GPU_ARR[@]}"
if (( NUM_GPUS < 1 || NUM_GPUS > 4 )); then
    echo "[L0 SAFETY] Invalid idle GPU count: ${NUM_GPUS}" >&2
    exit 1
fi

# Preserve effective batch size 16 across 1/2/4 idle GPUs
GRAD_ACCUM=$(( 16 / NUM_GPUS ))
if (( GRAD_ACCUM < 1 )); then
    GRAD_ACCUM=1
fi

OUT_DIR="${MYGE_WAM_ROOT}/outputs/train/${RUN_NAME}"
LOG_FILE="${MYGE_WAM_ROOT}/logs/train_${RUN_NAME}.log"
mkdir -p "${OUT_DIR}"

if git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    GIT_COMMIT="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    GIT_BRANCH="$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
    GIT_DIRTY="$( (git -C "${REPO_ROOT}" status --porcelain 2>/dev/null || true) | wc -l | tr -d ' ' )"
else
    GIT_COMMIT="$(cat "${REPO_ROOT}/.git_commit" 2>/dev/null || echo unknown)"
    GIT_BRANCH="synced"
    GIT_DIRTY="0"
fi
cat > "${OUT_DIR}/run_manifest.json" <<EOF
{
  "run_name": "${RUN_NAME}",
  "timestamp": "$(date -Is)",
  "git_commit": "${GIT_COMMIT}",
  "git_branch": "${GIT_BRANCH}",
  "git_dirty": ${GIT_DIRTY},
  "experiment": "${EXPERIMENT}",
  "variant": "${VARIANT}",
  "max_steps": ${MAX_STEPS},
  "save_steps": ${SAVE_STEPS},
  "gpus": "${IDLE_GPUS}",
  "grad_accum": ${GRAD_ACCUM},
  "extra_overrides": "${EXTRA_OVERRIDES[*]:-}"
}
EOF

export CUDA_VISIBLE_DEVICES="${IDLE_GPUS}"
export PYTHONNOUSERSITE=1
export PATH="${MYGE_WAM_ROOT}/bin:${MYGE_WAM_ROOT}/deps/py_pkgs/bin:${PATH}"
export PYTHONPATH="${REPO_ROOT}:${MYGE_WAM_ROOT}/deps/da3/src:${MYGE_WAM_ROOT}/deps/co-tracker:${MYGE_WAM_ROOT}/deps/py_pkgs:${PYTHONPATH:-}"
export TORCH_EXTENSIONS_DIR="${MYGE_WAM_ROOT}/cache/torch_extensions"
if [[ -d /usr/local/cuda-12.8 ]]; then
    export CUDA_HOME="/usr/local/cuda-12.8"
    export PATH="/usr/local/cuda-12.8/bin:${PATH}"
fi
export DS_SKIP_CUDA_CHECK=1
mkdir -p "${TORCH_EXTENSIONS_DIR}"
export WANDB_MODE=disabled

echo "================================================================"
echo "[Phase-3 B0 -> GeMo-WAM Training] run=${RUN_NAME}"
echo "  idle_gpus=${IDLE_GPUS} (count=${NUM_GPUS}, hard cap=4)"
echo "  bs=1/gpu, grad_accum=${GRAD_ACCUM} (effective bs=$((NUM_GPUS * GRAD_ACCUM)))"
echo "  variant=${VARIANT} max_steps=${MAX_STEPS} save_steps=${SAVE_STEPS}"
echo "  output_path=${OUT_DIR}"
echo "  log=${LOG_FILE}"
echo "================================================================"

cd "${REPO_ROOT}"
MASTER_PORT="$((29500 + (RANDOM % 500)))"
PID_FILE="${MYGE_WAM_ROOT}/pids/train_${RUN_NAME}.pid"

CMD=(
    "${OPENWAM_PYTHON_RO}"
    -m torch.distributed.run
    --nproc_per_node="${NUM_GPUS}"
    --master_port="${MASTER_PORT}"
    scripts/train.py
    +experiment="${EXPERIMENT}"
    dataloader.variant="${VARIANT}"
    training.max_steps="${MAX_STEPS}"
    training.save_steps="${SAVE_STEPS}"
    training.gradient_accumulation_steps="${GRAD_ACCUM}"
    training.output_path="${OUT_DIR}"
    project.wandb.run_name="${RUN_NAME}"
    "${EXTRA_OVERRIDES[@]}"
)

if [[ "${DETACH}" == "true" ]]; then
    nohup setsid "${CMD[@]}" > "${LOG_FILE}" 2>&1 < /dev/null &
    TRAIN_PID=$!
    echo "${TRAIN_PID}" > "${PID_FILE}"
    echo "[DETACHED] Launched own torchrun PID=${TRAIN_PID} (pidfile=${PID_FILE})"
    echo "  tail -f ${LOG_FILE}"
else
    "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
fi
