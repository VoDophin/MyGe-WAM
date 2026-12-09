#!/usr/bin/env bash
# L0-Compliant Stage-0 Real RoboTwin 2.0 Evaluation Runner for `lyouyou` (8x RTX 5090).
#
# Strict L0 Redlines Enforced:
#   1. ZERO writes to `/`, `/tmp`, `/home/liujiarui`, or `/data/ganzhiwen`!
#      - Creates a read-only symlink shadow of the checkpoint inside `/data/liujiarui/myge_wam/ckpt_shadow/`
#        (only copying the 3 KB `config.yaml` when patching `inference_noise_mode`).
#      - Creates a read-only symlink shadow of RoboTwin inside `/data/liujiarui/myge_wam/robotwin_shadow/`
#        whose `eval_result/` points to `/data/liujiarui/myge_wam/outputs/eval_result/`.
#      - Sources `scripts/lyouyou_env.sh` so ALL temp & cache env vars live under `/data/liujiarui/myge_wam/`.
#   2. NEVER kills any process not spawned by this script! Exact server PID is saved to
#      `/data/liujiarui/myge_wam/pids/srv_<tag>_<port>.pid` and cleaned up on EXIT.
#   3. ONLY binds genuinely idle GPUs via `pick_idle_gpus` (0 running processes, max 4 cap).
#
# Usage (on lyouyou):
#   bash /data/liujiarui/myge_wam/repo/scripts/run_lyouyou_stage0_shadow_eval.sh \
#       --arm LV0 --noise-mode fixed --mode demo_clean --episodes 10 --tasks adjust_bottle,lift_pot
#
#   # Also supports `--best-of-k 4` or `--mode demo_randomized` or `--arm B0`!

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/lyouyou_env.sh"

ARM="LV0"                 # B0 | LV0 | CUSTOM (when --ckpt-dir is set)
CUSTOM_CKPT_DIR=""        # Optional explicit checkpoint directory (e.g. trained GeMo-WAM run dir)
CKPT_NAME=""              # Optional explicit checkpoint filename (e.g. checkpoint_step_2400.safetensors)
NOISE_MODE="unchanged"    # unchanged | step | fixed | off
MODE="demo_clean"         # demo_clean | demo_randomized
EPISODES="10"
TASKS="adjust_bottle"
BEST_OF_K="1"
AUX_KV_PREFILL="false"
AUX_EVAL_COMPILE="false"
OFFLOAD_TEXT_ENCODER="auto"  # auto | true | false (auto=true when SRV_GPU==SIM_GPU)
ACTION_SEES_FUTURE_VIDEO="unchanged"  # unchanged | true | false (shadow config override)
FAST_FIRST_FRAME="unchanged"          # unchanged | true | false (shadow config override)
AUX_GATE_SCALE="unchanged"            # unchanged | float (e.g. 0.25 test-time Flamingo gate calibration)
LORA_SCALE="unchanged"                # unchanged | float (scales lora.alpha = rank * LORA_SCALE)
PORT="8960"
SRV_GPU=""
SIM_GPU=""
TAG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arm) ARM="$2"; shift 2 ;;
        --ckpt-dir) CUSTOM_CKPT_DIR="$2"; ARM="CUSTOM"; shift 2 ;;
        --ckpt-name) CKPT_NAME="$2"; shift 2 ;;
        --noise-mode) NOISE_MODE="$2"; shift 2 ;;
        --mode) MODE="$2"; shift 2 ;;
        --episodes) EPISODES="$2"; shift 2 ;;
        --tasks) TASKS="$2"; shift 2 ;;
        --best-of-k) BEST_OF_K="$2"; shift 2 ;;
        --aux-kv-prefill) AUX_KV_PREFILL="$2"; shift 2 ;;
        --aux-eval-compile) AUX_EVAL_COMPILE="$2"; shift 2 ;;
        --offload-text-encoder) OFFLOAD_TEXT_ENCODER="$2"; shift 2 ;;
        --action-sees-future-video) ACTION_SEES_FUTURE_VIDEO="$2"; shift 2 ;;
        --fast-first-frame) FAST_FIRST_FRAME="$2"; shift 2 ;;
        --aux-gate-scale) AUX_GATE_SCALE="$2"; shift 2 ;;
        --lora-scale) LORA_SCALE="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --srv-gpu) SRV_GPU="$2"; shift 2 ;;
        --sim-gpu) SIM_GPU="$2"; shift 2 ;;
        --tag) TAG="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

RO_ROOT="/data/ganzhiwen/robotwin_eval"
if [[ -n "${CUSTOM_CKPT_DIR}" ]]; then
    SRC_CKPT="${CUSTOM_CKPT_DIR}"
else
    case "${ARM}" in
        B0)  SRC_CKPT="${RO_ROOT}/ckpt/B0" ;;
        LV0) SRC_CKPT="${RO_ROOT}/ckpt/LV0" ;;
        *)   echo "Unsupported --arm '${ARM}' (expected B0, LV0, or pass --ckpt-dir)" >&2; exit 2 ;;
    esac
fi

TS="$(date +%Y%m%d_%H%M%S)"
TAG="${TAG:-s0_${ARM}_${NOISE_MODE}_bok${BEST_OF_K}_${MODE}_${TS}}"

# 1. Pick up to 2 genuinely idle GPUs (strictly <= 4 cap; never touch busy GPUs!)
if [[ -z "${SRV_GPU}" || -z "${SIM_GPU}" ]]; then
    IDLE_LIST="$(pick_idle_gpus 2)"
    IFS=',' read -r AUTO_G0 AUTO_G1 <<< "${IDLE_LIST}"
    SRV_GPU="${SRV_GPU:-${AUTO_G0}}"
    SIM_GPU="${SIM_GPU:-${AUTO_G1:-${AUTO_G0}}}"
fi

# Auto-enable text_encoder CPU offload (~11 GB VRAM saved) when server & sim share a 32 GB GPU
if [[ "${OFFLOAD_TEXT_ENCODER}" == "auto" ]]; then
    if [[ "${SRV_GPU}" == "${SIM_GPU}" ]]; then
        OFFLOAD_TEXT_ENCODER="true"
    else
        OFFLOAD_TEXT_ENCODER="false"
    fi
fi

# 2. Build read-only symlink shadow checkpoint strictly inside /data/liujiarui/myge_wam/
SHADOW_CKPT="${MYGE_WAM_ROOT}/ckpt_shadow/${TAG}"
mkdir -p "${SHADOW_CKPT}"
for f in "${SRC_CKPT}"/*.safetensors "${SRC_CKPT}/normalization_stats.npy"; do
    [[ -e "${f}" ]] && ln -sfn "${f}" "${SHADOW_CKPT}/$(basename "${f}")"
done
# Resolve tokenizer symlink cleanly to /data/ganzhiwen/robotwin_eval/ckpt/tokenizer_src if needed
if [[ -d "${SRC_CKPT}/tokenizer/google" ]]; then
    ln -sfn "${SRC_CKPT}/tokenizer" "${SHADOW_CKPT}/tokenizer"
elif [[ -d "${RO_ROOT}/ckpt/tokenizer_src/google" ]]; then
    ln -sfn "${RO_ROOT}/ckpt/tokenizer_src" "${SHADOW_CKPT}/tokenizer"
fi
cp "${SRC_CKPT}/config.yaml" "${SHADOW_CKPT}/config.yaml"

if [[ "${NOISE_MODE}" != "unchanged" ]]; then
    PYTHONNOUSERSITE=1 "${OPENWAM_PYTHON_RO}" "${REPO_ROOT}/scripts/patch_ckpt_inference_noise.py" \
        --ckpt-dir "${SHADOW_CKPT}" --mode "${NOISE_MODE}"
fi

if [[ "${ACTION_SEES_FUTURE_VIDEO}" != "unchanged" || "${FAST_FIRST_FRAME}" != "unchanged" || "${AUX_GATE_SCALE}" != "unchanged" || "${LORA_SCALE}" != "unchanged" ]]; then
    PYTHONNOUSERSITE=1 "${OPENWAM_PYTHON_RO}" - "${SHADOW_CKPT}/config.yaml" "${ACTION_SEES_FUTURE_VIDEO}" "${FAST_FIRST_FRAME}" "${AUX_GATE_SCALE}" "${LORA_SCALE}" <<'PY'
import sys, yaml
cfg_path, asfv, fff, ags, ls = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
arch = cfg.setdefault("model", {}).setdefault("architecture", {})
for key in ("gemo_group", "depth_group", "flow_group", "dino_group", "vjepa_group"):
    blk = arch.get(key)
    if isinstance(blk, dict) and blk.get("enable"):
        if asfv != "unchanged":
            blk["action_sees_future_video"] = (asfv.lower() == "true")
        if fff != "unchanged":
            blk["fast_inference_first_frame_only"] = (fff.lower() == "true")
        if ags != "unchanged":
            blk["action_aux_gate_scale"] = float(ags)
if ls != "unchanged":
    lblk = arch.get("lora")
    if isinstance(lblk, dict) and lblk.get("enable"):
        rank = float(lblk.get("rank", 16))
        lblk["alpha"] = rank * float(ls)
with open(cfg_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY
fi

# 3. Build read-only symlink shadow RoboTwin dir whose eval_result/ writes strictly to /data/liujiarui/myge_wam/
SHADOW_RT="${MYGE_WAM_ROOT}/robotwin_shadow"
mkdir -p "${SHADOW_RT}" "${MYGE_WAM_ROOT}/outputs/eval_result"
for item in "${RO_ROOT}/code/RoboTwin"/*; do
    base="$(basename "${item}")"
    if [[ "${base}" == "eval_result" ]]; then
        continue
    fi
    ln -sfn "${item}" "${SHADOW_RT}/${base}"
done
ln -sfn "${MYGE_WAM_ROOT}/outputs/eval_result" "${SHADOW_RT}/eval_result"

# 4. Launch our MyGe-WAM PolicyServer on SRV_GPU and track ONLY our own PID
PID_FILE="${MYGE_WAM_ROOT}/pids/srv_${TAG}_${PORT}.pid"
SRV_LOG="${MYGE_WAM_ROOT}/logs/srv_${TAG}.log"
EVAL_LOG="${MYGE_WAM_ROOT}/logs/eval_${TAG}.log"
mkdir -p "${MYGE_WAM_ROOT}/bin"
FFMPEG_SRC="$(PYTHONNOUSERSITE=1 "${ROBOTWIN_PYTHON_RO}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())' 2>/dev/null || true)"
if [[ -n "${FFMPEG_SRC}" && -x "${FFMPEG_SRC}" ]]; then
    ln -sfn "${FFMPEG_SRC}" "${MYGE_WAM_ROOT}/bin/ffmpeg"
fi
export PATH="${MYGE_WAM_ROOT}/bin:${PATH}"

cleanup_own_server() {
    if [[ -f "${PID_FILE}" ]]; then
        local own_pid
        own_pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
        if [[ -n "${own_pid}" ]] && kill -0 "${own_pid}" 2>/dev/null; then
            echo "[CLEANUP] Stopping own PolicyServer PID=${own_pid}"
            kill "${own_pid}" 2>/dev/null || true
            sleep 2
        fi
        rm -f "${PID_FILE}"
    fi
}
trap cleanup_own_server EXIT

echo "================================================================"
echo "[Stage-0 Shadow Eval] tag=${TAG}"
echo "  arm=${ARM} noise=${NOISE_MODE} mode=${MODE} episodes=${EPISODES} bok=${BEST_OF_K}"
echo "  srv_gpu=${SRV_GPU} sim_gpu=${SIM_GPU} offload_t5=${OFFLOAD_TEXT_ENCODER} port=${PORT} tasks=${TASKS}"
echo "  shadow_ckpt=${SHADOW_CKPT}"
echo "================================================================"

if git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    GIT_COMMIT="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    GIT_BRANCH="$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
else
    GIT_COMMIT="$(cat "${REPO_ROOT}/.git_commit" 2>/dev/null || echo unknown)"
    GIT_BRANCH="synced"
fi
cat > "${SHADOW_CKPT}/eval_manifest.json" <<EOF
{
  "tag": "${TAG}",
  "timestamp": "$(date -Is)",
  "git_commit": "${GIT_COMMIT}",
  "git_branch": "${GIT_BRANCH}",
  "arm": "${ARM}",
  "src_ckpt": "${SRC_CKPT}",
  "ckpt_name": "${CKPT_NAME}",
  "mode": "${MODE}",
  "episodes": ${EPISODES},
  "tasks": "${TASKS}",
  "noise_mode": "${NOISE_MODE}",
  "best_of_k": ${BEST_OF_K},
  "aux_kv_prefill": "${AUX_KV_PREFILL}",
  "aux_eval_compile": "${AUX_EVAL_COMPILE}",
  "aux_gate_scale": "${AUX_GATE_SCALE}",
  "lora_scale": "${LORA_SCALE}",
  "offload_text_encoder": "${OFFLOAD_TEXT_ENCODER}",
  "srv_gpu": "${SRV_GPU}",
  "sim_gpu": "${SIM_GPU}"
}
EOF

cd "${REPO_ROOT}"
DEPLOY_ARGS=(
    --ckpt-dir "${SHADOW_CKPT}"
    --device cuda:0
    --port "${PORT}"
    --best-of-k "${BEST_OF_K}"
    --aux-kv-prefill "${AUX_KV_PREFILL}"
    --offload-text-encoder "${OFFLOAD_TEXT_ENCODER}"
)
if [[ -n "${CKPT_NAME}" ]]; then
    DEPLOY_ARGS+=(--ckpt-name "${CKPT_NAME}")
fi
if [[ "${AUX_EVAL_COMPILE}" == "true" ]]; then
    DEPLOY_ARGS+=(optimization.compile.self_attn.allow_aux_eval_compile=true)
fi
CUDA_VISIBLE_DEVICES="${SRV_GPU}" PYTHONNOUSERSITE=1 PYTHONPATH="${REPO_ROOT}" \
    "${OPENWAM_PYTHON_RO}" "${REPO_ROOT}/scripts/deploy.py" \
    "${DEPLOY_ARGS[@]}" \
    > "${SRV_LOG}" 2>&1 < /dev/null &
SRV_PID=$!
echo "${SRV_PID}" > "${PID_FILE}"
echo "[SERVER] Launched own PID=${SRV_PID} (log: ${SRV_LOG})"

# Wait for WebSocket port readiness (check own PID alive every 5s)
WAIT_S=0
SERVER_READY=0
while (( WAIT_S < 600 )); do
    if ! kill -0 "${SRV_PID}" 2>/dev/null; then
        echo "[ERROR] PolicyServer PID=${SRV_PID} exited prematurely! Tail of ${SRV_LOG}:" >&2
        tail -n 40 "${SRV_LOG}" >&2
        exit 1
    fi
    if ss -tln 2>/dev/null | grep -F ":${PORT} " >/dev/null; then
        echo "[SERVER] Ready on port ${PORT} after ${WAIT_S}s"
        SERVER_READY=1
        break
    fi
    sleep 5
    WAIT_S=$((WAIT_S + 5))
done
if (( SERVER_READY == 0 )); then
    echo "[ERROR] Timed out waiting for PolicyServer on port ${PORT}" >&2
    tail -n 30 "${SRV_LOG}" >&2
    exit 1
fi

# 5. Run RoboTwin 2.0 client strictly against our shadow RoboTwin + shadow ckpt
ROBOTWIN_PATH="${SHADOW_RT}" \
ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON_RO}" \
ROBOTWIN_TEST_NUM="${EPISODES}" \
ROBOTWIN_LOG_ROOT="${MYGE_WAM_ROOT}/outputs/robotwin_logs/${TAG}" \
    bash "${REPO_ROOT}/benchmarks/robotwin/multi_eval.sh" \
        -m "${MODE}" \
        -n "${TAG}" \
        -d "${SHADOW_CKPT}" \
        -g "${SIM_GPU}" \
        --port "${PORT}" \
        "${TASKS}" \
    > "${EVAL_LOG}" 2>&1

echo "[EVAL DONE] Summary lines from ${EVAL_LOG}:"
tr '\r' '\n' < "${EVAL_LOG}" | grep -aE 'Success rate|Task|PASS|FAIL|Error|Traceback' | tail -n 25 || true
