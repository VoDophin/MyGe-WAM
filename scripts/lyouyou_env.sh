#!/usr/bin/env bash
# L0 Safety Guard Environment for Authorized GPU Hosts (e.g., lyouyou / 172.30.1.244).
#
# Enforces ALL human L0 redlines strictly:
#   1. ZERO writes to `/`, `/tmp`, or `$HOME` (`/home/liujiarui`): every temp dir,
#      Python/HF/Torch/Triton/Inductor/pip/W&B/XDG cache lives strictly under
#      `/data/liujiarui/myge_wam/`.
#   2. NEVER kill other users' processes (no pkill/killall; only own PIDs tracked
#      in `$MYGE_WAM_ROOT/pids/`).
#   3. ONLY bind idle GPUs (0 running compute processes & < 500 MiB used).
#
# Usage (source at the top of EVERY remote command/script):
#   source /data/liujiarui/myge_wam/repo/scripts/lyouyou_env.sh

export MYGE_WAM_ROOT="${MYGE_WAM_ROOT:-/data/liujiarui/myge_wam}"
case "${MYGE_WAM_ROOT}" in
    /data/*) ;;
    *)
        echo "[L0 SAFETY ABORT] MYGE_WAM_ROOT must live strictly under /data/ (got '${MYGE_WAM_ROOT}')" >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

mkdir -p \
    "${MYGE_WAM_ROOT}/tmp" \
    "${MYGE_WAM_ROOT}/pids" \
    "${MYGE_WAM_ROOT}/logs" \
    "${MYGE_WAM_ROOT}/outputs" \
    "${MYGE_WAM_ROOT}/cache/hf/hub" \
    "${MYGE_WAM_ROOT}/cache/torch" \
    "${MYGE_WAM_ROOT}/cache/pip" \
    "${MYGE_WAM_ROOT}/cache/xdg" \
    "${MYGE_WAM_ROOT}/cache/triton" \
    "${MYGE_WAM_ROOT}/cache/inductor" \
    "${MYGE_WAM_ROOT}/cache/wandb" \
    "${MYGE_WAM_ROOT}/cache/pycache" \
    "${MYGE_WAM_ROOT}/cache/mpl" \
    "${MYGE_WAM_ROOT}/cache/pytest"

# Redirect EVERY temp & cache path strictly into /data/liujiarui/myge_wam/
export TMPDIR="${MYGE_WAM_ROOT}/tmp"
export TEMP="${MYGE_WAM_ROOT}/tmp"
export TMP="${MYGE_WAM_ROOT}/tmp"
export HF_HOME="${MYGE_WAM_ROOT}/cache/hf"
export HUGGINGFACE_HUB_CACHE="${MYGE_WAM_ROOT}/cache/hf/hub"
export TORCH_HOME="${MYGE_WAM_ROOT}/cache/torch"
export PIP_CACHE_DIR="${MYGE_WAM_ROOT}/cache/pip"
export XDG_CACHE_HOME="${MYGE_WAM_ROOT}/cache/xdg"
export XDG_CONFIG_HOME="${MYGE_WAM_ROOT}/cache/xdg"
export TRITON_CACHE_DIR="${MYGE_WAM_ROOT}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${MYGE_WAM_ROOT}/cache/inductor"
export WANDB_DIR="${MYGE_WAM_ROOT}/cache/wandb"
export WANDB_CACHE_DIR="${MYGE_WAM_ROOT}/cache/wandb"
export PYTHONPYCACHEPREFIX="${MYGE_WAM_ROOT}/cache/pycache"
export MPLCONFIGDIR="${MYGE_WAM_ROOT}/cache/mpl"
export PYTEST_ADDOPTS="-o cache_dir=${MYGE_WAM_ROOT}/cache/pytest"
# Avoid 128-core EPYC OpenMP thread thrashing & be a good neighbor on shared server
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

# Read-only shared OpenWAM / RoboTwin environments on lyouyou
export OPENWAM_PYTHON_RO="/data/ganzhiwen/robotwin_eval/envs/openwam/bin/python"
export ROBOTWIN_PYTHON_RO="/data/ganzhiwen/robotwin_eval/envs/robotwin_client/bin/python"

pick_idle_gpus() {
    # Print up to N genuinely idle GPU indices (0 compute apps & < 500 MiB used).
    # Hard L0 cap: NEVER exceed 4 GPUs simultaneously on shared host.
    local req="${1:-1}"
    local max_count=$(( req > 4 ? 4 : req ))
    local busy_uuids
    busy_uuids="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | sort -u)"
    local picked=()
    while IFS=, read -r idx uuid mem_used util; do
        idx="${idx// /}"
        uuid="${uuid// /}"
        mem_used="${mem_used// /}"
        util="${util// /}"
        if echo "${busy_uuids}" | grep -qx "${uuid}"; then
            continue
        fi
        if [[ "${mem_used}" -lt 500 && "${util}" -lt 5 ]]; then
            picked+=("${idx}")
            if [[ "${#picked[@]}" -ge "${max_count}" ]]; then
                break
            fi
        fi
    done < <(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    if [[ "${#picked[@]}" -eq 0 ]]; then
        echo "[L0 SAFETY] No genuinely idle GPUs found right now." >&2
        return 1
    fi
    (IFS=,; echo "${picked[*]}")
}
