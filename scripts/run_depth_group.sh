#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# Depth-group 3D-stream launcher (T7).
#
# A thin wrapper over scripts/train.sh: it only sets the knobs that
# distinguish the two arms (lambda_video + run_name) and forwards everything
# else, so the underlying training path stays byte-identical to the official
# one. Config diff stays inside the R4 whitelist:
#   + architecture.depth_group block
#   + training.lambda_video / training.lambda_3d / training.run_name
#   + teacher path lines (env-overridable, never baked into the repo)
#
# ── Depth-group arm (video stream = conditioning first frame only) ──
#   bash scripts/run_depth_group.sh lv0
#
# ── Control arm (full video window, WSA-homologous) ──
#   bash scripts/run_depth_group.sh lv1
#
# Extra hydra overrides pass straight through:
#   bash scripts/run_depth_group.sh lv0 training.max_steps=50
#
# Environment (R0 — never bake machine paths into the repo):
#   DEPTH_GROUP_TEACHER_MODEL  DA3-LARGE checkpoint dir (default: ${DATA_ROOT}/da3_weights)
#   DA3_CODE_ROOT              standalone DA3 checkout (default: ${DATA_ROOT}/deps/da3)
#   DEPTH_GROUP_DATA_ROOT      data disk root for outputs (default: /data/ganzhiwen)
#   DEPTH_GROUP_LAMBDA_3D      distillation weight (default: 0.1)
#   DEPTH_GROUP_RUN_NAME       override the generated run name
#   DEPTH_GROUP_TRACKER        swanlab (default) | none (official wandb path)
#   SWANLAB_API_KEY_FILE       R0 secrets file holding the SwanLab key
#   SWANLAB_MODE               cloud (default) | local (offline, sync later)
# ──────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."

ARM="${1:-lv0}"
if [[ $# -gt 0 ]]; then shift; fi

case "${ARM}" in
    lv0)
        LAMBDA_VIDEO="0.0"
        TIMESTEP_MODE="zero"
        ;;   # depth-group arm (1-frame video conditioning only)
    lv1)
        LAMBDA_VIDEO="1.0"
        TIMESTEP_MODE="inherit"
        ;;   # control arm (full video window + sampled timestep)
    *)
        echo "run_depth_group.sh: unknown arm '${ARM}' (expected 'lv0' depth-group or 'lv1' control)" >&2
        exit 2
        ;;
esac

LAMBDA_3D="${DEPTH_GROUP_LAMBDA_3D:-0.1}"
DATA_ROOT="${DEPTH_GROUP_DATA_ROOT:-/data/ganzhiwen}"
RUN_NAME="${DEPTH_GROUP_RUN_NAME:-${ARM}-$(date +%Y%m%d-%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export DEPTH_GROUP_TEACHER_MODEL="${DEPTH_GROUP_TEACHER_MODEL:-${DATA_ROOT}/da3_weights}"
export DA3_CODE_ROOT="${DA3_CODE_ROOT:-${DATA_ROOT}/deps/da3}"

# --- SwanLab tracking (T7b) ---
# OPENWAM_TRACKER=swanlab flips init_wandb onto the SwanLab adapter; unset
# DEPTH_GROUP_TRACKER (or set it to "none") to keep the official wandb path.
# The API key is read from the R0 secrets file, never from this script.
if [[ "${DEPTH_GROUP_TRACKER:-swanlab}" == "swanlab" ]]; then
    export OPENWAM_TRACKER=swanlab
    export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
    export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${DATA_ROOT}/depth_group_ws/swanlab}"
    export SWANLAB_API_KEY_FILE="${SWANLAB_API_KEY_FILE:-${DATA_ROOT}/depth_group_ws/secrets/swanlab_api_key}"
    mkdir -p "${SWANLAB_LOG_DIR}"
else
    unset OPENWAM_TRACKER || true
fi

# Expand configs/model/depth_group.yaml into `+model.architecture.depth_group.*`
# overrides. We do this instead of a hydra defaults merge because
# ``resolve_architecture_config`` only reads cfg.model.architecture, so the
# block has to land there — and an explicit override list is far easier to
# debug than an implicit defaults merge.
DG_ARGS=()
if [[ -f configs/model/depth_group.yaml ]]; then
    while IFS= read -r line; do
        [[ -n "${line}" ]] && DG_ARGS+=("${line}")
    done < <("${PYTHON_BIN}" - <<'PY'
import sys

from omegaconf import OmegaConf

cfg = OmegaConf.load("configs/model/depth_group.yaml")
block = OmegaConf.to_container(OmegaConf.select(cfg, "architecture.depth_group") or {}, resolve=True)
for key, value in block.items():
    if isinstance(value, bool):
        rendered = "true" if value else "false"
    elif value is None:
        rendered = "null"
    elif isinstance(value, (list, tuple)):
        rendered = "[" + ",".join(str(item) for item in value) + "]"
    else:
        rendered = str(value)
    print(f"+model.architecture.depth_group.{key}={rendered}")
PY
    )
else
    echo "run_depth_group.sh: configs/model/depth_group.yaml not found — running WITHOUT the depth_group block" >&2
fi

echo "╔══════════════════════════════════════════════════════╗"
echo "║  OpenWAM Depth-Group (3d-stream)                     ║"
echo "║  Arm: ${ARM}  lambda_video=${LAMBDA_VIDEO}  lambda_3d=${LAMBDA_3D}"
echo "║  Run: ${RUN_NAME}"
echo "║  Teacher: ${DEPTH_GROUP_TEACHER_MODEL}"
echo "╚══════════════════════════════════════════════════════╝"

exec bash scripts/train.sh \
    "model=dual_system" \
    ${DG_ARGS[@]+"${DG_ARGS[@]}"} \
    "++model.architecture.depth_group.timestep_mode=${TIMESTEP_MODE}" \
    "training.lambda_video=${LAMBDA_VIDEO}" \
    "training.lambda_3d=${LAMBDA_3D}" \
    "+training.run_name=${RUN_NAME}" \
    "project.wandb.run_name=${RUN_NAME}" \
    "training.output_path=${DATA_ROOT}/depth_group_ws/ckpt/${RUN_NAME}" \
    "$@"
