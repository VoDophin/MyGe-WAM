#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# Flow-group launcher (aux_stream plugin #2).
#
# Thin wrapper over scripts/train.sh, exactly like run_depth_group.sh:
# it only sets the knobs that distinguish the arm and forwards everything else,
# so the underlying training path stays byte-identical to the official one.
#
#   bash scripts/run_flow_group.sh            # default: 30000 steps, lambda_flow=0.1
#   bash scripts/run_flow_group.sh training.max_steps=50 training.lambda_flow=0
#
# Environment (never bake machine paths into the repo):
#   COTRACKER_CODE_ROOT        local co-tracker checkout (required offline)
#   FLOW_GROUP_TEACHER_CKPT    scaled_offline.pth
#   FLOW_GROUP_DATA_ROOT       data disk root (default: /data/ganzhiwen)
#   FLOW_GROUP_LAMBDA_FLOW     motion loss weight (default: 0.1)
#   FLOW_GROUP_LOSS_SCALE      gradient-matching constant (default: 1.0)
#   FLOW_GROUP_VARIANT         dataloader variant (default: both, matching B0/LV0/DINO)
#   FLOW_GROUP_DATASET_DIR     override the RoboTwin dataset dir
#
# ⚠️ CoTracker3 code and weights are CC-BY-NC (non-commercial). Research only.
# ──────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${FLOW_GROUP_DATA_ROOT:-/data/ganzhiwen}"
LAMBDA_FLOW="${FLOW_GROUP_LAMBDA_FLOW:-0.1}"
LOSS_SCALE="${FLOW_GROUP_LOSS_SCALE:-1.0}"
VARIANT="${FLOW_GROUP_VARIANT:-both}"
RUN_NAME="${FLOW_GROUP_RUN_NAME:-flow-$(date +%Y%m%d-%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
STEPS="${STEPS:-30000}"

export COTRACKER_CODE_ROOT="${COTRACKER_CODE_ROOT:-${DATA_ROOT}/deps/cotracker3}"
export FLOW_GROUP_TEACHER_CKPT="${FLOW_GROUP_TEACHER_CKPT:-${DATA_ROOT}/weights/cotracker3/scaled_offline.pth}"

if [[ ! -d "${COTRACKER_CODE_ROOT}" ]]; then
    echo "run_flow_group.sh: COTRACKER_CODE_ROOT not found: ${COTRACKER_CODE_ROOT}" >&2
    exit 4
fi
if [[ ! -f "${FLOW_GROUP_TEACHER_CKPT}" ]]; then
    echo "run_flow_group.sh: FLOW_GROUP_TEACHER_CKPT not found: ${FLOW_GROUP_TEACHER_CKPT}" >&2
    exit 4
fi

DATASET_DIR="${FLOW_GROUP_DATASET_DIR:-${DATA_ROOT}/data/robotwin2.0/dataset}"
if [[ ! -d "${DATASET_DIR}" ]]; then
    echo "run_flow_group.sh: dataset dir not found: ${DATASET_DIR}" >&2
    exit 4
fi

# Expand configs/model/flow_group.yaml into +model.architecture.flow_group.*
# overrides (same rationale as the depth launcher: resolve_architecture_config
# only reads cfg.model.architecture, so the block has to land there).
FG_ARGS=()
while IFS= read -r line; do
    [[ -n "${line}" ]] && FG_ARGS+=("${line}")
done < <("${PYTHON_BIN}" - <<'PY'
from omegaconf import OmegaConf

cfg = OmegaConf.load("configs/model/flow_group.yaml")
block = OmegaConf.to_container(OmegaConf.select(cfg, "architecture.flow_group") or {}, resolve=True)
for key, value in block.items():
    if isinstance(value, bool):
        rendered = "true" if value else "false"
    elif value is None:
        rendered = "null"
    elif isinstance(value, (list, tuple)):
        rendered = "[" + ",".join(str(item) for item in value) + "]"
    else:
        rendered = str(value)
    print(f"+model.architecture.flow_group.{key}={rendered}")
PY
)

echo "╔══════════════════════════════════════════════════════╗"
echo "║  OpenWAM Flow-Group (optical-flow motion stream)     ║"
echo "║  lambda_video=0  lambda_flow=${LAMBDA_FLOW}  loss_scale=${LOSS_SCALE}"
echo "║  Run: ${RUN_NAME}  steps=${STEPS}  variant=${VARIANT}"
echo "║  Tracker: ${FLOW_GROUP_TEACHER_CKPT}"
echo "╚══════════════════════════════════════════════════════╝"

# ``++`` for loss_scale because the YAML expansion above already created the key.
exec bash scripts/train.sh \
    "model=dual_system" \
    ${FG_ARGS[@]+"${FG_ARGS[@]}"} \
    "++model.architecture.flow_group.loss_scale=${LOSS_SCALE}" \
    "model.video_backbone.model_path=${DATA_ROOT}/weights/Wan2.2-TI2V-5B" \
    "dataloader.dataset_dir=${DATASET_DIR}" \
    "dataloader.variant=${VARIANT}" \
    "training.lambda_video=0.0" \
    "training.lambda_action=1.0" \
    "training.lambda_3d=0.0" \
    "training.lambda_flow=${LAMBDA_FLOW}" \
    "training.max_steps=${STEPS}" \
    "+training.run_name=${RUN_NAME}" \
    "project.wandb.run_name=${RUN_NAME}" \
    "training.output_path=${DATA_ROOT}/flow_group_ws/ckpt/${RUN_NAME}" \
    "$@"
