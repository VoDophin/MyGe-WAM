#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# MyGe-WAM (GeMo-WAM) Flagship Launcher (Proposal P03).
#
#   bash scripts/run_gemo_group.sh lv1    # flagship: lambda_video=1.0 + GeMo + fast 1-frame eval
#   bash scripts/run_gemo_group.sh lv0    # pure GeMo ablation: lambda_video=0.0
#
# Environment overrides:
#   GEMO_DATA_ROOT             data disk root (default: /data/ganzhiwen)
#   GEMO_LAMBDA                joint GeMo aux weight (default: 0.1)
#   GEMO_VARIANT               dataloader variant (default: both)
#   STEPS                      max training steps (default: 30000)
#   DEPTH_GROUP_TEACHER_MODEL  DA3 checkpoint dir
#   DA3_CODE_ROOT              DA3 code checkout
#   FLOW_GROUP_TEACHER_CKPT    CoTracker3 scaled_offline.pth
#   COTRACKER_CODE_ROOT        CoTracker3 code checkout
# ──────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."

ARM="${1:-lv1}"
if [[ $# -gt 0 ]]; then shift; fi

case "${ARM}" in
    lv0)
        LAMBDA_VIDEO="0.0"
        TIMESTEP_MODE="zero"
        ;;
    lv1)
        LAMBDA_VIDEO="1.0"
        TIMESTEP_MODE="inherit"
        ;;
    *)
        echo "run_gemo_group.sh: unknown arm '${ARM}' (expected 'lv0' or 'lv1')" >&2
        exit 2
        ;;
esac

DATA_ROOT="${GEMO_DATA_ROOT:-/data/ganzhiwen}"
LAMBDA_GEMO="${GEMO_LAMBDA:-0.1}"
VARIANT="${GEMO_VARIANT:-both}"
STEPS="${STEPS:-30000}"
RUN_NAME="${GEMO_RUN_NAME:-gemo-${ARM}-$(date +%Y%m%d-%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export DEPTH_GROUP_TEACHER_MODEL="${DEPTH_GROUP_TEACHER_MODEL:-${DATA_ROOT}/da3_weights}"
export DA3_CODE_ROOT="${DA3_CODE_ROOT:-${DATA_ROOT}/deps/da3}"
export COTRACKER_CODE_ROOT="${COTRACKER_CODE_ROOT:-${DATA_ROOT}/deps/cotracker3}"
export FLOW_GROUP_TEACHER_CKPT="${FLOW_GROUP_TEACHER_CKPT:-${DATA_ROOT}/weights/cotracker3/scaled_offline.pth}"

DATASET_DIR="${GEMO_DATASET_DIR:-${DATA_ROOT}/data/robotwin2.0/dataset}"

GM_ARGS=()
while IFS= read -r line; do
    [[ -n "${line}" ]] && GM_ARGS+=("${line}")
done < <("${PYTHON_BIN}" - <<'PY'
from omegaconf import OmegaConf

cfg = OmegaConf.load("configs/model/gemo_group.yaml")
block = OmegaConf.to_container(OmegaConf.select(cfg, "architecture.gemo_group") or {}, resolve=True)
for key, value in block.items():
    if isinstance(value, bool):
        rendered = "true" if value else "false"
    elif value is None:
        rendered = "null"
    elif isinstance(value, (list, tuple)):
        rendered = "[" + ",".join(str(item) for item in value) + "]"
    else:
        rendered = str(value)
    print(f"+model.architecture.gemo_group.{key}={rendered}")
PY
)

echo "╔══════════════════════════════════════════════════════╗"
echo "║  MyGe-WAM (GeMo-WAM: Geometry + Motion Unified)     ║"
echo "║  Arm: ${ARM}  lambda_video=${LAMBDA_VIDEO}  lambda_gemo=${LAMBDA_GEMO}"
echo "║  Run: ${RUN_NAME}  steps=${STEPS}  variant=${VARIANT}"
echo "╚══════════════════════════════════════════════════════╝"

exec bash scripts/train.sh \
    "model=dual_system" \
    ${GM_ARGS[@]+"${GM_ARGS[@]}"} \
    "++model.architecture.gemo_group.timestep_mode=${TIMESTEP_MODE}" \
    "model.video_backbone.model_path=${DATA_ROOT}/weights/Wan2.2-TI2V-5B" \
    "dataloader.dataset_dir=${DATASET_DIR}" \
    "dataloader.variant=${VARIANT}" \
    "training.lambda_video=${LAMBDA_VIDEO}" \
    "training.lambda_action=1.0" \
    "training.lambda_3d=0.0" \
    "training.lambda_flow=0.0" \
    "training.lambda_dino=0.0" \
    "training.lambda_gemo=${LAMBDA_GEMO}" \
    "training.max_steps=${STEPS}" \
    "+training.run_name=${RUN_NAME}" \
    "project.wandb.run_name=${RUN_NAME}" \
    "training.output_path=${DATA_ROOT}/gemo_group_ws/ckpt/${RUN_NAME}" \
    "$@"
