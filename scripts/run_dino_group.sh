#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# Semantic-group launcher (aux_stream plugin #3, frozen DINOv3 teacher).
#
# Thin wrapper over scripts/train.sh, exactly like run_depth_group.sh and
# run_flow_group.sh: it only sets the knobs that distinguish the arm and
# forwards everything else, so the underlying training path stays byte-identical
# to the official one.
#
#   bash scripts/run_dino_group.sh             # default: 30000 steps, lambda_dino=0.1
#   bash scripts/run_dino_group.sh training.max_steps=50 training.lambda_dino=0
#
# Environment (never bake machine paths into the repo):
#   DINO_GROUP_DATA_ROOT       data disk root (default: /data/ganzhiwen)
#   DINO_GROUP_TIMM_PATH       directory holding an out-of-env timm install
#   DINO_GROUP_TEACHER_MODEL   timm model id (default: vit_base_patch16_dinov3.lvd1689m)
#   DINO_GROUP_LAMBDA_DINO     distillation weight (default: 0.1)
#   DINO_GROUP_LOSS_SCALE      gradient-matching constant (default: 1.0)
#   DINO_GROUP_VARIANT         dataloader variant (default: both)
#   DINO_GROUP_DATASET_DIR     override the RoboTwin dataset dir
#
# Weights: the official facebook/dinov3-* repos are gated, so this defaults to
# timm's re-published checkpoint, which downloads without a token.
# ──────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DINO_GROUP_DATA_ROOT:-/data/ganzhiwen}"
LAMBDA_DINO="${DINO_GROUP_LAMBDA_DINO:-0.1}"
LOSS_SCALE="${DINO_GROUP_LOSS_SCALE:-1.0}"
VARIANT="${DINO_GROUP_VARIANT:-both}"
RUN_NAME="${DINO_GROUP_RUN_NAME:-dino-$(date +%Y%m%d-%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
STEPS="${STEPS:-30000}"

# Only export the timm path when it is actually set: the teacher treats an empty
# string as "already importable", but an empty *export* would shadow a real one.
if [[ -n "${DINO_GROUP_TIMM_PATH:-}" ]]; then
    export DINO_GROUP_TIMM_PATH
fi

DATASET_DIR="${DINO_GROUP_DATASET_DIR:-${DATA_ROOT}/data/robotwin2.0/dataset}"
if [[ ! -d "${DATASET_DIR}" ]]; then
    echo "run_dino_group.sh: dataset dir not found: ${DATASET_DIR}" >&2
    exit 4
fi

# Expand configs/model/dino_group.yaml into +model.architecture.dino_group.*
# overrides (same rationale as the other launchers: resolve_architecture_config
# only reads cfg.model.architecture, so the block has to land there).
DG_ARGS=()
while IFS= read -r line; do
    [[ -n "${line}" ]] && DG_ARGS+=("${line}")
done < <("${PYTHON_BIN}" - <<'PY'
from omegaconf import OmegaConf

cfg = OmegaConf.load("configs/model/dino_group.yaml")
block = OmegaConf.to_container(OmegaConf.select(cfg, "architecture.dino_group") or {}, resolve=True)
for key, value in block.items():
    if isinstance(value, bool):
        rendered = "true" if value else "false"
    elif value is None:
        rendered = "null"
    elif isinstance(value, (list, tuple)):
        rendered = "[" + ",".join(str(item) for item in value) + "]"
    else:
        rendered = str(value)
    print(f"+model.architecture.dino_group.{key}={rendered}")
PY
)

exec bash scripts/train.sh \
    "model=dual_system" \
    ${DG_ARGS[@]+"${DG_ARGS[@]}"} \
    "++model.architecture.dino_group.loss_scale=${LOSS_SCALE}" \
    "model.video_backbone.model_path=${DATA_ROOT}/weights/Wan2.2-TI2V-5B" \
    "dataloader.dataset_dir=${DATASET_DIR}" \
    "dataloader.variant=${VARIANT}" \
    "training.lambda_video=0.0" \
    "training.lambda_action=1.0" \
    "training.lambda_3d=0.0" \
    "training.lambda_flow=0.0" \
    "training.lambda_dino=${LAMBDA_DINO}" \
    "training.max_steps=${STEPS}" \
    "+training.run_name=${RUN_NAME}" \
    "project.wandb.run_name=${RUN_NAME}" \
    "training.output_path=${DATA_ROOT}/dino_group_ws/ckpt/${RUN_NAME}" \
    "$@"
