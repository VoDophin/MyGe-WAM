#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# V-JEPA 2.1 Auxiliary-Stream Distillation Launcher (Proposal P05).
#
#   bash scripts/run_vjepa_group.sh lv0    # pure implicit V-JEPA 2.1 aux (lambda_video=0.0)
#   bash scripts/run_vjepa_group.sh lv1    # video-prior + V-JEPA 2.1 aux (lambda_video=1.0)
#
# Preserves 100% of Wan2.2-5B pretrained weights while distilling 24x20
# LayerNorm-standardized V-JEPA 2.1 spatiotemporal latents on the 480 slots.
#
# Environment overrides:
#   VJEPA_DATA_ROOT      data disk root (default: /data/ganzhiwen)
#   VJEPA_MODEL_PATH     frozen V-JEPA 2.1 checkpoint dir
#   VJEPA_LAMBDA         aux weight (default: 0.1)
#   VJEPA_VARIANT        dataloader variant (default: both)
#   STEPS                max training steps (default: 30000)
# ──────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."

ARM="${1:-lv0}"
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
        echo "run_vjepa_group.sh: unknown arm '${ARM}' (expected 'lv0' or 'lv1')" >&2
        exit 2
        ;;
esac

DATA_ROOT="${VJEPA_DATA_ROOT:-/data/ganzhiwen}"
LAMBDA_VJEPA="${VJEPA_LAMBDA:-0.1}"
VARIANT="${VJEPA_VARIANT:-both}"
STEPS="${STEPS:-30000}"
RUN_NAME="${VJEPA_RUN_NAME:-vjepa-${ARM}-$(date +%Y%m%d-%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export VJEPA21_MODEL_PATH="${VJEPA_MODEL_PATH:-${DATA_ROOT}/weights/vjepa21}"
DATASET_DIR="${VJEPA_DATASET_DIR:-${DATA_ROOT}/data/robotwin2.0/dataset}"

VJ_ARGS=()
while IFS= read -r line; do
    [[ -n "${line}" ]] && VJ_ARGS+=("${line}")
done < <("${PYTHON_BIN}" - <<'PY'
from omegaconf import OmegaConf

cfg = OmegaConf.load("configs/model/vjepa_group.yaml")
block = OmegaConf.to_container(OmegaConf.select(cfg, "architecture.vjepa_group") or {}, resolve=True)
for key, value in block.items():
    if isinstance(value, bool):
        rendered = "true" if value else "false"
    elif value is None:
        rendered = "null"
    elif isinstance(value, (list, tuple)):
        rendered = "[" + ",".join(str(item) for item in value) + "]"
    else:
        rendered = str(value)
    print(f"+model.architecture.vjepa_group.{key}={rendered}")
PY
)

echo "╔══════════════════════════════════════════════════════╗"
echo "║  MyGe-WAM P05: V-JEPA 2.1 Implicit World-Latent Arm  ║"
echo "║  Arm: ${ARM}  lambda_video=${LAMBDA_VIDEO}  lambda_vjepa=${LAMBDA_VJEPA}"
echo "║  Run: ${RUN_NAME}  steps=${STEPS}  variant=${VARIANT}"
echo "╚══════════════════════════════════════════════════════╝"

exec bash scripts/train.sh \
    "model=dual_system" \
    ${VJ_ARGS[@]+"${VJ_ARGS[@]}"} \
    "++model.architecture.vjepa_group.timestep_mode=${TIMESTEP_MODE}" \
    "++model.architecture.vjepa_group.model_path=${VJEPA21_MODEL_PATH}" \
    "model.video_backbone.model_path=${DATA_ROOT}/weights/Wan2.2-TI2V-5B" \
    "dataloader.dataset_dir=${DATASET_DIR}" \
    "dataloader.variant=${VARIANT}" \
    "training.lambda_video=${LAMBDA_VIDEO}" \
    "training.lambda_action=1.0" \
    "training.lambda_3d=0.0" \
    "training.lambda_flow=0.0" \
    "training.lambda_dino=0.0" \
    "training.lambda_gemo=0.0" \
    "training.lambda_vjepa=${LAMBDA_VJEPA}" \
    "training.max_steps=${STEPS}" \
    "+training.run_name=${RUN_NAME}" \
    "project.wandb.run_name=${RUN_NAME}" \
    "training.output_path=${DATA_ROOT}/vjepa_group_ws/ckpt/${RUN_NAME}" \
    "$@"
