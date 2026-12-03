#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# Action-Only Baseline (A0) Launcher — Experiment E1.0
#
# True lower bound for the Stage 1 controlled representation matrix:
#   lambda_video = 0.0, lambda_action = 1.0, NO auxiliary stream.
# Matches B0 / LV0 / Flow0 / DINO0 / LV1 on dataset (both), steps (30k),
# seed (42), and optimizer/precision settings.
#
#   bash scripts/run_action_only.sh
#   STEPS=50 VARIANT=clean_50 bash scripts/run_action_only.sh
# ──────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${A0_DATA_ROOT:-/data/ganzhiwen}"
VARIANT="${A0_VARIANT:-both}"
STEPS="${STEPS:-30000}"
RUN_NAME="${A0_RUN_NAME:-A0-action-only-$(date +%Y%m%d-%H%M%S)}"
DATASET_DIR="${A0_DATASET_DIR:-${DATA_ROOT}/data/robotwin2.0/dataset}"

echo "╔══════════════════════════════════════════════════════╗"
echo "║  OpenWAM Action-Only Lower Bound (A0 / E1.0)        ║"
echo "║  lambda_video=0.0  lambda_action=1.0  aux=none      ║"
echo "║  Run: ${RUN_NAME}  steps=${STEPS}  variant=${VARIANT}"
echo "╚══════════════════════════════════════════════════════╝"

exec bash scripts/train.sh \
    "model=dual_system" \
    "model.video_backbone.model_path=${DATA_ROOT}/weights/Wan2.2-TI2V-5B" \
    "dataloader.dataset_dir=${DATASET_DIR}" \
    "dataloader.variant=${VARIANT}" \
    "training.lambda_video=0.0" \
    "training.lambda_action=1.0" \
    "training.lambda_3d=0.0" \
    "training.lambda_flow=0.0" \
    "training.lambda_dino=0.0" \
    "training.lambda_gemo=0.0" \
    "training.max_steps=${STEPS}" \
    "project.seed=42" \
    "+training.run_name=${RUN_NAME}" \
    "project.wandb.run_name=${RUN_NAME}" \
    "training.output_path=${DATA_ROOT}/action_only_ws/ckpt/${RUN_NAME}" \
    "$@"
