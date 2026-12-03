#!/usr/bin/env bash
# =============================================================================
# OpenWAM 深度组（乙路线）训练启动脚本 · 跨机器可移植版
#
# 用法:
#   ./train.sh              # 默认 lv0 深度组臂, 30000 步
#   ./train.sh lv1          # 控制臂 (lambda_video=1.0)
#
# 支持三台机器（按 hostname 自动识别，也可用 ROOT= 覆盖）:
#   gpu8018 等集群节点      -> /share/home/u25505/apps/ganzhiwen   (8x A800 80GB)
#   ubuntu-Server (pro6000) -> /data/ganzhiwen                     (8x RTX PRO 6000 97GB)
#   client-G7466-X5 (5880)  -> /mnt/sdb/ganzhiwen                  (8x RTX 5880 Ada 48GB)
#
# 其余参数一律走环境变量（不要用位置参数 —— 位置参数容易把端口当 batch 传错,
# 之前就因为这个撞了 EADDRINUSE）:
#   STEPS=50          训练步数            (默认 30000)
#   BATCH_SIZE=16     每卡 batch           (默认 16, 与 B0 基线同)
#   GRAD_ACCUM=1      梯度累积            (默认 1)
#   KEEP_LAST_K=999   保留多少档 ckpt     (默认 999 = 全留; 仓库默认是 1, 会删旧档!)
#   PORT=29570        torchrun rendezvous  (默认 29570)
#   VARIANT=clean_50  只用干净域(2500 episode, 加载快很多; 默认 both = B0 基线同款)
#   NGPU=8            GPU 数              (默认自动探测)
#   ROOT=<路径>       工作根目录          (默认按 hostname 猜)
#   PYBIN=<路径>      python 解释器       (默认在常见 conda 位置里找)
#
# 重要约束:
#   * 一切产物写 $ROOT/depth_group_ws/ —— 不写 /tmp, 不写 $HOME
#   * gpu8018 依赖 RUNNING 的交互作业(pam_slurm_adopt),该作业结束则节点失联
#   * gradient checkpointing 已开(与 B0 基线同)。深度组臂会在层循环外
#     扩展/截断 rope_freqs 与 time_mod,checkpoint 闭包必须按值捕获它们,
#     否则 recompute 会读到截断后的 120 版本,撞上 600 长度的 hidden_states。
#   * 显存不够时先降 BATCH_SIZE (再不行加 GRAD_ACCUM 补回全局 batch)。
#     5880 只有 48GB,A800 是 80GB —— bs=16 在 5880 上大概率放不下。
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------- 机器识别 ----
HOST_TAG=$(hostname -s)
case "$HOST_TAG" in
  ubuntu-Server)     DEFAULT_ROOT=/data/ganzhiwen ;;
  client-G7466-X5)   DEFAULT_ROOT=/mnt/sdb/ganzhiwen ;;
  gpu*)              DEFAULT_ROOT=/share/home/u25505/apps/ganzhiwen ;;
  *)                 DEFAULT_ROOT="" ;;
esac
ROOT=${ROOT:-$DEFAULT_ROOT}
if [ -z "$ROOT" ]; then
  echo "未知道主机 '$HOST_TAG', 请显式指定 ROOT=<工作根目录>" >&2
  exit 4
fi
if [ ! -d "$ROOT" ]; then
  echo "工作根目录不存在: $ROOT (用 ROOT= 覆盖)" >&2
  exit 4
fi

REPO=${REPO:-$ROOT/OpenWAM-depthgroup}
if [ ! -d "$REPO" ]; then
  echo "找不到代码仓库: $REPO (用 REPO= 覆盖)" >&2
  exit 4
fi

# -------------------- python 解释器: 依次尝试常见位置, 挑第一个能 import torch 的 ----
pick_pybin() {
  local c
  for c in "$@"; do
    [ -x "$c" ] || continue
    if "$c" -c "import torch" >/dev/null 2>&1; then
      PYBIN=$c
      return 0
    fi
  done
  return 1
}

# 集群优先用它自己的 openwam env (transformers 5.17 + hub 1.31 的黄金组合)
if [ -z "${PYBIN:-}" ]; then
  if ! pick_pybin \
      "$ROOT/conda/envs/openwam/bin/python" \
      "$ROOT/conda_envs/easywam/bin/python" \
      "$ROOT/anaconda3/envs/easywam/bin/python" \
      "$HOME/miniconda3/envs/easywam/bin/python" \
      "$(command -v python3 || true)" ; then
    echo "找不到可用的 (带 torch 的) python。请用 PYBIN= 显式指定。" >&2
    exit 4
  fi
fi
TORCHRUN=${TORCHRUN:-$(dirname "$PYBIN")/torchrun}
if [ ! -x "$TORCHRUN" ]; then
  echo "找不到 torchrun: $TORCHRUN (用 TORCHRUN= 覆盖)" >&2
  exit 4
fi

# ------------------------------------------------------------- GPU 数量 ----
if [ -z "${NGPU:-}" ]; then
  NGPU=$(nvidia-smi -L 2>/dev/null | wc -l || echo 0)
  [ "${NGPU:-0}" -gt 0 ] || NGPU=1
fi

ARM=${1:-lv0}
STEPS=${STEPS:-30000}
BS=${BATCH_SIZE:-16}
GRAD_ACCUM=${GRAD_ACCUM:-1}
# keep_last_k_ckpts 的仓库默认值是 1 (configs/train.yaml:57), 会在每次保存后
# 删掉更早的权重。我们要保留每一档, 所以显式调到 999 (=实际上不剪枝)。
KEEP_LAST_K=${KEEP_LAST_K:-999}
PORT=${PORT:-29570}

# --------------------------------------------------------- 数据 / 权重 ----
DATA_ROOT=${DATA_ROOT:-$ROOT/data/robotwin2.0}
# 官方 RoboTwin 2.0 HDF5 语料: dataset/{task}/{embodiment}_{variant}/{data,instructions,scene_info.json}
if [ -d "$DATA_ROOT/dataset" ]; then
  DATA_DIR=$DATA_ROOT/dataset
elif [ -d "$DATA_ROOT/robotwin2.0/dataset" ]; then
  DATA_DIR=$DATA_ROOT/robotwin2.0/dataset
else
  echo "找不到 RoboTwin HDF5 语料 (期望 $DATA_ROOT/dataset), 用 DATA_ROOT= 覆盖" >&2
  exit 3
fi
# variant: both = clean_50 + randomized_500 (B0 基线用的就是这个);
#          clean_50 = 只用干净域, 2500 个 episode, 冒烟时加载快很多
VARIANT=${VARIANT:-both}

WAN_DIR=${WAN_DIR:-$ROOT/weights/Wan2.2-TI2V-5B}
DA3_WEIGHTS=${DA3_WEIGHTS:-$ROOT/weights/da3metric}
DA3_CODE=${DA3_CODE:-$ROOT/deps/da3}
WS=${WS:-$ROOT/depth_group_ws}

for p in "$WAN_DIR" "$DA3_WEIGHTS" "$DA3_CODE"; do
  if [ ! -e "$p" ]; then
    echo "缺少依赖资产: $p (可用 WAN_DIR= / DA3_WEIGHTS= / DA3_CODE= 覆盖)" >&2
    exit 3
  fi
done

case "$ARM" in
  lv0)  # 深度组臂: 视频流收缩为仅首帧条件(lambda_video=0),全局 timestep=0
    LAMBDA_VIDEO=0.0
    TIMESTEP_MODE=zero
    ;;
  lv1)  # 控制臂: 保留完整视频流(lambda_video=1), 必须用 inherit timestep,
        # 否则视频会被"干净"条件监督而噪声仍按采样 sigma 注入 -> 监督错位
    LAMBDA_VIDEO=1.0
    TIMESTEP_MODE=inherit
    ;;
  *)
    echo "未知 arm: $ARM (只支持 lv0 / lv1)" >&2
    exit 2
    ;;
esac

# ------------------------------------------------------------- 显存预警 ----
TOTAL_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | head -1 | tr -cd '0-9' || echo 0)
if [ -n "$TOTAL_MB" ] && [ "$TOTAL_MB" -lt 60000 ] && [ "$BS" -ge 16 ]; then
  echo "WARNING: 本机单卡显存约 $((TOTAL_MB / 1024))GB,BATCH_SIZE=$BS 很可能放不下。" >&2
  echo "         建议先 BATCH_SIZE=8 GRAD_ACCUM=2 试 (等效全局 batch 不变)。" >&2
  echo "         (80GB A800 上 bs=16 + grad ckpt 的实测峰值是 41.5GB)" >&2
fi

# ----------------------------------------------------------------- 环境 ----
export PATH=$(dirname "$PYBIN"):$PATH
export PYTHONPATH=$REPO
# ~/.local 里若有别的版本的 huggingface_hub / typing_extensions 会抢在 env 前面被导入,
# 造成版本错乱。必须屏蔽 user site —— 代价是 env 自身必须完整。
export PYTHONNOUSERSITE=1
export HF_HOME=${HF_HOME:-$ROOT/hf_cache}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# DeepSpeed's Triton autotune cache defaults to $HOME/.triton — a *network*
# filesystem here, where eight ranks importing DeepSpeed at once race on the
# file's existence check and the loser dies in an atexit hook (after the
# training already finished). sitecustomize.py gives each rank its own cache
# under a local tmpfs; /dev/shm is not /tmp and holds a few MB of kernels.
export TRITON_CACHE_ROOT=${TRITON_CACHE_ROOT:-/dev/shm/openwam_triton}
mkdir -p "$TRITON_CACHE_ROOT" 2>/dev/null || true

# -------------------------------------------------------------- SwanLab ----
export OPENWAM_TRACKER=swanlab
export SWANLAB_API_KEY_FILE=${SWANLAB_API_KEY_FILE:-$WS/secrets/swanlab_api_key}
export SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-$WS/swanlab}
export SWANLAB_MODE=${SWANLAB_MODE:-cloud}
export DEPTH_GROUP_DATA_ROOT=$ROOT

# ----------------------------------------------------------- DA3 teacher ----
export DEPTH_GROUP_TEACHER_MODEL=$DA3_WEIGHTS
export DA3_CODE_ROOT=$DA3_CODE

mkdir -p "$WS/logs" "$WS/ckpt" "$WS/swanlab" "$WS/secrets"
chmod 700 "$WS/secrets" 2>/dev/null || true
if [ ! -s "$SWANLAB_API_KEY_FILE" ]; then
  echo "WARNING: $SWANLAB_API_KEY_FILE 不存在或为空, SwanLab 将无法上传。" >&2
  echo "         把 API key 写进该文件即可 (chmod 600)。" >&2
else
  chmod 600 "$SWANLAB_API_KEY_FILE" 2>/dev/null || true
fi

OUT=$WS/ckpt/${ARM}-run1
LOG=$WS/logs/train_${ARM}_run1.log

echo "=========================================================="
echo " host           : $HOST_TAG"
echo " arm            : $ARM  (lambda_video=$LAMBDA_VIDEO, timestep_mode=$TIMESTEP_MODE)"
echo " repo           : $REPO"
echo " python         : $PYBIN"
echo " data           : $DATA_DIR"
echo " gpus           : $NGPU"
echo " batch/card     : $BS  x grad_accum $GRAD_ACCUM x $NGPU GPU = global $((BS * GRAD_ACCUM * NGPU))"
echo " max_steps      : $STEPS     save_steps: 5000   keep_last_k: $KEEP_LAST_K (全留)"
echo " variant        : $VARIANT   (both = clean_50 + randomized_500)"
echo " output         : $OUT"
echo " log            : $LOG"
echo " swanlab project: openwam-depth-group   run: ${ARM}-run1"
echo "=========================================================="

cd "$REPO"

exec "$TORCHRUN" --nproc_per_node="$NGPU" --master_port="$PORT" \
  scripts/train.py \
  model=dual_system \
  dataloader=robotwin \
  "dataloader.dataset_dir=$DATA_DIR" \
  dataloader.embodiment=aloha-agilex \
  "dataloader.variant=$VARIANT" \
  dataloader.action_mode=eef \
  dataloader.unify_action=true \
  "dataloader.unify_action_map=[0-9,34-43]" \
  "model.video_backbone.model_path=$WAN_DIR" \
  "training.batch_size=$BS" \
  "training.gradient_accumulation_steps=$GRAD_ACCUM" \
  training.dataset_num_workers=0 \
  "training.max_steps=$STEPS" \
  training.save_steps=5000 \
  training.keep_last_k_ckpts=$KEEP_LAST_K \
  "training.lambda_video=$LAMBDA_VIDEO" \
  training.lambda_3d=0.1 \
  "training.output_path=$OUT" \
  "++project.wandb={project:openwam-depth-group,run_name:${ARM}-run1}" \
  ++model.architecture.depth_group.enable=true \
  ++model.architecture.depth_group.grid_hw=[24,20] \
  ++model.architecture.depth_group.readout_layers=[14,19,24,29] \
  "++model.architecture.depth_group.teacher_model=$DA3_WEIGHTS" \
  "++model.architecture.depth_group.teacher_code_root=$DA3_CODE" \
  "++model.architecture.depth_group.timestep_mode=$TIMESTEP_MODE" \
  2>&1 | tee "$LOG"
