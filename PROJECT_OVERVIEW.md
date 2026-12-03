# OpenWAM 表征对照实验 — 项目总览

> 更新时间：2026-11-16
> 用途：理清"目标 → 四组设计 → 代码/产物在哪"的完整脉络

---

## 一、这项工作在做什么

### 1.1 研究问题

**不同的表征，作为"世界模型的预测目标"时，会对策略能力产生什么影响？**

不是"哪个 teacher 涨点更多"，而是一个分析性问题：把世界模型的预测目标从"像素/视频 latent"换成"某种表征"，模型的能力会被推向哪里、牺牲什么。

### 1.2 方法设计

四组共享同一套骨架，**只换预测目标与损失函数**：

| 共同部分 | 说明 |
|---|---|
| 主干 | Wan2.2 DiT（dual_system_self_attn） |
| 辅助流结构 | 480 个 query token（24×20 网格），注入主干做联合自注意力 |
| 读出位置 | DiT 第 14/19/24/29 层，线性头 |
| λ_action | 1.0（四组相同） |
| 精度 / 并行 | bf16，DeepSpeed ZeRO-2，4 卡 |

⚠️ **λ_video 不是共同项，四组不同**：

| 组 | λ_video | 辅助目标 | λ_aux | 损失构成 |
|---|---|---|---|---|
| Baseline (B0) | **1.0** | 无 | — | action + **video flow-matching** |
| 深度 (LV0) | **0.0** | DA3 末帧特征 | 0.1 | action + 深度蒸馏 |
| 光流 (flow) | **0.0** | frame0→2/4/6/8 帧每格位移（8 通道）| 0.1 | action + 光流 L1 |
| DINO | **0.0** | DINOv3 特征（768 维）| 0.1 | action + DINO 蒸馏 |

关键含义：**B0 保留了视频生成目标，三个辅助组把它关掉了**。所以「B0 vs 辅助组」的差异里同时包含
「关闭视频损失」和「加入辅助表征」两个变化，不能单独归因给表征。

### 1.3 评测协议

- 环境：RoboTwin 2.0，`demo_clean` 模式
- 规模：50 个任务 × 每任务 100 集
- 种子：100 个连续随机种子，四组一致（可做逐任务配对比较）
- 指标：成功率（episode 级）

---

## 二、四组核心对照表

| 组 | 训练步数 | batch | λ | 平均成功率 | 相对 B0 |
|---|---|---|---|---|---|
| **Baseline (B0)** | **30,000** | 16 | — | **88.9%** | — |
| 深度 (LV0) | **20,000** | 16 | λ_3d 0.1 | 78.6% | −10.3pp |
| 光流 (flow) | **60,000** | 16 | λ_flow 0.1 | 73.5% | −15.4pp |
| DINO | **20,000** | 16 | λ_dino 0.1 | 48.7% | −40.2pp |

> ⚠️ **四组训练步数不同**（30k / 20k / 60k / 20k），横向比较必须带这个前提。


---

## 三、各组详情

### 3.1 Baseline (B0)

| 项 | 内容 |
|---|---|
| 训练代码 | `/data/ganzhiwen/OpenWAM`（pro6000，git，上游快照 782e3133 + depth 分支） |
| ckpt | `/data/ganzhiwen/openwam_eval/ckpt/checkpoint_step_14000.safetensors` |
| 步数 / batch | **30,000**/ 16 |
| 评测产物 | pro6000 `/data/ganzhiwen/openwam_eval/RoboTwin/eval_result/` |
| 评测 tag | `eval50_w0`~`w3`（42 任务）+ `sm_B0_next10`（补 10 任务）；另有 `sm_B0reg` 小样本 |
| 成绩 | **88.9%** |

### 3.2 深度组 (LV0)

| 项 | 内容 |
|---|---|
| 训练代码 | `/data/ganzhiwen/OpenWAM`（depth_group 由 commit `257c027 T3` 引入） |
| ckpt | `/data/ganzhiwen/openwam_eval/ckpt_lv0_orig/checkpoint_step_20000.safetensors` |
| 变体 | `ckpt_lv0_ns0/`（**noise_std=0.0**，同样的 20k 步，可用于噪声消融）<br>`ckpt_lv0run1_20000/`、`ckpt_depth/`（早期实验） |
| 步数 / batch | 20,000 / 16 |
| 评测产物 | pro6000 同上目录 |
| 评测 tag | `full50_LV0DG_w0` + `w1`（25 + 25 任务，全量） |
| 成绩 | **78.6%** |

### 3.3 光流组 (flow)

| 项 | 内容 |
|---|---|
| 训练代码 | `/data/ganzhiwen/OpenWAM-depthgroup`（含 depth + flow）<br>工作区 `/data/ganzhiwen/flow_group_ws` |
| ckpt（源头） | `/data/ganzhiwen/flow_group_ws/ckpt/flow-20261105-092205/2026-11-05_09-29-03/checkpoint_step_60000.safetensors` |
| ckpt（5880 用于评测） | `/mnt/sdb/ganzhiwen/ganzhiwen/robotwin_eval/ckpt_flow_60000/`<br>sha256 `0487daa0…48f9fa`（已验证） |
| 步数 / batch | 60,000 / 16，每 10k 一档存档（30k/40k/50k 也在） |
| 评测产物 | 5880 `.../RoboTwin/eval_result/<task>/openwam2robotwin_interface/demo_clean/`**`flow60k_clean`** |
| 成绩 | **73.5%** |

### 3.4 DINO 组

| 项 | 内容 |
|---|---|
| 训练代码 | `/data/ganzhiwen/OpenWAM-dino`（三路 aux 齐全）<br>工作区 `/data/ganzhiwen/dino_group_ws` |
| ckpt（源头） | `/data/ganzhiwen/dino_group_ws/ckpt/dino-20261111-102051/2026-11-11_10-25-16/checkpoint_step_20000.safetensors` |
| ckpt（5880 用于评测） | `/mnt/sdb/ganzhiwen/ganzhiwen/robotwin_eval/ckpt_dino_20000/`<br>sha256 `76227c96…4bde22f9`（已验证） |
| 步数 / batch | **20,000** / 16（配置目标是 60k，训练在 11-12 23:51 中断） |
| 评测产物 | 5880 同结构，tag `dino20k_clean` |
| 成绩 | **48.7%**（欠训 + 蒸馏坍缩） |

---

## 四、机器与目录分布

### 4.1 pro6000（172.30.1.236）—— 训练 + B0/LV0 评测

```
/data/ganzhiwen/
├── OpenWAM/                  # git 仓库，depth 分支（上游快照 782e3133）
├── OpenWAM-depthgroup/       # depth + flow
├── OpenWAM-dino/             # depth + flow + dino
├── flow_group_ws/ckpt/       # flow 组训练产物（60k）
├── dino_group_ws/ckpt/       # dino 组训练产物（20k）
├── depth_group_ws/ckpt/      # 早期 depth 小实验（600 步）
└── openwam_eval/             # ★ B0/LV0 的 ckpt 与全部评测产物
    ├── ckpt/                 # B0 @14k
    ├── ckpt_lv0_orig/        # LV0 @20k
    ├── ckpt_lv0_ns0/         # LV0 无噪声变体 @20k
    ├── RoboTwin/eval_result/ # 50 任务，11369 个 mp4
    ├── montage/              # 已做好的对比拼图
    └── fail_videos/          # 已挑出的失败片段
```

### 4.2 5880（10.60.43.33）—— 部署与评测

```
/mnt/sdb/ganzhiwen/ganzhiwen/robotwin_eval/
├── OpenWAM-dg/               # ★ 部署/评测代码（已打 dino 补丁，非 git 仓库）
├── OpenWAM/                  # 评测客户端
├── RoboTwin/                 # 仿真环境（assets 30G）
├── ckpt_flow_60000/          # 光流组（24.8G，已校验）
├── ckpt_dino_20000/          # DINO 组（24.8G，已校验）
├── RoboTwin/eval_result/     # ★ 光流/DINO 的评测产物 + 视频（3720 mp4 / 1.2G）
└── logs/                     # 全部日志 + 进度记录 + 结果 CSV
```

### 4.3 5090（172.30.1.244）—— WSA 参考实现 + 光流 ckpt 副本

```
/data/ganzhiwen/
├── WSA/                      # ★ WSA 参考实现（lerobot），深度组方法的来源
│   ├── src/lerobot/          # 参考 policies 与 teacher 实现
│   ├── checkpoints/WSA-Base-RoboTwin/
│   └── third_party/RoboTwin/ # 参考仿真环境
├── flow_ckpt_60000/          # 光流组 60k ckpt 副本（从 pro6000 拷贝）
├── openpi/                   # OpenPI 相关（与本对照实验无关）
└── analyze_results.py        # 逐任务结果汇总脚本
```

说明：

- 现可正常 `ssh tongjilab-5090` 连接（此前记录的"连接超时"是网络临时状态）；GPU 为 NVIDIA GeForce RTX 5090。
- 本机**没有 OpenWAM 训练/评测代码**，其上 OpenWAM 相关产物只有 `WSA/` 参考实现和 `flow_ckpt_60000/` 权重副本。
- `task_table_final.csv`（Base/深度组的逐任务百分比）据推测是在这台机器上用 `analyze_results.py` 汇总的，但**当前在 `/data/ganzhiwen` 与 `/home/ganzhiwen` 下均未找到该文件**；原始产物已确认在 pro6000 的 `openwam_eval/` 下，汇总逻辑可由该脚本重建。
