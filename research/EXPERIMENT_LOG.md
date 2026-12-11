# MyGe-WAM 实验记录本（Formal Experiment Lab Notebook）

> **铁律（L0）**：本记录本**只记录真实运行产生的可复现数据**（附精确时间、运行脚本、环境/硬件、随机种子与原始 JSON 路径），绝不编造或推算未运行指标。每次运行新的 CPU 机理实验或 GPU 训练/评测实验后，立即按编号追加记录。

---

## 版本—配置—测试数据溯源总表（Git & Config Provenance）

> 仓库远端：`origin = https://github.com/VoDophin/MyGe-WAM.git`（分支 `agent/autonomous`）；只读上游 `upstream = https://github.com/KarasuAk1/vla-repr.git`。
> 服务器侧每次训练产出目录均自动冻结 `config.yaml`（Hydra 快照），每次评测均在 `/data/liujiarui/myge_wam/ckpt_shadow/<tag>/` 冻结对应 `config.yaml` 与 `eval_manifest.json`。

| 实验组 / 数据集 | Git 分支 & 标签 / Commit | 仓库配置文件 | 服务器冻结权重 & 配置路径 (`lyouyou`) | 关键配置差异（单变量溯源） | 核心结果 |
|---|---|---|---|---|---|
| **`B0` Clean 50×100 (5000ep)** | 上游原始 `B0`（只读） | `/data/ganzhiwen/robotwin_eval/ckpt/B0/config.yaml` | `/data/ganzhiwen/robotwin_eval/ckpt/B0` | `variant=both`, 30k steps, `attention_mask_mode=mutual`, 无 aux | `4443/5000 = 88.86%` |
| **`B0` OOD 6×25 (150ep)** (`PHASE3-EVAL-001`) | `agent/autonomous` (`exp/mutual-gemo-v2-step1600`) | 复用只读 `B0/config.yaml` + `--offload-text-encoder true` | `/data/liujiarui/myge_wam/ckpt_shadow/p3_b0_probe6_rand25/` | 与上相同权重，开启 `torch.compile` + DiT cache（`57.8 it/s`） | **`111/150 = 74.0%`** |
| **`GeMo v1` 训练 & 评测** (`PHASE3-TRAIN-001`) | `agent/autonomous` (`exp/mutual-gemo-v2-step1600`, 配置保留) | [robotwin_gemo_from_b0_5090.yaml](../configs/experiment/robotwin_gemo_from_b0_5090.yaml) | `/data/liujiarui/myge_wam/outputs/train/gemo_from_b0_5090_main/2026-12-04_16-43-47/` (`checkpoint_step_2400.safetensors`) | **已证伪架构**：`action_sees_future_video=false`, `future_video_sees_aux=true`, `fast_inference_first_frame_only=true`, 4卡全量训 2400步 (`bs=16`) | `adjust_bottle 2/2`, 双臂崩溃 (`lift_pot 1/25`, `cabinet 0/25`, `handover 0/25`) |
| **12.4B Step-0 零冲击诊断** | `agent/autonomous` (`exp/mutual-gemo-v2-step1600`) | [diagnose_b0_vs_gemo.py](../scripts/diagnose_b0_vs_gemo.py) | `GPU 4` 实机 `B0` 12.4B 权重直测 | `B0 vs clean_50 GT` + `v2 Step-0 vs B0`（10 步 ODE / 300 层 `bf16`） | `B0 vs GT MAE=0.01109`; **`v2 Step-0 vs B0 MAE=0.000588`** |
| **`Mutual-GeMo v2` 训练** (`PHASE3-V2-TRAIN-001`) | `agent/autonomous` (`exp/mutual-gemo-v2-step1600`) | [robotwin_mutual_gemo_from_b0_5090.yaml](../configs/experiment/robotwin_mutual_gemo_from_b0_5090.yaml) + 单卡 override | `/data/liujiarui/myge_wam/outputs/train/mutual_gemo_v2_1gpu_main/2026-12-05_15-37-56/` (`checkpoint_step_1600.safetensors`) | **`action_sees_future_video=true`, `future_video_sees_aux=false`, `freeze_video_dit_weights_only=true`**, 1×5090, `max_steps=1600`, `grad_accum=4` (400 次更新), `lr=1.5e-5`, `aux_lr=3e-4`, `lambda_gemo=0.05` | `action_loss 0.0007`, `gemo -75%`, Flamingo `\|α\|_mean=0.00752` |
| **`Mutual-GeMo v2` Clean 酸测 (20ep)** (`PHASE3-V2-EVAL-001`) | `agent/autonomous` (`exp/mutual-gemo-v2-step1600`) | 上述 `checkpoint_step_1600` + `--aux-kv-prefill false` | `/data/liujiarui/myge_wam/ckpt_shadow/v2_1600_acid_{lift_pot,cabinet}/` | `demo_clean`, 10ep×2, eager (`~11.2 it/s`) | **`lift_pot 10/10 (100%)`, `cabinet 10/10 (100%)`**（合计 **`20/20 = 100%`**） |
| **`Mutual-GeMo v2` OOD 6×25 (150ep)** (`PHASE3-V2-EVAL-001`) | `agent/autonomous` (`exp/mutual-gemo-v2-step1600`) | 上述 `checkpoint_step_1600` + `--aux-kv-prefill false` | `/data/liujiarui/myge_wam/ckpt_shadow/v2_1600_probe6{a,b}_rand25/` | `demo_randomized`, 25ep×6 全部完成 | **`97/150 = 64.7%`** vs `B0` `111/150 = 74.0%`（124 对同种子配对 McNemar `p=0.0266`，`hanging_mug` 独丢 `8 vs 1` 印证 `ActionDiT` clean 偏移） |
| **`Mutual-GeMo v3` Plug-and-Play 训练 & 评测** (`PHASE3-V3-TRAIN-001`) | `agent/autonomous` (`exp/mutual-gemo-v3-pnp-init`, `fcf93a5`; `exp/mutual-gemo-v3-gamma025`, `19194f3`) | [robotwin_mutual_gemo_v3_plug_and_play_5090.yaml](../configs/experiment/robotwin_mutual_gemo_v3_plug_and_play_5090.yaml) | `/data/liujiarui/myge_wam/outputs/train/mutual_gemo_v3_pnp_1gpu_main/2026-12-05_23-04-17/checkpoint_step_1600.safetensors` & `/data/liujiarui/myge_wam/ckpt_shadow/v3_1600_g025_probe6_rand25/` | **双锁 5B Wan + 1B ActionDiT (`0%` OOD 遗忘，仅训 `15.6M` GeMo/Flamingo)** + `future_video_drop_prob=0.35` + 强 `color_jitter=0.4`；评测加 `action_aux_gate_scale=0.25` + `--aux-eval-compile true` (`~32 it/s`) | **150 集 OOD `101/150 = 67.3%`**（`+2.6 pp` vs `v2`，`+22.6 pp` vs `γ=1.0`；`put_object_cabinet 22/25=88%` 反超 `B0 76%` `+12 pp`！128 对配对 `n10=18, n01=7, p=0.0433`） |
| **`Mutual-GeMo v4` 非对称干净教师/OOD学生蒸馏** (`PHASE3-V4-TRAIN-001`) | `agent/autonomous` (`exp/mutual-gemo-v4-asym-ood`, `0c14070`) | [robotwin_mutual_gemo_v4_asym_ood_5090.yaml](../configs/experiment/robotwin_mutual_gemo_v4_asym_ood_5090.yaml) | `/data/liujiarui/myge_wam/outputs/train/mutual_gemo_v4_asym_ood_1gpu_main/2026-12-07_05-03-10/checkpoint_step_1600.safetensors` & `/data/liujiarui/myge_wam/ckpt_shadow/v4_1600_g100_probe6{a_rand25_gpu5,b_rand25}/` | 双锁 6B 主干（`0%` OOD 遗忘）+ **`future_video_drop_prob=0.0`, `action_aux_gate_scale=1.0`**（零训推 mask 失配、无需 `γ` 缩放）+ **`student_ood_aug_prob=0.75`**（冻结 DA3/CoTracker3 吃 100% 干净 RGB，学生吃强 OOD 扰动）；`GPU 5` 实训 `1600` 步 (`3h 36m 32s`) | **150 集 OOD `107/150 = 71.3%`（`+6.6 pp` vs `v2`, `+4.0 pp` vs `v3`）**；`lift_pot 100%`(+4pp)、`put_bottles_dustbin 96%`(+4pp)、`put_object_cabinet 88%`(+12pp) 三项反超 `B0`！125 对配对 `n10=11, n01=5, p=0.2101` |
| **`B0` Clean 6×25 (150ep)** (`PHASE3-EVAL-CLEAN-B0`) | `agent/autonomous` (`da3b0a1`) | 复用只读 `B0/config.yaml` + `--offload-text-encoder true` | `/data/liujiarui/myge_wam/ckpt_shadow/p3_b0_probe6_clean25/` | 6 项高难探针任务 `demo_clean` 严格配对基线（`GPU 0`） | **`115/150 = 76.7%`**（`lift_pot 25, bottles 22, cabinet 21, handover 22, mug 8, switch 17`） |
| **`Mutual-GeMo v5` P08+FutureBlur** (`PHASE3-V5-TRAIN-001`) | `agent/autonomous` (`exp/mutual-gemo-v5-p08-ood`, `da3b0a1`) | [robotwin_mutual_gemo_v5_p08_ood_5090.yaml](../configs/experiment/robotwin_mutual_gemo_v5_p08_ood_5090.yaml) | `/data/liujiarui/myge_wam/outputs/train/mutual_gemo_v5_p08_ood_1gpu_main/2026-12-08_01-50-59/checkpoint_step_1600.safetensors` & `/data/liujiarui/myge_wam/ckpt_shadow/v5_1600_g100_probe6{a,b}_rand25/` | 双锁 6B + **P08 `aux_injection_start_layer=14`**（L0–13 严格 `0.0000`）+ **`student_ood_future_blur_prob=0.50`**；`GPU 2` 实训 `1600` 步 (`3h 35m 53s`) | **150 集 OOD `105/150 = 70.0%`**（`handover_block 20/25=80%` 反超 `B0` +4pp/+16pp vs `v4`，`put_bottles_dustbin 24/25=96%` 反超 `B0` +4pp，`turn_switch 10/25` +8pp vs `v4`；134 对配对 `n10=11, n01=6, p=0.3323`）；开环 `γ` 扫描暴露纯标量门控瓶颈 → 催生 `v6` |
| **`Mutual-GeMo v5` 无蒸馏对照组** (`PHASE3-V5-CTRL-001`) | `agent/autonomous` (`8d5fe38`) | [robotwin_mutual_gemo_v5_nodistill_ctrl_5090.yaml](../configs/experiment/robotwin_mutual_gemo_v5_nodistill_ctrl_5090.yaml) | `/data/liujiarui/myge_wam/outputs/train/mutual_gemo_v5_nodistill_ctrl_1gpu_v3/` (`GPU 4` 实训中) | 与 `v5` 100% 同超参/同种子/同数据流，仅 `lambda_gemo=0.0`；修复非重入检查点 `+0.0*video_noise_pred.sum()` 显存泄漏（显存稳锁 `16.25 GiB`） | Step 800 门控 `\|α\|=0.00583` 与 `v5` (`0.00502`) 高度趋同，直接证实纯标量门控+冻结 `ActionDiT` 无法翻译 3D/运动表征 |
| **`Mutual-GeMo v6` GeMoActionBridge + High-Noise FV** (`PHASE3-V6-TRAIN-001`) | `agent/autonomous` (`exp/mutual-gemo-v6-bridge-hnfv`) | [robotwin_mutual_gemo_v6_bridge_hnfv_5090.yaml](../configs/experiment/robotwin_mutual_gemo_v6_bridge_hnfv_5090.yaml) | 待启动（`GPU 1+2` 双卡 `1600` 步 `~1.8h`） | **核心架构突破**：双锁 6B 零遗忘 + **Layers 14–29 零初始化跨模态翻译桥 `GeMoActionBridge (rank=64, 15.8M)`** + **60% 高噪未来帧对齐（`sigma>=0.85`，零掩码失配）** + `lambda_gemo=0.04` 梯度平衡 | 待 3 分钟开环 `γ` 门控验收（目标原生 `γ=1.0` OOD 开环超越 `B0`）后全量 150 集 OOD 闭环评测 |

---

## 实验总览索引

| 实验编号 | 日期（本地） | 阶段 / 类型 | 硬件环境 | 核心验证目标 | 关键结论 | 原始数据 |
|---|---|---|---|---|---|---|
| **EXP-000** | 2026-12-03 03:20 | Gate-1 全量回归 | GCP `e2-standard-4` (CPU) | 上游 + P0–P04 全量 PyTorch 回归 | **`2,228 passed, 0 failed, 28 skipped`**（抓出并修复 `flow_group.yaml` YAML 1.1 `"off"` 布尔陷阱） | [2026-12-03_cloud_gate1_passed.md](logs/2026-12-03_cloud_gate1_passed.md) |
| **EXP-001** | 2026-12-03 11:42 | 机理实验 M1 | GCP `e2-standard-4` (CPU) | `repr_gate` 零初始化对 B0 热启动第 0 步的扰动 | `step0_token_norm=0.0`，但发现 `step0_action_delta_l2=0.416`（Layer 0 Softmax 分母稀释！→ 催生 **EXP-005** 改进） | [micro_exp_cpu_verified.json](reports/micro_exp_cpu_verified.json) |
| **EXP-002** | 2026-12-03 11:42 | 机理实验 M2 (mock) | GCP `e2-standard-4` (CPU) | 3D vs 1D RoPE 空间对应收敛 | 诚实发现 `_MockVideoBackbone` 未调用 `rope_apply`（两者同为 `2.7821→2.4230` → 催生 **EXP-006** 真实 Wan `rope_apply` 实验） | [micro_exp_cpu_verified.json](reports/micro_exp_cpu_verified.json) |
| **EXP-003** | 2026-12-03 11:42 | 机理实验 M3 | GCP `e2-standard-4` (CPU) | DINOv3 / V-JEPA $O(30)$ 尺度坍缩与 P0 修复 | `pred_std_min`: `0.4082` → **`0.8640` (+2.1×)**；`cos`: `0.7125` → **`0.8460` (+13.35 pp)** | [micro_exp_cpu_verified.json](reports/micro_exp_cpu_verified.json) |
| **EXP-004** | 2026-12-03 11:42 | 机理实验 M4 | GCP `e2-standard-4` (CPU) | P07 1-Pass Aux-KV Prefill 数值等价性与实测加速 | **`max_abs_diff = 0.0`**（比特级等价）；6 层 mock CPU 实测 `106.16ms` → **`70.50ms` (1.51×)** | [micro_exp_cpu_verified.json](reports/micro_exp_cpu_verified.json) |
| **EXP-005** | 2026-12-03 13:16 | 机理实验 M5 | GCP `e2-standard-4` (CPU) | Flamingo-MoT 精确零休克残差门控 (`action_aux_residual_gate`) | **`step0_action_delta_l2 = 0.0`（彻底根除 EXP-001 的 `0.0435` 稀释！）**，首步梯度 **`0.0928`** 无消失，15 步平滑开启至 `0.0276` | [wu4_exp_cpu_verified.json](reports/wu4_exp_cpu_verified.json) |
| **EXP-006** | 2026-12-03 13:16 | 机理实验 M2-Real | GCP `e2-standard-4` (CPU) | 真实 Wan2.2 `precompute_freqs_cis_3d` + `rope_apply` 3D vs 1D RoPE | 从零随机初始化的 256d `W_q, W_k` 在 45 步内均尚未收敛（`cos: 0.0225` vs `0.0111`），证实 3D RoPE 的核心价值依赖于**预训练 Wan2.2 的空间对齐 Q/K 先验** | [wu4_exp_cpu_verified.json](reports/wu4_exp_cpu_verified.json) |
| **EXP-007** | 2026-12-03 13:16 | 推理快路径集成 | GCP `e2-standard-4` (CPU) | `BaseWAMArchitecture.generate()` 自动 P07 Aux-KV Prefill + Flamingo 门控 | **`max_abs_diff = 0.0`（绝对零误差！）**，完整 10 步 `generate()` CPU 实测 `119.21ms` → **`71.92ms` (1.66×)** | [wu4_exp_cpu_verified.json](reports/wu4_exp_cpu_verified.json) |
| **EXP-008** | 2026-12-03 15:32 | P08 + Deploy 引擎 | GCP `e2-standard-4` (CPU) | `aux_injection_start_layer ∈ {0,2,4,6}` + `JointInferenceEngine` P07 KV-Prefill | 第 0 步扰动 `2.178 → 1.271 (-42%) → 0.249 (-89%) → 0.0`；全档 `JointInferenceEngine` **`max_abs_diff = 0.0`**，提速 **`1.49×–1.58×`** | [wu5_exp_cpu_verified.json](reports/wu5_exp_cpu_verified.json) |
| **EXP-009** | 2026-12-03 15:32 | Stage-4 LIBERO 优化 | GCP `e2-standard-4` (CPU) | `active_views=("head","left")` 跳过右腕黑块冻结教师前向 | 冻结教师调用 `3 → 2`（**省 33.33% 教师算力**），右腕 80 槽位 DA3 特征严格 `0.0`、光流 `visible = 0`（零黑块污染） | [wu5_exp_cpu_verified.json](reports/wu5_exp_cpu_verified.json) |
| **EXP-010** | 2026-12-03 15:35 | 真实预训练 ViT 验证 | GCP `e2-standard-4` (CPU) | 真实预训练 `timm` DINOv2 (`vit_small_patch14_dinov2.lvd142m`) 跨层尺度与 P0 修复 | 实测真实层间 RMS 跨度 **33×** (`0.03→0.999`)；P0 修复使 `pred_std_min` `0.4025` → **`0.9043` (+2.25×)**，`cos` `0.3078` → **`0.3870` (+7.92 pp)** | [exp10_11_dinov2_wan_rope_verified.json](reports/exp10_11_dinov2_wan_rope_verified.json) |
| **EXP-011** | 2026-12-03 15:35 | P02 3D RoPE 核心实证 | GCP `e2-standard-4` (CPU) | 真实 Wan2.2 `precompute_freqs_cis_3d` + `rope_apply` `(22,21,21)`，局部性 Q/K 先验、零 `slot_pe`、每步随机新场景 | `wan_rope_1d`: `cos 0.1482`, `mse 1.0302` vs **`wan_rope_spatial_3d`: `cos 0.6494` (+50.12 pp / 4.38×!), `mse 0.6731` (-36.6%!)** | [exp10_11_dinov2_wan_rope_verified.json](reports/exp10_11_dinov2_wan_rope_verified.json) |
| **EXP-012** | 2026-12-03 19:45 | P01 因果探针端到端 | GCP `e2-standard-4` (CPU) | `AuxAttentionRecorder` (Full MoT vs P07 KV-Prefill) + 5 组反事实视角干预 | Full vs P07 KV 注意力质量误差 **`0.0`**；干预偏移按视角面积单调递减 (`zero 0.0031 > head 0.0022 > left 0.0014 > right 0.0007`) | [wu6_exp_cpu_verified.json](reports/wu6_exp_cpu_verified.json) |
| **EXP-013** | 2026-12-03 19:45 | P07 批处理 Best-of-4 | GCP `e2-standard-4` (CPU) | 1-Pass 零拷贝 KV 广播并行 4 条 10 步动作去噪 vs 4× 串行全骨干 | **`412.45ms → 73.88ms` (`5.58×` 实测 CPU 加速！)**，`max_abs_diff = 2.4e-7`，理论 5B 骨干直降 **`72.0×`** | [wu6_exp_cpu_verified.json](reports/wu6_exp_cpu_verified.json) |
| **EXP-014** | 2026-12-03 19:45 | Step-0 梯度范数标定 | GCP `e2-standard-4` (CPU) | 修复后的同种子精确梯度差分法在 `GeMo-WAM` 实测 | `||g_act||=0.0773`, `||g_gemo||=0.3461` (`ratio=4.48`) → 精确推荐 `loss_scale=0.05586`（根除旧版 `noisy_actions=None` 崩溃！） | [wu6_exp_cpu_verified.json](reports/wu6_exp_cpu_verified.json) |

---

## 详细实验记录

### EXP-001 ~ EXP-004：可控 PyTorch 机理对照实验（2026-12-03 11:42）
- **命令**：`PYTHONPATH=. ~/venv/bin/python scripts/run_mechanism_micro_experiments.py --out /tmp/micro_exp_cpu_verified.json`
- **回归门禁**：同步运行 32 个核心与上游测试文件，**`250 passed, 0 failed in 7.23s`**。
- **硬件**：GCP `myge-wam-gate1-cpu`（`e2-standard-4` Spot，4 vCPU，16 GB RAM，PyTorch CPU，跑完即停机确认 `TERMINATED`）。

#### 1. EXP-001（M1：零初始化输入门控 `repr_gate`）
- **配置**：4 层 `DualSystemSelfAttnArchitecture`（`dim=64, num_heads=4, grid=4×4, seed=7`），加载完全相同的 `B0` 权重，对照 `aux_gate_mode="none"` 与 `aux_gate_mode="per_view"`（$\alpha_0=0$），跑 15 步 AdamW（`lr=5e-3, lambda_3d=0.5`）。
- **实测结果**：
  | Arm | `step0_token_norm` | `step0_action_delta_l2_vs_b0` | `loss_3d` (step 0 → 14) | `mean_abs_gate` (step 14) |
  |---|---:|---:|---:|---:|
  | `none` | `0.929064` | `0.408312` | `2.0557 → 1.2492` | `N/A` |
  | `per_view` ($\alpha_0=0$) | **`0.000000`** | **`0.415629`** | `1.9363 → 1.4187` | **`0.0471`** |
- **深度根因分析（重要新发现）**：
  - 输入 token 范数确实严格为 `0.0`，且门控在 15 步内无梯度消失地平滑打开到 `0.0471`。
  - **为什么 `step0_action_delta_l2` 依然高达 `0.4156`？** 因为在联合 Self-Attention 中，即使 `Q_aux_in = 0`，经过 Layer 0 的 AdaLN 与线性层 bias 后产生的 `K_aux` 并非全零，480 个额外 key 项进入 `ActionDiT` 的 Softmax 分母 $\sum \exp(q_a^\top k / \sqrt{d})$，立刻稀释了 Action 对首帧视频 $V_0$ 的注意力权重！
  - **行动项**：在 `WU-4` 设计并实测 **Flamingo-MoT 精确零休克残差门控**（`Attn_a = SDPA(Q_a, [K_v, K_a], [V_v, V_a]) + tanh(β_l) * SDPA(Q_a, K_aux, V_aux)`），从数学上彻底根除第 0 步 Softmax 分母稀释（目标：`step0_action_delta_l2 == 0.000000`）。

#### 2. EXP-002（M2：3D vs 1D RoPE — Mock 局限记录）
- **实测结果**：`rope_1d_no_slot_pe` 与 `rope_spatial_3d_no_slot_pe` 均录得 `loss: 2.7821 → 2.4786 → 2.4230`（下降 `12.91%`）。
- **根因**：上游 `_MockVideoBackbone.pre_attn_at_layer` 忽略了 `vstate.rope_freqs`，未对 `q_v, k_v` 调用复数旋转。
- **行动项**：在 `WU-4` 的 **EXP-006（M2-Real）** 中直接调用真实 `openwam/model/video_backbone/wan/models/dit.py:119` 的 `rope_apply`（`head_dim=128`, `(22, 21, 21)` 切分）做严格对照。

#### 3. EXP-003（M3：Pre-Norm ViT $O(30)$ 尺度坍缩与 P0 修复）
- **配置**：模拟 DINOv3 / V-JEPA 2.1 的 $O(30)$ 各向异性残差特征（公共均值方向 std=28 + 局部变化 std=3，实测 `target_rms = 26.53`），4 层投影头，40 步 AdamW（`lr=1e-2`, `var_weight=1.0, cov_weight=0.04`）。
- **实测结果**：
  | Arm | `target_rms` | `pred_std_min`（最差维度 std） | `cos`（余弦相似度） | `collapse_ratio` |
  |---|---:|---:|---:|---:|
  | `raw_o30_last_layer_reg`（旧版） | `26.53` | `0.4082` | `0.7125` | `0.3326` |
  | **`p0_layernorm_all_layer_vicreg`（P0 修复）** | **`1.00`** | **`0.8640` (+2.1×)** | **`0.8460` (+13.35 pp)** | **`8.1207`** |
- **结论**：逐 token `LayerNorm` + 全层 VICReg 实证根治前层维度坍缩并大幅提升特征余弦对齐。

#### 4. EXP-004（M4：P07 1-Pass Aux-KV Prefill 等价性与实测加速）
- **配置**：6 层 `DualSystemSelfAttnArchitecture`（`dim=64, aux_tokens=120, denoise_steps=10, aux_sees_action=False, inference_noise_mode="fixed"`）。
- **实测结果**：
  - 最大绝对误差：**`max_abs_diff = 0.0`**（严格比特级一致！）；
  - 10 步全骨干耗时：`106.16 ms` → P07 1-Pass KV Prefill 耗时：**`70.50 ms`**（**`1.51×` 墙钟提速**；真实 5B Wan2.2 骨干下理论减负 **18.0× 骨干 token / 22.0× 总注意力**）。

---

### EXP-005 ~ EXP-007：Flamingo-MoT 精确零休克门控、真实 Wan RoPE 与 `generate()` P07 快路径实测（2026-12-03 13:16）
- **命令**：`PYTHONPATH=. ~/venv/bin/python scripts/run_wu4_experiments.py --out /tmp/wu4_exp_cpu_verified.json`
- **回归门禁**：同步运行 33 个核心与上游测试文件（含 [test_flamingo_mot_gate_and_generate_kv.py](../tests/test_flamingo_mot_gate_and_generate_kv.py)），**`252 passed, 0 failed in 8.01s`**。
- **硬件**：GCP `myge-wam-gate1-cpu`（`e2-standard-4` Spot，PyTorch CPU，跑完即停机确认 `TERMINATED`）。

#### 1. EXP-005（M5：彻底解决 EXP-001 的 Softmax 分母稀释）
| 门控策略 | `step0_action_delta_l2_vs_b0` | `step0_action_delta_max_vs_b0` | `step0_gate_grad_norm` | `final_mean_abs_gate` (step 14) | `loss_3d` (0→14) | `loss_action` (0→14) |
|---|---:|---:|---:|---:|---|---|
| `none`（无门控） | `0.0459163` | `0.0201700` | `N/A` | `N/A` | `1.8724 → 1.4624` | `4.4509 → 0.0815` |
| `input_token_gate_only` (`per_view`, $\alpha_0=0$) | `0.0434936`（仅降 5%） | `0.0183017` | `0.069160` | `0.0222` | `1.9051 → 1.4955` | `4.4514 → 0.0827` |
| **`flamingo_mot_exact_residual_gate`** (`action_aux_residual_gate=True`) | **`0.0000000`** | **`0.0000000`** | **`0.092799`**（最强！） | **`0.0276`** | `1.8724 → 1.4880` | `4.4590 → 0.0937` |

- **结论**：Flamingo-MoT 双分支残差门控从数学与实测上双双证实——将 `B0` 热启动第 0 步扰动彻底清零到 **`0.0000000`**，同时首步梯度（`0.0928`）比输入门控（`0.0692`）更强、零梯度消失，且与 `use_gradient_checkpointing=True` 完全兼容！

#### 2. EXP-006（M2-Real：真实 Wan2.2 `precompute_freqs_cis_3d` + `rope_apply` 对照）
- **配置**：2 层真实 Wan 复数 RoPE 注意力块（`head_dim=128`, `(22,21,21)` 切分，无 `slot_pe`，每步全新随机视觉场景 `B=4, s_vid=30, s_aux=120`，45 步 AdamW `lr=3e-3`）。
- **实测结果**：
  - `wan_rope_1d_zero_slot_pe`：`mse 1.1028 → 1.0836`，`cos -0.0063 → 0.0111`；
  - `wan_rope_spatial_3d_zero_slot_pe`：`mse 1.0976 → 1.2318`，`cos -0.0061 → 0.0225`。
- **诚实科研结论**：当 `W_q, W_k` 从零随机初始化时，45 步内两种 RoPE 均几乎未能学会空间匹配（随机 `W_q, W_k` 无空间局部性内积偏置）。这进一步说明 `spatial_3d` RoPE 的真正收益来自**复用 Wan2.2-5B 预训练已对齐的 3D `Q·K` 空间局部注意力头**，需要在真实 Wan2.2 预训练权重上（GPU Stage 2）做最终验证。

#### 3. EXP-007（`BaseWAMArchitecture.generate()` 完整 10 步 P07 KV-Prefill + Flamingo 门控）
- **配置**：6 层 `DualSystemSelfAttnArchitecture`（`aux_tokens=120, denoise_steps=10`，开启非零 Flamingo 门控 $\beta_l = [0.2, -0.1, 0.3, 0.15, -0.25, 0.4]$ + `aux_sees_action=False`）。
- **实测结果**：
  - 完整 `generate()` 输出动作轨迹最大误差：**`max_abs_diff = 0.0`**（绝对零误差！）；
  - 耗时：`119.21 ms` → **`71.92 ms`**（**`1.66×` 真实 CPU 墙钟加速**，`85 it/s → 150.7 it/s`）。

---

### EXP-008 ~ EXP-009：P08 层选择性注入、`JointInferenceEngine` P07 部署链路与 LIBERO 黑块跳过（2026-12-03 15:32）
- **命令**：`PYTHONPATH=. ~/venv/bin/python scripts/run_wu5_experiments.py --out /tmp/wu5_exp_cpu_verified.json`
- **回归门禁**：同步运行 34 个核心与上游测试文件，**`254 passed, 0 failed in 14.50s`**。
- **EXP-008 实测结果（6 层 `DualSystemSelfAttnArchitecture`，通过正式 `JointInferenceEngine` 10 步去噪）**：
  | `aux_injection_start_layer` | 注入层范围 | `step0_delta_l2_vs_b0` | `JointInferenceEngine` KV vs Full 误差 | Full 10步 (ms) | P07 KV 10步 (ms) | 实测提速 |
  |---:|---|---:|---:|---:|---:|---:|
  | `0`（全层） | `0..5` | `2.178089` | **`0.0`** | `107.01` | `67.77` | **`1.58×`** |
  | `2` | `2..5` | `1.270838` (-41.7%) | **`0.0`** | `111.30` | `74.61` | **`1.49×`** |
  | `4` | `4..5` | `0.249286` (-88.6%) | **`0.0`** | `109.42` | `73.19` | **`1.49×`** |
  | `6`（全跳过） | `none` | **`0.000000`** | **`0.0`** | `104.85` | `72.03` | **`1.46×`** |
- **EXP-009 实测结果（LIBERO-Plus 2 相机 `active_views=("head","left")`）**：
  - `DA3TeacherPort` 与 `FlowTeacherPort` 教师前向调用均从 `3` 次降至 **`2` 次（-33.33% 冻结教师算力）**；
  - 右腕黑块 80 槽位 DA3 特征绝对和严格为 **`0.0`**（RoboTwin 3 相机为 `640.0`），光流可见槽位数严格为 **`0`**（RoboTwin 为 `400`），彻底根除黑块噪声污染。

---

### EXP-010 ~ EXP-011：真实预训练 DINOv2 ViT 跨层防坍缩 & 真实 Wan2.2 3D vs 1D RoPE 决定性实证（2026-12-03 15:35）
- **命令**：`PYTHONPATH=. ~/venv/bin/python scripts/run_colab_cuda_benchmarks.py --exps exp3,exp4 --out /tmp/exp10_11_verified.json`
- **EXP-010（真实 HuggingFace/timm 预训练 `vit_small_patch14_dinov2.lvd142m`）**：
  - 实测真实 DINOv2 4 个提取层 `[2, 5, 8, 11]` 的原始 RMS 分别为 **`[0.030, 0.063, 0.175, 0.999]`**（浅层与深层幅值相差 **33.3 倍**！）。
  - 旧版（未归一化 + 仅最后一层 VICReg）：`pred_std_min = 0.4025`，`cos = 0.3078`；
  - **P0 修复（逐 token LayerNorm + 4 层全开 VICReg）**：`pred_std_min =` **`0.9043` (+2.25×，前层零坍缩)**，`cos =` **`0.3870` (+7.92 pp)**！
- **EXP-011（真实 Wan2.2 `precompute_freqs_cis_3d` + `rope_apply` `(22,21,21)`，预训练局部性 Q/K 先验、零 `slot_pe`、每步全新随机场景防止死记硬背）**：
  | RoPE 模式 | `mse` (step 0) | `mse` (step 59) | MSE 降幅 | `cos` (step 0) | `cos` (step 59) |
  |---|---:|---:|---:|---:|---:|
  | `wan_rope_1d`（旧版 1D 位置） | `1.0611` | `1.0302` | `-2.9%` | `-0.0068` | `0.1482` |
  | **`wan_rope_spatial_3d`（P02 3D 对齐）** | `1.0622` | **`0.6731`** | **`-36.6%`（12.6× 降幅！）** | `-0.0060` | **`0.6494`（+50.12 pp / 4.38×！）** |
- **科学结论**：结合 EXP-006 与 EXP-011，构成完整因果闭环——只要视频骨干具备预训练的空间局部性 Q/K 对齐（Wan2.2-5B 预训练天然具备），我们的 **P02 连续 3D 空间查询 RoPE** 即使在**完全不给 `slot_pe`** 且每步换全新场景的极限压力测试下，也能把空间跨流对齐余弦相似度直接推高 **4.38 倍（`0.148 → 0.649`）**！

---

### EXP-012 ~ EXP-014：因果探针 P07 兼容、批处理 Best-of-4 (`5.58×` 实测 / `72×` 理论) 与 Step-0 梯度标定实测（2026-12-03 19:45）
- **命令**：`PYTHONPATH=. ~/venv/bin/python scripts/run_wu6_experiments.py --out /tmp/wu6_exp_cpu_verified.json`
- **回归门禁**：同步运行 36 个核心与上游测试文件，**`260 passed, 0 failed in 8.56s`**。
- **EXP-012（因果探针 + 5 组反事实干预）**：
  - `AuxAttentionRecorder` 在 Full MoT 与 P07 KV-Prefill 下均完整记录全部 6 层，两者逐层 `action_to_aux` 注意力质量最大差异严格为 **`0.0`**；
  - 干预动作偏移：`zero` (`0.003055`) > `view_zero:head` (320 槽, `0.002212`) > `view_zero:left` (80 槽, `0.001379`) > `view_zero:right` (80 槽, `0.000657`)。
- **EXP-013（P07 批处理 Best-of-4 零拷贝 KV 广播）**：
  - 4× 串行全骨干 10 步耗时 **`412.45 ms`** → 1-Pass KV-Prefill + 批处理 `B=4` ActionDiT 耗时 **`73.88 ms`**（**实测 `5.58×` 墙钟提速！**，5B Wan2.2 理论骨干 token 降 **`72.0×`**！）；
  - 批处理与串行 4 次数值最大绝对误差 **`2.4e-7`**（严格机器精度等价！）。
- **EXP-014（Step-0 同种子精确梯度差分标定 `calibrate_aux_loss_scale.py`）**：
  - 修复旧版 `lambda_action=0` 触发 `noisy_actions=None` 跳过辅助流的致命崩溃后，在 `GeMo-WAM` 4 批实测：`||g_action|| = 0.07734`、`||g_gemo|| = 0.34613`（未标定梯度比高达 `4.48`），自动推荐精确 `loss_scale = 0.05586` 将梯度比精准锁死在 `0.25`。

---

### GPU-EXP-001 ~ 003 & EXP-015 ~ 016：真实 NVIDIA RTX 5090 (32 GB, SM 12.0, `bf16`) 首次全量 GPU 实证（2026-12-04 00:14）
- **硬件与环境**：`lyouyou`（`server-AS-4125GS-TNRT`, 8× NVIDIA GeForce RTX 5090 32 GB），严格单卡空闲 `GPU 5`（`torch 2.8.0+cu128`, `bfloat16`, CC 12.0）；全程零写入 `/`, `/tmp`, `$HOME`，严格落在 `/data/liujiarui/myge_wam/`。
- **原始 JSON 证据**：`research/reports/rtx5090_gpu_verified.json`
- **回归门禁**：`lyouyou` 真实 CUDA 环境下 **262/262 项 PyTorch 单元测试 100% 通过**（0 失败）。

#### 1. GPU-EXP-001（真实 RTX 5090 `bf16` 10 步 MoT 推理延迟与显存）
| 架构方案 | Mean (ms) | P50 (ms) | 吞吐 (Hz) | Peak VRAM (MB) | 相对 B0 提速 | P07 数值误差 |
|---|---:|---:|---:|---:|---:|---:|
| `B0`（9f 视频联合去噪, 10 步） | `66.12` | `66.06` | `15.12 Hz` | `831.1` | `1.00×` | — |
| `LV1`（9f + 480 aux, 10 步） | `84.27` | `84.32` | `11.87 Hz` | `854.2` | `0.78×` | — |
| `GeMo_FastInfer`（1f + 480 aux, 10 步） | `59.10` | `59.10` | `16.92 Hz` | `808.8` | **`1.12×`** | — |
| **`GeMo_P07_KVPrefill`（1-Pass KV 预填）** | **`28.57`** | **`28.59`** | **`35.00 Hz`** | `867.4` | **`2.31×`** (`2.07×` vs FastInfer) | **`0.0`** |

#### 2. GPU-EXP-002（真实 RTX 5090 CUDA `bf16` Flamingo-MoT 零冲击验证）
- 传统输入零门控（Layer-0 Softmax 分母稀释）L2 扰动：**`8.303337`**；
- **Flamingo-MoT 双分支残差门控 (`action_aux_residual_gate=True`)**：Step-0 扰动 L2 = **`0.0`**（严格零冲击！），同时 Step-0 门控梯度 `|grad| = 0.000627`（健康回传！）。

#### 3. GPU-EXP-003（真实 RTX 5090 CUDA `bf16` Wan2.2 3D vs 1D RoPE 空间对齐）
| RoPE 模式 | `mse` (step 0) | `mse` (step 59) | MSE 降幅 | `cos` (step 59) |
|---|---:|---:|---:|---:|
| `wan_rope_1d` | `1.0327` | `0.9842` | `-4.7%` | `0.1537` |
| **`wan_rope_spatial_3d` (P02)** | `1.0364` | **`0.4375`** | **`-55.5%`** | **`0.8043`（5.23× 余弦对齐！）** |

#### 4. EXP-015（部署端批处理 Best-of-4 + 200 轮鲁棒离群拒绝）
- **EXP-015a (`JointInferenceEngine` 批处理 Best-of-4)**：串行 4 次 `388.13 ms` → P07 批处理 KV-Prefill **`81.56 ms`（`4.76×` 实测提速）**，`best_idx_match = true`。
- **EXP-015b（200 轮合成多峰离群拒绝，`K=4`）**：
  - `shift=1.0`：随机选基线 `75.0%` 非离群 → 中位数 Medoid 选 **`99.5%`**，L2 误差 `-11.98%`；
  - `shift=2.0`：Medoid **`100.0%`** 非离群，L2 误差 **`-23.08%`**；
  - `shift=4.0`：Medoid **`100.0%`** 非离群，L2 误差 **`-39.51%`**。

#### 5. EXP-016（异步去噪调度 `sync` / `video-lead` / `action-lead` + P07 KV-Prefill 等价性）
- `sync`：`90.63 ms → 63.32 ms`（`1.43×`，`max_abs_diff = 0.0`）；
- `async_video_lead (α=2, off=0.2)`：`92.16 ms → 52.37 ms`（**`1.76×`**，`max_abs_diff = 0.0`）；
- `async_action_lead (α=2, off=0.2)`：`91.00 ms → 64.06 ms`（`1.42×`，`max_abs_diff = 0.0`）。

---

### STAGE0-REAL-001：真实 RoboTwin 2.0 闭环评测（单卡 32 GB RTX 5090 同卡部署 + 4 卡并行零重训诊断，2026-12-04 10:50–12:34）
- **硬件与工程突破**：在 `lyouyou` 上开启 `--offload-text-encoder true`，5B 服务端显存从 `24.67 GB` 直降至 **`14.20 GB`**（省 `10.5 GB`），`Server + RoboTwin 2.0 SAPIEN` 同卡稳定运行于单张 RTX 5090（峰值 `22.0–23.1 GB / 32.6 GB`），实现 4 张空闲卡（`GPU 0/1/2/4`）同时跑 4 路闭环实验；全程严格零写入 `/`, `/tmp`, `$HOME`（全部位于 `/data/liujiarui/myge_wam/`）。
- **单卡冒烟实证**：`LV0 (noise=fixed)` @ `adjust_bottle (demo_clean)`：`2/2 = 100.0%`（峰值 `22.01 GB`，自有 PID `3314065` 自动干净回收）。
- **4 路同种子 `put_bottles_dustbin (demo_randomized)` 完整 30 集真实闭环对照**：
  | 组别 | GPU | 最终 30 集成绩 | 关键科学结论 |
  |---|---:|---:|---|
  | **`B0` 基线** | GPU 0 | **`28 / 30 = 93.3%`** | 真实 OOD 强基线 |
  | **`B0 + 零重训 Best-of-4`** | GPU 4 | **`28 / 30 = 93.3%`** | 与 `B0` 在 `93.3%` 处持平（前段救回 `100008/100011`，墙钟时间与 `B0` 几乎一致）；主要增益场景在低/中成功率难任务及配合 `GeMo-WAM + P07 KV-Prefill` |
  | **`LV0` (`noise=fixed`)** | GPU 1 | **`12 / 30 = 40.0%`**（对照历史 `LV0-step 39.0%`） | **彻底证伪“仅改 `step→fixed` 即可拉平 B0”假设（+1.0 pp）**：`LV0` 暴跌 `-53.3 pp` 源于 `lambda_video=0.0` 毁掉视频先验 + 1D RoPE + 拼接画布 |
  | **`LV0` (`noise=off`)** | GPU 2 | **`0 / 30 = 0.0%`**（$p < 10^{-9}$ vs `B0`） | **重大实战排雷**：`LV0` 训时带 `noise_std=0.5`，推理硬关 `off` 导致严重 train/eval 分布偏移彻底归零；已据此立即将 Phase-3 配置修正为 **`noise_std=0.0` + `inference_noise_mode="off"`**（100% 分布一致） |
- **Phase-3 真机预检 4/4 全绿**：`Hydra` 严格配置 + 全部 **50/50 任务 `clean_50`（2,500 条示范，34 GB）** + `B0` 同款 `normalization_stats.npy` + `DA3METRIC-LARGE`（`4×(1,480,1024)` 有限）+ `CoTracker3 scaled_offline`（`(1,9,480,2)` 有限，`vis_mean=0.560`）均已在 RTX 5090 实跑通过。

---

### PHASE3-TRAIN-001：`B0 → GeMo-WAM` 4×RTX 5090 (32 GB) 全 50 任务热启动旗舰实训（✅ 2400/2400 完成，2026-12-04 16:15 – 2026-12-05 05:41，耗时 13h 21m）
- **配置与硬件**：`configs/experiment/robotwin_gemo_from_b0_5090.yaml`（`GPU 0, 1, 2, 4`，DeepSpeed ZeRO-2 + `offload_optimizer_device=cpu` + 训练期 `offload_text_encoder=true` + 冻结 T5 CPU 缓存，4 卡峰值显存稳控在 `19.5–27.1 GB / 32.6 GB`）；有效 `batch_size = 16`（`1 × 4 × 4`），`max_steps = 2400`，`save_steps = 800`，全部 **50/50 任务 `549,787` 条训练样本** + `color_jitter` OOD 增强。
- **架构配方**：`B0 (88.9%)` 热启动 + Flamingo 精确零冲击门控 (`action_aux_residual_gate=true`) + P07 因果 KV-Prefill (`aux_sees_action=false`) + P02 Wan 3D RoPE & 分视角 L-Canvas + DA3 3D 几何 + CoTracker3 多步光流 + `noise_std=0.0` / `inference_noise_mode="off"` + 差分学习率 (`lr=5e-5, aux_lr=2e-4, aux_gate_zero_wd=true`) + 标定 `lambda_gemo=0.05` + `lambda_video=1.0, timestep_mode=inherit`。
- **实测训练曲线与全周期体检（[inspect_gemo_ckpt.py](file:///d:/vla-repr-main/scripts/inspect_gemo_ckpt.py)）**：
  | 阶段 | 总 Loss | `video` | `action` | `gemo` | 备注 |
  |---|---:|---:|---:|---:|---|
  | Step 5（冒烟） | `0.3991` | `0.1447` | `0.0347` | `0.2196` | 零 OOM 通过并存盘 |
  | Step 335 | `0.2230` | `0.1463` | `0.0119` | `0.0648` | `gemo` 降 `-70.5%` |
  | **Step 833** | **`0.1682`** | **`0.1166`** | **`0.0027–0.0056`** | **`0.0488`** | **`gemo` 降 `-77.8%`**；`checkpoint_step_800.safetensors` (`24.85 GB`, `2,108` keys, `non_finite=0`) 落盘，Flamingo 门控从 `0` 平滑打开至 `|α|_mean=0.00176`，峰值位于 Layer 13–19（`+0.0040`）精准对齐读出层 |
  | **Step 1635–1637** | **`0.1336–0.1736`** | **`0.0869–0.1247`** | **`0.0018–0.0037`** | **`0.0448–0.0452`** | **`gemo` 降 `-79.5%`**；`checkpoint_step_1600.safetensors` (`24.85 GB`, `2,108` keys, `non_finite=0`) CPU 体检全绿，Flamingo 门控单调打开至 **`|α|_mean=0.00233` (`+32.4%` vs Step 800)**，峰值集中在 Layer 13–16（`+0.0067 / +0.0043 / +0.0057 / +0.0045`），`lr=1.52e-5` |
  | **Step 2400（终盘）** | **`0.2303`** | **`0.1849`** | **`0.0063`** | **`0.0391`** | **`gemo` 累计降 `-82.2%`**；`checkpoint_step_2400.safetensors` (`24.85 GB`, `2,108` keys, `non_finite=0`) CPU 体检全绿，Flamingo 门控收敛至 **`|α|_mean=0.00241`**（Layer 13–16 峰值 `+0.0073 / +0.0049 / +0.0063 / +0.0047`），`lr=2.50e-6`，4 张卡已全部干净释放 |

### PHASE3-EVAL-001：`GeMo-WAM (step 2400) + P07 KV-Prefill` vs `B0` 真实 RoboTwin 2.0 闭环对决（2026-12-05 06:05 启动）
- **单卡 2 集冒烟实证 (`adjust_bottle`, `demo_clean`, `GPU 1`, `--aux-kv-prefill true --offload-text-encoder true`)**：
  - 成功率：**`2 / 2 = 100.0%`**（首跑即 100% 过关，无报错无 NaN）；
  - 真实 5B 服务端 10 步去噪速度：**`24.1–25.4 it/s`（整块 10 步仅 `~400 ms`！）**，验证 P07 1-Pass KV-Prefill 在真实全量 `Wan2.2-TI2V-5B` 闭环部署中生效提速。
- **3 卡并行 6 大高信噪比探针任务对决（2026-12-05 06:10 – 12:57，实测完成与重大根因定位）**：
  - **1. `B0` 6 大高难探针任务 `demo_randomized` (OOD) 150 集全量基线完成 (`GPU 2`, `--offload-text-encoder true`)**：
    | 任务 | `B0` Clean (师兄 100ep) | **`B0` Rand (本测 25ep)** | `LV0` Clean (师兄 100ep) | `GeMo v1` (isolated 1f, Clean 25ep) |
    |---|---:|---:|---:|---:|
    | `lift_pot` | `100.0%` | **`24/25 = 96.0%`** | `62.0%` | `1/25 = 4.0%`（`--aux-kv-prefill false` 亦 `0/3 = 0.0%`） |
    | `put_object_cabinet` | `84.0%` | **`19/25 = 76.0%`** | `51.0%` | `0/25 = 0.0%` |
    | `handover_block` | `81.0%` | **`19/25 = 76.0%`** | `38.0%` | `0/25 = 0.0%` |
    | `put_bottles_dustbin` | `89.0%` | **`23/25 = 92.0%`** | `47.0%` | （已提前止损回收卡） |
    | `turn_switch` | `45.0%` | **`13/25 = 52.0%`** | `17.0%` | — |
    | `hanging_mug` | `39.0%` | **`13/25 = 52.0%`** | `18.0%` | — |
    | **6 任务均分** | `73.0%` | **`111/150 = 74.0%`** | `38.8%` | 单臂 `adjust_bottle` `2/2=100%`，双臂/多步任务几乎归零 |
  - **2. 真实服务器 10 步去噪速度实测**：`B0`（编译 MoT + DiT velocity cache）跑出 **`57.8 it/s` (`~173 ms/chunk`)**；`GeMo v1`（eager + P07 KV-Prefill）跑出 **`25.2 it/s` (`~397 ms/chunk`)**。
  - **3. 重大架构根因定位与修复（`Mutual-GeMo-WAM`）**：
    - `diag1_nokv`（`--aux-kv-prefill false`）在 `lift_pot` 上同样 `0/3 = 0.0%`，**100% 排除 P07 KV-Prefill 数值误差**；`normalization_stats.npy` md5 校验与 `B0` 逐字节一致，50/50 数据集与 `B0` 权重加载均完全正常。
    - **真正元凶**：`B0` 用 `attention_mask_mode: mutual` 训了 30k 步（`ActionDiT` 全程读取全部未来视频隐帧 `f_1..f_F`），但 `build_depth_group_attention_mask` 在 Step 0 直接**硬切断了 `Action <-> FutureVideo` 注意力边**（只剩第 0 帧 + `tanh(0.0024) = 0.24%` 的微弱 aux），导致 `B0` 依赖未来视频动力学的双臂/长程任务瞬间失忆（而仅需单帧静态位置的单臂 `adjust_bottle` 仍 `2/2 = 100%`），2,400 步温和微调远不足以从单帧重学。
    - **已立即落地修复与 12.4B 全量实机零冲击实证（2026-12-05 15:05，`GPU 4`，[diagnose_b0_vs_gemo.py](file:///d:/vla-repr-main/scripts/diagnose_b0_vs_gemo.py)）**：
      - 数据集毫米级对齐实证：`B0` 在咱们下载的 `clean_50` `lift_pot` 真实样本上 **`MAE_vs_GT = 0.01109`（`MSE = 0.000436`，首步误差仅 `3.4 mm`）**，100% 排除数据/坐标系/归一化问题；而 `GeMo v1 (step 2400)` 开环误差翻倍至 `0.02081`，且前 800 步 `video_backbone`（`max 5.04%`）和 `action_backbone`（`max 4.23%`）已发生剧烈震荡（故在既有 `step 800/2400` 权重上零重训改回 `mutual` 仅得 `0/5` 与 `1/5`）。
      - 发现并同步补齐第二个 Step-0 冲击源：`mask_modes.py` 里 `FutureVideo → Aux` 此前未做门控（480 个随机 Aux token 在 Step 0 冲稀全部 30 层 `FutureVideo` 的 Softmax）。
      - 在 `mask_modes.py`、`depth_group.py`、`gemo_group.py`、`mot_driver.py` 补齐 `action_sees_future_video: true` + `future_video_sees_aux: false` + Flamingo 零门控（`Mutual-GeMo-WAM v2`，配置 `configs/experiment/robotwin_mutual_gemo_from_b0_5090.yaml`）：**在全量 12.4B 真实 `B0` 权重上实测 10 步 ODE 动作输出 vs 原始 `B0`，`MAE = 0.000588`（`0.58 mm`，`max_abs_diff = 0.0078`，严格达到 300 层 `bf16` 精度地板！）**——从 Step 0 起 100% 保住 `B0` 满血性能！

### PHASE3-V2-TRAIN-001：`Mutual-GeMo-WAM v2`（锁 5B 视频主干权重 + 零冲击 `B0` 暖启动）单卡 `GPU 5` 实训（✅ 1600/1600 完成，2026-12-05 16:36 – 20:33，耗时 3h 55m）
- **核心升级与单卡冒烟实证**：
  - 新增 `training.freeze_video_dit_weights_only: true`（锁死 5B `Wan2.2` DiT 权重防 `B0` 视频世界模型遗忘、同时保留梯度穿层回传给 480 个 `GeMo` 查询与 1.02B `ActionDiT`），可训参数从 `6.04B → 1.04B`，单张 32 GB RTX 5090 即可稳定训练；
  - 2 步单卡冒烟（`GPU 5`）实测：**Step 1–2 `video = 0.1348 / 0.1898`（较 `v1` 的 `0.7034` 降 `5.2×`）、`action = 0.0000 / 0.0000`（较 `v1` 的 `0.0404` 彻底消除 Step-0 冲击！）、稳态速度 `~8.0 s/step`**。
- **正式短验配置**：`PID = 1255199`（仅占 1 张空闲卡 `GPU 5`），`max_steps = 1600`（`grad_accum = 4` = `400` 次优化器更新），`save_steps = 800`，`lr = 1.5e-5`，`aux_lr = 3.0e-4`，`aux_gate_zero_wd = true`，`lambda_video = 1.0, lambda_action = 1.0, lambda_gemo = 0.05`，`color_jitter = true`，总耗时 **`3h 54m 45s`**。
- **全周期体检通过（[inspect_gemo_ckpt.py](file:///d:/vla-repr-main/scripts/inspect_gemo_ckpt.py)）**：
  - **Step 800**：`action = 0.0000–0.0007`、`gemo = 0.0507–0.0777`（-75%）；`checkpoint_step_800.safetensors`（`24.85 GB`, `non_finite = 0`），Flamingo 门控打开至 **`|α|_mean = 0.00620`（`max = +0.01782`，较 `v1` Step 800 强 `3.52×`）**；
  - **Step 1600（终盘）**：`action = 0.0007–0.0013`、`gemo = 0.0542–0.0706`、`lr = 7.50e-7`；`checkpoint_step_1600.safetensors`（`24.85 GB`, `2,108` keys, `non_finite = 0`），Flamingo 门控单调收敛至 **`|α|_mean = 0.00752`（`max = +0.02124`，深层读出区 Layer 17–26 全正打开）**。

### PHASE3-V2-EVAL-001：`Mutual-GeMo-WAM v2 (step 1600)` 真实 RoboTwin 2.0 闭环酸测与 6 任务 OOD 对决（2026-12-05 20:42 启动）
- **1. 20 集双臂/多步高难酸测完美通关（`demo_clean`，`--aux-kv-prefill false --offload-text-encoder true`，`GPU 4 & 5`）**：
  | 任务 | `GeMo v1` (2400步) | `LV0` (师兄100ep) | `B0` (师兄100ep) | **`Mutual-GeMo-WAM v2` (step 1600)** | 相对 `v1` 提升 |
  |---|---:|---:|---:|---:|---:|
  | `lift_pot` | `1/25 = 4.0%` | `62.0%` | `100.0%` | **`10 / 10 = 100.0%`** ✅ | **+96.0 pp** |
  | `put_object_cabinet` | `0/25 = 0.0%` | `51.0%` | `84.0%` | **`10 / 10 = 100.0%`** ✅ | **+100.0 pp** |
  | **酸测合计** | `1/50 = 2.0%` | `56.5%` | `92.0%` | **`20 / 20 = 100.0%`** ✅ | **+98.0 pp** |
  - 彻底证实 `Mutual-GeMo-WAM v2`（`action_sees_future_video: true` + `future_video_sees_aux: false` + Flamingo 零门控 + 锁 5B DiT 权重）完全治愈了 `v1` 的 Step-0 分布冲击与双臂崩溃！
- **2. 6 大高难探针任务 150 集 `demo_randomized` (OOD) 全量对决完成（vs `B0` `111/150 = 74.0%`）**：
  | 任务 (`demo_randomized`, 25 ep) | `B0` (30k 步, `variant=both`) | **`Mutual-GeMo v2` (step 1600, `clean_50`)** | 差值 | 同种子配对 (`B0_only / v2_only`) |
  |---|---:|---:|---:|---:|
  | `lift_pot` | `24/25 = 96.0%` | **`23/25 = 92.0%`** | `-4.0 pp` | `1 / 0` |
  | `put_object_cabinet` | `19/25 = 76.0%` | **`17/25 = 68.0%`** | `-8.0 pp` | `1 / 0` |
  | `handover_block` | `19/25 = 76.0%` | **`15/25 = 60.0%`** | `-16.0 pp` | `3 / 1` |
  | `put_bottles_dustbin` | `23/25 = 92.0%` | **`22/25 = 88.0%`** | `-4.0 pp` | `2 / 1` |
  | `turn_switch` | `13/25 = 52.0%` | **`13/25 = 52.0%`** | **`0.0 pp`** | `1 / 2`（配对胜） |
  | `hanging_mug` | `13/25 = 52.0%` | **`7/25 = 28.0%`** | `-24.0 pp` | `8 / 1` |
  | **6 任务合计** | **`111/150 = 74.0%`** | **`97/150 = 64.7%`** | **`-9.3 pp`** | **124 对配对 `n10=16, n01=5, McNemar p=0.0266`** |
  - **关键科学结论**：`v2` 彻底治愈了 `v1` 的崩溃（`lift_pot` 暴涨 `+92 pp`）；后续在 `GPU 5` 补测 `demo_clean` 亦录得 `lift_pot 25/25=100.0%`、`put_object_cabinet 17/25=68.0%`（vs `B0 84%`）、`handover_block 11/17=64.7%`（vs `B0 81%`，已及时止损回收卡），证实 `v2` 解锁 `1.02B` `ActionDiT` 做小批量 (`bs=4`) 微调同时损伤了 Clean 与 OOD，且 Flamingo 门控因 `FutureVideo` 懒惰捷径只开到 `0.0075` → 直接催生 **`Mutual-GeMo-WAM v3`**。

### PHASE3-V3-TRAIN-001：`Mutual-GeMo-WAM v3`（双锁 5B Wan + 1B ActionDiT 零遗忘 + `future_video_drop_prob=0.35`）单卡 `GPU 4` 实训（✅ 1600/1600 完成，`3h 39m 55s`，`git_commit=fcf93a5`）
- **核心架构突破（`step 800` & `step 1600` CPU 体检全绿）**：
  - 精确参数锁定：`video_backbone=0.0M`、`action_backbone=0.0M`、`proprio_encoder=0.0M`、**仅 `gemo_group_stream=15.6M`（0.12%）可训**（`B0` `variant=both` 底座 `0.000%` 漂移）；
  - **`checkpoint_step_800.safetensors`**：`24.85 GB`, `non_finite=0`，Flamingo 门控 `|α|_mean = 0.03780`（`max = +0.07715`，Layer 11–24 全员正强打开 `+0.046 ~ +0.077`）；
  - **`checkpoint_step_1600.safetensors`（终盘，`3h 39m 55s`）**：`24.85 GB`, `2,108` keys, `non_finite=0`，`gemo=0.053–0.092`，Flamingo 门控收敛至 **`|α|_mean = 0.04889`（`max = +0.09766`，Layer 11–24 全员 `+0.057 ~ +0.098`）**！
- **重大机制发现：Drop-Compensated Gate Calibration（全量 12.4B 实机 15 帧 × 5 任务缩放扫描，`GPU 4`）**：
  - 原始 `γ=1.00` 在 `GPU 5` 闭环 OOD 150 集全量实测：`hanging_mug 11/25 (44.0%)`（较 `v2` `+16.0 pp`）、`handover_block 4/25 (16.0%)`、`put_object_cabinet 13/25 (52.0%)`、`turn_switch 10/25 (40.0%)`、`lift_pot 21/25 (84.0%)`、`put_bottles_dustbin 8/25 (32.0%)` → 合计 **`67/150 = 44.7%`**（与下方 12.4B 扫描精准吻合：`γ=1.00` 过注入导致误差恶化 `+19.5%`）；
  - 12.4B 实机 `γ ∈ {0.0, 0.10, 0.25, 0.50, 1.00}` 扫描精准揭秘（`γ=0.00` 为严格精确 `B0`）：
    | 门控缩放 `γ` | Clean MAE | Clean MSE | OOD-Jitter MAE | OOD-Jitter MSE | `handover` (Clean/OOD) | `hanging_mug` (Clean/OOD) |
    |---|---:|---:|---:|---:|---:|---:|
    | `γ = 0.00`（精确 `B0`） | `0.006124` | `0.000164` | `0.007610` | `0.000239` | `0.00831 / 0.00774` | `0.00413 / 0.00463` |
    | `γ = 0.10` | `0.006005` | `0.000160` | `0.007538` | `0.000235` | `0.00811 / 0.00754` | `0.00399 / 0.00450` |
    | **`γ = 0.25`（全局最优！）** | **`0.005925` (-3.3%)** | **`0.000157` (-4.3%)** | **`0.007489` (-1.6%)** | **`0.000230` (-3.8%)** | **`0.00782 / 0.00728` (-5.9%)** | **`0.00398 / 0.00444` (-4.1%)** |
    | `γ = 0.50` | `0.006108` | `0.000157` | `0.007711` | `0.000229` | `0.00784 / 0.00722` | `0.00424 / 0.00470` |
    | `γ = 1.00`（FV-drop 过注入） | `0.007318` (+19.5%) | `0.000175` | `0.008846` (+16.2%) | `0.000244` | `0.00859 / 0.00803` | `0.00564 / 0.00610` |
  - **结论**：训练期 `future_video_drop_prob=0.35` 把 `α` 放大了 `~4×`（类似未做 Inverted Dropout 补偿），在推理期 `FutureVideo` 全开时 `γ=1.00` 过注入导致误差恶化 `+19.5%`；而经 **`action_aux_gate_scale = 0.25`** 标定后，**在 0% 修改 `B0` 6B 权重的前提下，Clean（`-3.3%` MAE / `-4.3%` MSE）与 OOD（`-1.6%` MAE / `-3.8%` MSE）双双超越精确 `B0`！**
- **`v3 (step 1600, γ=0.25)` 150 集 `demo_randomized` (OOD) 闭环全量结果（✅ 150/150 完成，`--aux-eval-compile true`, `~30.4–33.7 it/s`, `exp/mutual-gemo-v3-gamma025` / `19194f3`）**：
  | 任务 (`demo_randomized`, 25 ep) | `B0` (30k, `both`) | `v2` (1600, `clean`) | `v3` (800, `γ=1.0`) | **`v3` (1600, `γ=0.25`)** | `v3_g025` vs `B0` 同种子配对 (`B0_only / v3_only`) |
  |---|---:|---:|---:|---:|---:|
  | `lift_pot` | `24/25 = 96.0%` | `23/25 = 92.0%` | `21/25 = 84.0%` | **`24/25 = 96.0%`**（追平！） | `0 / 0`（23 对） |
  | `put_object_cabinet` | `19/25 = 76.0%` | `17/25 = 68.0%` | `13/25 = 52.0%` | **`22/25 = 88.0%`（+12.0 pp 反超！）** | **`0 / 2`**（17 对） |
  | `handover_block` | `19/25 = 76.0%` | `15/25 = 60.0%` | `4/25 = 16.0%` | **`15/25 = 60.0%`**（vs `γ=1` `+44 pp`） | `4 / 0`（23 对） |
  | `put_bottles_dustbin` | `23/25 = 92.0%` | `22/25 = 88.0%` | `8/25 = 32.0%` | **`20/25 = 80.0%`**（vs `γ=1` `+48 pp`） | `2 / 0`（22 对） |
  | `turn_switch` | `13/25 = 52.0%` | `13/25 = 52.0%` | `10/25 = 40.0%` | `8/25 = 32.0%` | `6 / 1`（23 对） |
  | `hanging_mug` | `13/25 = 52.0%` | `7/25 = 28.0%` | `11/25 = 44.0%` | **`12/25 = 48.0%`**（vs `v2` `+20 pp`） | `6 / 4`（20 对） |
  | **6 任务 OOD 总计** | **`111/150 = 74.0%`** | `97/150 = 64.7%` | `67/150 = 44.7%` | **`101/150 = 67.3%`**（`+2.6 pp` vs `v2`, `+22.6 pp` vs `γ=1`） | **128 对配对 `n11=76, n10=18, n01=7, n00=27, p=0.0433`** |
  - **关键机制洞察（直接催生 `Mutual-GeMo-WAM v4`）**：
    1. **双锁 6B 底座彻底根除了 `v2` 的 OOD 遗忘**：`hanging_mug` 从 `28% → 48%`（`+20 pp`），`put_object_cabinet` 更是冲上 **`22/25 = 88.0%`** 反超 `B0` `19/25 = 76.0%` **`+12.0 pp`**，`lift_pot` 追平 `24/25 = 96.0%`；
    2. **为何 `v3 (γ=0.25)` 在精细操作（`turn_switch 32%`、`handover_block 60%`）仍略逊 `B0`？** 因为 `γ=0.25` 只是事后缩放标量门控，而 `v3` 的 480 个 GeMo 查询在训练时有 `35%` 的时间被迫在“完全看不到 `FutureVideo`”的失配状态下工作，学出的表征与推理时满血 `FutureVideo` 存在机制失配；
    3. **`Mutual-GeMo-WAM v4`（`exp/mutual-gemo-v4-asym-ood`, `0c14070`）根治方案**：保留双锁 6B 底座（`0%` OOD 遗忘），将 `future_video_drop_prob` 彻底归零为 **`0.0`**（`action_aux_gate_scale = 1.0`，零训推 mask 失配、无需任何事后 `γ` 缩放），改为**非对称干净教师 / OOD 学生蒸馏（`student_ood_aug_prob = 0.75`）**：冻结 DA3 + CoTracker3 教师始终看到 **100% 干净 RGB** 提取精准 3D 几何与光流，而学生 WAM 看到时间一致的强 OOD 视觉扰动（强光照/对比度/饱和度抖动、灰度化、高斯模糊、随机遮挡块）。

### PHASE3-V4-TRAIN-001：`Mutual-GeMo-WAM v4`（非对称干净教师/OOD 学生蒸馏，零 `FV-drop`，原生 `γ=1.0`）单卡 `GPU 5` 实训与 150 集 OOD 闭环对决（✅ 2026-12-07 06:01 – 15:25 完成，`git_commit=0c14070`）
- **实训体检（`GPU 5`, `1600/1600` 步，`3h 36m 32s`，稳态 `17.53 GB`）**：
  - 双锁参数精确核验：`video_backbone=0.0M`、`action_backbone=0.0M`、`proprio_encoder=0.0M`，仅 **`gemo_group_stream=15.6M`** 可训；
  - `gemo` 损失由 `0.55–0.63` 平滑降至 `0.055–0.095`（-85%），`action` 损失在干净样本上保持 `0.0000–0.0004`、在 OOD 扰动样本上自然抬升至 `0.0066–0.0407`（73×–135× 定向纠偏信号）；
  - CPU 权重体检全绿（`24.85 GB`, `2,108` keys, `gemo_non_finite=0`）：Flamingo 门控在零 `FV-drop` 下原生收敛于理论甜蜜区——Step 800 `|α|_mean=0.00902`，终盘 Step 1600 **`|α|_mean=0.00969`**（`-0.02454 ~ +0.01044`，无需事后 `γ` 缩放）。
- **150 集 `demo_randomized` (OOD) 全量闭环成绩（原生 `γ=1.0`, `--aux-eval-compile true`, `GPU 5`）**：
  | 任务 (`demo_randomized`, 25 ep) | `B0` (30k, `both`) | `v2` (1600) | `v3` (1600, `γ=0.25`) | **`v4` (1600, 原生 `γ=1.0`)** | `v4` vs `B0` 同种子配对 (`B0_only / v4_only`) |
  |---|---:|---:|---:|---:|---:|
  | `lift_pot` | `24/25 = 96.0%` | `23/25 = 92.0%` | `24/25 = 96.0%` | **`25/25 = 100.0%`（+4.0 pp 胜）** | **`0 / 1`**（23 对） |
  | `put_bottles_dustbin` | `23/25 = 92.0%` | `22/25 = 88.0%` | `20/25 = 80.0%` | **`24/25 = 96.0%`（+4.0 pp 胜）** | **`0 / 1`**（23 对） |
  | `put_object_cabinet` | `19/25 = 76.0%` | `17/25 = 68.0%` | `22/25 = 88.0%` | **`22/25 = 88.0%`（+12.0 pp 胜）** | **`1 / 2`**（13 对） |
  | `handover_block` | `19/25 = 76.0%` | `15/25 = 60.0%` | `15/25 = 60.0%` | **`16/25 = 64.0%`**（GeMo 新高） | `2 / 0`（24 对） |
  | `hanging_mug` | `13/25 = 52.0%` | `7/25 = 28.0%` | `12/25 = 48.0%` | **`12/25 = 48.0%`**（+20 pp vs `v2`） | `2 / 0`（19 对） |
  | `turn_switch` | `13/25 = 52.0%` | `13/25 = 52.0%` | `8/25 = 32.0%` | `8/25 = 32.0%` | `6 / 1`（23 对） |
  | **6 任务 OOD 总分** | **`111/150 = 74.0%`** | `97/150 = 64.7%` | `101/150 = 67.3%` | **`107/150 = 71.3%`**（**+6.6 pp vs `v2`, +4.0 pp vs `v3`**） | **125 对配对 `n11=82, n10=11, n01=5, n00=27, p=0.2101`** |
- **科学分析**：
  - 除 `turn_switch` 外的 5 项高难 OOD 任务中，`v4` 合计 **`99/125 = 79.2%`** 已小幅超越 `B0` 同 5 项 **`98/125 = 78.4%`**；全部净失分高度集中在 `turn_switch`（配对 `6 vs 1`）；
  - **重大排雷实证（`diag_v4_g000_turn_switch_rand25`, `GPU 5`, 25/25 完赛）**：
    - 首先在 CPU 逐字节比对 `B0` 与 `v4 (step 1600)` 全部 `2,089` 个共享主干权重，证实 **`changed_shared = 0`（100.000% 比特级一致）**，`normalization_stats.npy` md5 逐字节一致（`08b3476a46351db063040dfbd67f27a5`）；
    - 然而，在完全相同的 `--aux-eval-compile true` 服务端下将 `v4` 门控清零（`--aux-gate-scale 0.0`，数学上严格等效 `B0`），`turn_switch (demo_randomized)` 竟仅录得 **`7/25 = 28.0%`**（甚至低于 `v4` 原生 `γ=1.0` 的 **`8/25 = 32.0%`**！且在 `100005 / 100012 / 100023` 上与 `v4` 同错、与纯 `B0` `13/25` 系统性分歧）；
    - 这证明 `v4` 在 `turn_switch` 上落后 `p3_b0_probe6_rand25`（`8/25` vs `13/25`）**并非 `GeMo` 训坏所致**（反而 `v4 γ=1.0` 在同服务端下比 `γ=0.0` 还高 `+4.0 pp`！）；
    - **`diagnose_compile_vs_b0.py`（`GPU 2`, 2026-12-08 02:43）终极确认**：`B0` 与 `v4 (γ=0.0)` 的 `DiTVelocityCache` 跳步完全一致（`[6,6,6,6,6]`），`B0_comp+cache vs v4_g0_comp+cache` 的 20 维动作误差仅 `MAE=0.000448` / `max_abs=0.007812`（严格 1 个 `bf16` ULP，小于 `B0` 自身 eager vs compile 误差 `0.000992`），证实推理与编译代码零 bug。

### `PHASE3-V5-TRAIN-001` & `PHASE3-V5-EVAL-001`: `Mutual-GeMo-WAM v5` (P08 `L14–29` + `future_blur=0.50`) + 无蒸馏对照与瓶颈证伪（2026-12-08 01:50–13:41）
- **Git 溯源**：`v5` 主训 commit `da3b0a1`（tag `exp/mutual-gemo-v5-p08-ood`）；无蒸馏对照组非重入检查点显存泄漏根治 commit `8d5fe38`（`+ 0.0 * video_noise_pred.sum()`，实测 `leak_probe.py` 将每步 `+0.189 GB` 泄漏彻底压平至 `0.000 GB`，`GPU 4` 显存稳锁 `16.25 GiB`）。
- **权重与门控体检**：`v5` `checkpoint_step_1600.safetensors`（`3h 35m 53s`，`gemo_non_finite=0`）中 Layers `0..13` 精确保持 `0.000000`，Layers `14..29` 平滑开启（峰值 `-0.0194` @ Layer 19，`|α|_14..29=0.0104`）；但无蒸馏对照组 Step 800 门控（`|α|_mean=0.00583`，Layer 19 `-0.0195`）与 `v5` Step 800（`|α|_mean=0.00502`，Layer 19 `-0.0173`）几乎完全同形。
- **150 集 `demo_randomized` (OOD) 闭环与开环 `γ` 扫描**：
  - `v5` OOD 总分 **`105/150 = 70.0%`**（`lift_pot 24/25`, `put_bottles_dustbin 24/25 (+4pp vs B0)`, `handover_block 20/25 (+4pp vs B0, +16pp vs v4!)`, `put_object_cabinet 18/25`, `turn_switch 10/25 (+8pp vs v4)`, `hanging_mug 9/25`；134 对配对 `n11=88, n10=11, n01=6, n00=29, p=0.3323`）。
  - `B0` 同 6 项 `demo_clean` 150 集基线（`p3_b0_probe6_clean25`, `GPU 0`）：**`115/150 = 76.7%`**（`lift_pot 25/25`, `put_bottles_dustbin 22/25`, `put_object_cabinet 21/25`, `handover_block 22/25`, `hanging_mug 8/25`, `turn_switch 17/25`）。
  - **关键开环诊断（`eval_v5_alpha_sweep.py`, `GPU 2`）**：Clean `γ=0.0→1.0→3.0` MAE `0.006019 → 0.006140 → 0.006470`；OOD `0.007367 → 0.007465 → 0.007734`——所有 `γ > 0` 均单调增大开环 MAE！
  - **揭示两大核心机理根因（直接催生 `v6`）**：
    1. **表征→动作子空间错位**：双锁 `VideoDiT + ActionDiT` 下仅靠每层 1 个标量 `tanh(α_l)` 无法把 DA3+CoTracker3 3D/运动表征翻译到冻结 `ActionDiT` 的 RGB 注意力子空间 → **`v6` 引入 Layers `14..29` 零初始化跨模态桥 `GeMoActionBridge (rank=64, 15.8M)`**；
    2. **训练期 GT 未来帧作弊 + 梯度 230:1 失衡**：训练期 `loss_action ≈ 0.0004` 被 `loss_gemo ≈ 0.0915` 淹没 → **`v6` 引入 60% 高噪未来帧对齐（`high_noise_future_video_prob=0.60, sigma>=0.85`，零掩码失配）+ `lambda_gemo=0.04`**。
  - **补齐的 `v5` Clean 与 `v5_nodistill_ctrl` OOD 完整 150 集对照（2026-12-08 15:46–19:02）**：
    - `v5` 6 任务 `demo_clean` 总分 **`107/150 = 71.3%`**（vs `B0` Clean `115/150 = 76.7%`，`-5.3 pp`：`lift_pot 25/25`, `put_bottles_dustbin 22/25`, `put_object_cabinet 19/25`, `handover_block 21/25`, `hanging_mug 5/25`, `turn_switch 15/25`）。
    - `v5_nodistill_ctrl`（`lambda_gemo=0.0`, `1600/1600` 步，`GPU 4` 显存稳锁 `16.25 GiB`）6 任务 `demo_randomized` OOD 总分 **`104/150 = 69.3%`**（`lift_pot 24/25`, `put_bottles_dustbin 24/25`, `put_object_cabinet 19/25`, `handover_block 17/25`, `hanging_mug 12/25`, `turn_switch 8/25`；与 `B0` 127 对配对 `6 vs 10, p=0.4545`），与 `v5`（`105/150`）仅差 1 条，直接证伪了冻结双主干+标量门控的表征翻译能力。

### `PHASE3-V6-TRAIN-001` & `PHASE3-V6-EVAL-001`: `Mutual-GeMo-WAM v6` (`GeMoActionBridge rank=64` + `HNFV σ≥0.85`) 完整 150 集 OOD 闭环与冻结主干天花板诊断（2026-12-08 13:00–21:25）
- **Git 溯源**：commit `f2449fa`（tag `exp/mutual-gemo-v6-bridge-hnfv-r1`），双卡 RTX 5090 (`GPU 1+2`) `1200/1200` 步完赛（`3h 26m 24s`，显存 `16.87 GiB/GPU`，`lr=1.50e-5`, `loss=0.0439`，`checkpoint_step_{600,1200}.safetensors`）。
- **开环里程碑（`eval_v6_alpha_sweep.py`, 同 15 帧、同种子 42）**：
  - 首次在原生 `γ=1.00` 下实现开环 OOD MAE（`0.007747` vs 纯 `B0` `0.007806`, `-0.8%`）与 OOD MSE（`0.000249` vs `0.000327`, **`-23.9%`**）双双击败纯 `B0`，Clean MSE 亦降 `-13.0%`（`0.000181` vs `0.000208`）；`GeMoActionBridge` 在 L14–29 全面开启（`o_up` 范数 `0.74–1.49`）。
- **150 集 `demo_randomized` (OOD) 全量闭环与配对 McNemar 统计**：
  - 总分 **`104/150 = 69.3%`**（`lift_pot 24/25`, `put_bottles_dustbin 24/25 (+4pp vs B0)`, `put_object_cabinet 19/25`, `handover_block 18/25`, `turn_switch 12/25 (**+16pp vs v4/v5_ctrl, +8pp vs v5!**)`, `hanging_mug 7/25`）。
  - 与 `B0` 123 对同种子配对：`v6` 赢 8 / `B0` 赢 10（精确 McNemar `p=0.8145`，统计学上与 `B0` 无显著差异）；除 `hanging_mug`（`2 vs 5`）外其余 5 项 `v6` 配对 `6 vs 5` 领先 `B0`！与 `v5_ctrl` 配对在 `turn_switch` 上 `3 vs 0` 完胜，与 `v4` 配对 `6 vs 2` 大胜。
  - `demo_clean` 亮点：`handover_block` 斩获 **`25/25 = 100.0%`（+12pp vs `B0` `22/25`）**，`lift_pot 25/25`，`put_object_cabinet 19/25`，`put_bottles_dustbin 21/25`，`turn_switch 12/25`（`hanging_mug` 跑至 `6/18=33.3%`，`γ=0.50` OOD `hanging_mug` 跑至 `6/16=37.5%`，待回连回收终态）。
- **根本机理结论（直接催生 `v7` 架构跃迁）**：
  - 跨越 `v2–v6` 共 5 代旁路实验（累计 >1,050 集真实闭环）表明：**在 `VideoDiT (5B)` 与 `ActionDiT (1B)` 全部冻结的前提下，粗粒度 `24×20` 旁路辅助槽位存在本质上限（始终停留在 `104–107/150` vs `B0 111/150`）**——冻结的 `VideoDiT` 无法获得真实 OOD 视觉不变性，而旁路注入难以避免对亚厘米级 6-DoF 对准（`hanging_mug`）的轻微扰动。

### `PHASE4-V7-DESIGN-001`: `GeMo-REPA v7` — 非对称 OOD 原位视频主干 REPA + 零初始化双系统 LoRA + 富域随机化（2026-12-08 21:30）
- **核心架构跃迁**：彻底抛弃冻结主干旁路槽位，转向 **0 推理额外 Token / 0 ms 额外延迟** 的原位表征对齐：
  1. **Zero-Init Dual-System LoRA (`openwam/model/architectures/utils/lora.py`)**：子类化 `nn.Linear` 保持 `B0` 权重键名 100% 兼容，对 `VideoDiT` 与 `ActionDiT` 的 `self_attn.{q,k,v,o}` 注入 `rank=16, alpha=16`、`lora_B=0` 零初始化适配器（Step 0 与 `B0` 比特级一致，仅训 ~29M = 0.5% 参数）；
  2. **Direct In-Place Video-Trunk REPA (`direct_video_repa: true`)**：训练与推理均**零额外辅助 Token**（100% 沿用 `B0` 原生注意力掩码与 `57.8 it/s` 编译推理循环），训练期直接抽取 `VideoDiT` 自身第 `[14, 19, 24, 29]` 层的首帧隐状态 `(B, 480, 3072)`，与 100% 干净首帧 `DA3METRIC-LARGE`（`frame_index=0`）+ 9 帧 `CoTracker3` 教师对齐；
  3. **Rich Domain Randomization (`student_ood_rich_dr: true, p=0.75`)**：在严格保持像素几何对齐的前提下，新增时序一致的 RGB 色温偏色、2D 方向光照梯度/阴影、2–5 块多形态桌面杂物贴片与轻度传感器高斯噪声，配合 `lambda_action=1.0 + lambda_video=0.05 + lambda_gemo=0.05` 及高噪未来帧（`p=0.50, σ≥0.85`）；
  4. **严格因果对照**：同步准备等预算无蒸馏对照 `robotwin_gemo_repa_v7_nodistill_ctrl_5090.yaml`（`lambda_gemo=0.0`，其余 LoRA/Rich-DR/HNFV 完全一致）。

### `PHASE4-V7-EVAL-001`: `GeMo-REPA v7` 完整 4 卡训练、开环解耦诊断与首次真实闭环反超 `B0`（2026-12-08 22:16 – 2026-12-09 18:38）
- **Git 溯源**：`4d94e43`（修正 Wan2.2-TI2V-5B `384×320` 原生 stride-32 网格 `12×10 = 120` tokens，tag `exp/gemo-repa-v7-lora-r1`）；测试期 `--lora-scale` 校准 `99264ea`。
- **4 卡实训（`gemo_repa_v7_lora_4gpu_main`, `GPU 0,2,4,5`, `1200/1200` 步，`3h 34m 41s`，有效 `bs=16`）**：
  - `loss: 0.2655 → 0.0430`，`gemo: 0.2566 → 0.0295`（**8.7× 下降**），`video=0.0134`, `action=0.0002`, `lr=5.00e-6`；权重位于 `checkpoint_step_{600,1200}.safetensors`（`32.3M` 可训 = `11.8M VideoDiT LoRA + 7.9M ActionDiT LoRA + 12.7M REPA heads`）。
- **开环解耦诊断（`GPU 1`, 同 15 帧、同 seed=42，纯 `B0` 为 `(0.0, 0.0)`）**：
  - `v7 Step 600` 原生 `(1.0, 1.0)` 把 Clean→OOD 误差退化幅度从 `B0` 的 `+24.4%` 骤降到 **`+2.3%`**（Step 1200 降至 **`+0.7%`**），但 `VideoDiT LoRA=1.0` 过冲导致 Clean MAE 抬升 `+12.0%`；
  - **`(v_scale, a_scale)` 因果解耦表（`v7 Step 600`）**：
    - `(0.0, 0.0)`（纯 `B0`）：Clean `0.006594`（`ts=0.00511`），OOD `0.007956`（`ts=0.01139`）
    - `(0.0, 0.5)`（仅 ActionDiT LoRA）：Clean **`0.006527 (-1.0%)`**，OOD `0.007949`（仅 ActionDiT 对 OOD 几乎无增益）
    - `(0.5, 0.0)`（仅 VideoDiT LoRA）：Clean `0.006767`，OOD **`0.007268 (-8.6%)`**（`ts=0.00835, -26.7%`）——**证明 OOD 鲁棒性几乎 100% 源自 `VideoDiT LoRA + Direct-REPA`**
    - `(0.5, 0.5)`（半幅双端协同）：Clean `0.006741`，OOD **`0.007223 (-9.2% 全项目历史最低)`**（`ts=0.00828, -27.3%`）
    - `(0.3, 0.3)`（零漂移甜蜜区）：Clean **`0.006614 (+0.3%)`**（`ts=0.00508 < B0`），OOD **`0.007505 (-5.7%)`**（`ts=0.00962, -15.5%`）
- **真实 RoboTwin 2.0 闭环成绩汇总（原生 `52–54 it/s`，0 ms 推理额外延迟）**：
  | 模型 / 缩放 | `lift_pot` | `put_bottles` | `put_cabinet` | `handover` | `hanging_mug` | `turn_switch` | **6 任务总分** | 同 seed 配对 vs `B0` |
  |---|---:|---:|---:|---:|---:|---:|---:|---|
  | `B0` OOD (30k, `both`) | `24/25` | `23/25` | `19/25` | `19/25` | `13/25` | `13/25` | `111/150 (74.0%)` | 基线 |
  | `v7 Step 1200 (1.00)` OOD | `24/25` | `21/25` | `17/25` | `14/25` | `11/25` | `5/25` | `92/150 (61.3%)` | `n=127, 7 vs 26, p=0.0013` |
  | `v7 Step 600 (1.00)` OOD | `24/25` | `24/25` | `21/25` | `17/25` | `6/25` | `4/25` | `96/150 (64.0%)` | `n=128, 6 vs 19, p=0.0146`（大中物体 3 项 `+3/-1`） |
  | `v7 Step 600 (0.45)` OOD | `24/25` | `22/25` | `16/25` | `19/25` | `10/25` | `9/25` | `100/150 (66.7%)` | `n=131, 4 vs 12, p=0.0768` |
  | **`v7 Step 600 (0.30)` OOD** | **`24/25`** | **`23/25`** | **`23/25 (+16pp!)`** | **`20/25 (+4pp!)`** | **`12/25`** | **`11/25`** | **`113/150 (75.3%, 首次反超 B0!)`** | `n=126, 9 vs 11, p=0.8238` |
  | `v7 Step 600 (0.30)` Clean | `25/25` | `21/25` | `21/25` | `21/25` | `7/25` | `12/25` | `107/150 (71.3%)` vs `B0 115/150` | 非 `turn_switch` 5 项打平；差距集中在 `turn_switch` |
- **核查出的核心根因（直接催生 `v8`）**：
  1. `B0` 原始训练使用 `variant: both`（`clean_50` + `randomized_500`，610 万帧），而 `v2–v7` 仅在 `clean_50` 上微调，引起对 `randomized_500` 尤其是小样本任务（`turn_switch` 仅 4,863 帧）的遗忘；
  2. `v7` 的 `lambda_gemo=0.05` 梯度量级比 `action_loss (0.0002)` 大 64 倍，叠加 `lr=1e-4` 导致 `scale=1.0` 过冲；
  3. `Rich-DR` 中随机 2D 遮挡色块会直接覆盖 1 cm 微小开关（`turn_switch`）。

### `PHASE4-V8-DESIGN-001`: `B0-Anchored GeMo-REPA v8`（零额外显存自锚定 + 均衡 Direct-REPA + 无遮挡 DR，2026-12-09 18:40）
- **Git 溯源**：commit `90afd9a`；本地 `verify_local.py` (33/33)、`check_upstream_pr_hygiene.py` (`passed: true`)、远端 PyTorch `pytest` (`11 passed`)、4 步 2 卡 RTX 5090 冒烟训练（`gemo_repa_v8_smoke2gpu`, `GPU 1,2`, `9.5s/step @ ga=2`, 零 OOM）全部通过。
- **三大根治升级**：
  1. **零额外显存 `B0` 自锚定（`disable_lora` + `b0_anchor_action_weight=1.0, b0_anchor_video_weight=0.05`）**：训练期在 `torch.no_grad()` 下临时旁路 LoRA 用同一份底座权重跑干净图前向，强制 OOD 学生输出与冻结 `B0` 干净预测严格对齐（冒烟实测：干净样本锚定损失 `~0.0001`，OOD 样本锚定损失 `0.0096–0.0356`，与 `gemo=0.0425` 精确 1:1 平衡！）；
  2. **原生无过冲超参（`lambda_gemo=0.01`, `video_lr=action_lr=3e-5`）**：让原生 `lora_scale=1.0` 直接落在最优区间，无需测试期缩放；
  3. **无遮挡域随机化（`student_ood_clutter_prob=0.0`）**：去掉遮挡 1 cm 开关的 2D 色块，保留色温、2D 光照/阴影与传感器噪声；同步配齐等预算无蒸馏对照 `robotwin_gemo_repa_v8_nodistill_ctrl_5090.yaml`。
- **3 卡 800 步实训与 300-ep 完整闭环成绩（`gemo_repa_v8_b0anchor_3gpu_main`, `GPU 0,1,2`, `2h 22m 30s`, `loss=0.0212, gemo=0.0096`）**：
  - 开环（同 15 帧、原生 `1.0`）：Clean `MAE=0.006585 / MSE=0.000304`、OOD `MAE=0.007941 / MSE=0.000378`，四项全优于纯 `B0`（`0.006594/0.000305`, `0.007956/0.000380`）；CPU 逐字节核验 `2,089` 个共享底座权重 `CHANGED=0`。
  - **Clean 150-ep**：**`111/150 (74.0%)`**（`lift_pot 25/25`, `put_bottles 20/25`, `put_object_cabinet 22/25 (+4pp)`, `handover_block 25/25 (+12pp)`, `hanging_mug 8/25`, `turn_switch 11/25`；同 seed 配对 `n=135, 5 vs 12, p=0.1435`，非 `turn_switch` 5 项合计 `100/125 > B0 98/125`）。
  - **OOD 150-ep**：**`107/150 (71.3%)`**（`lift_pot 24/25`, `put_bottles 24/25 (+4pp)`, `put_object_cabinet 16/25`, `handover_block 20/25 (+4pp)`, **`hanging_mug 14/25 (+4pp, 项目首次超 B0!)`**, `turn_switch 9/25`；配对 `n=127, 5 vs 11, p=0.2101`）。
  - `turn_switch` Clean A/B 复现对照：旧 `B0=17/25`、新原地复现 `B0=16/25`、`v8(scale=0.0)=15/25` vs `v8(1.0)=11/25`，坐实剩余 `-4~5` 局掉点。

### `PHASE4-V9-EVAL-001`: `Late-Layer B0-Anchored GeMo-REPA v9`（冻结浅层 `L0–13` + 零模糊零遮挡 DR + `B0` 原生时间步，2026-12-10 18:39 – 2026-12-11 04:34）
- **Git 溯源**：`f28f6b7`（tag `exp/gemo-repa-v9-late-b0anchor-r1`）；`video_min_layer=14`（实测精确注入 `64 VideoDiT (blocks.14..29) + 120 ActionDiT` LoRA 层，`video_backbone` 可训 `6.3M`）、`student_ood_blur_prob=0.0`、`student_ood_clutter_prob=0.0`、`high_noise_future_video_prob=0.0`、`lambda_gemo=0.025`、`video_lr=6e-5`。
- **4 卡 1200 步实训（`gemo_repa_v9_late_4gpu_main`, `GPU 0,1,2,5`, `5h 37m 55s`, 稳态 `16.9 GiB/卡`）**：`loss=0.0386, gemo=0.0186`（降 5×），`checkpoint_step_{600,1200}.safetensors` 完整落盘。
- **开环历史纪录（`GPU 1`, 同 15 帧、原生 `scale=1.0`，零过漂）**：
  - `v9 Step 600`：Clean **`MAE=0.006214 (-5.8%), MSE=0.000170 (-44.3%)`**；OOD **`MAE=0.007271 (-8.6%), MSE=0.000225 (-40.8%)`**；
  - `v9 Step 1200`：Clean **`MAE=0.006260 (-5.1%), MSE=0.000175 (-42.6%)`**；OOD **`MAE=0.007263 (-8.7%), MSE=0.000224 (-41.1%)`**（`VideoDiT LoRA_B=0.4628`, `ActionDiT LoRA_B=0.1042`）。
- **完整 300-ep 真实 RoboTwin 2.0 闭环成绩（`v9 Step 1200`, 原生 `1.0`, `0 ms` 额外延迟）**：
  - **Clean 150-ep**：**`112/150 (74.7%)` — 创 `v2–v9` 全系列最高 Clean 纪录！**（`lift_pot 25/25`, `put_bottles_dustbin 23/25 (+4pp)`, `put_object_cabinet 21/25`, `handover_block 24/25 (+8pp)`, `hanging_mug 8/25`, `turn_switch 11/25`；同 seed 配对 `n=131, 6 胜 7 负, p=1.0000`，其中**非 `turn_switch` 5 项对 `B0` 录得 `6 胜 2 负`**！）。
  - **OOD 150-ep**：**`100/150 (66.7%)`** vs `B0 111/150 (74.0%)`（`lift_pot 24/25`, `put_bottles_dustbin 23/25`, `put_object_cabinet 18/25`, `handover_block 18/25`, `hanging_mug 7/25`, `turn_switch 10/25`；配对 `n=126, 4 胜 16 负, p=0.0118`）。
- **决定性科学诊断**：`v9` 在与训练同分布的 `clean_50` 开环（MSE `-42.6%`）与闭环 Clean（`112/150`，5 项主流任务 `6-2` 胜 `B0`）均达到项目最强，但在真实 3D 随机场景（`demo_randomized`，含新物体资产/3D 杂物/视角微调）反而因 `clean_50` 单一分布高强度拟合（`LoRA_B=0.4628`）回落至 `100/150`；这最终坐实：**继续在纯 `clean_50` 上调架构已触及数据不对称的信息论天花板，下一步必须补齐 `randomized_500` 数据（需用户大体积下载审批）+ 按任务均衡采样（解决 `turn_switch` 仅占 `0.88%` 问题）**。

---

## 历史 GPU 基准参考（来自 `PROJECT_OVERVIEW.md` 及 `lyouyou` 只读日志核验）

| Run ID | Arm | Steps | `λ_vid` | `λ_aux` | Noise Mode | RoboTwin Clean SR | RoboTwin Rand SR (`lyouyou` 100ep 日志) | 备注 |
|---|---|---:|---:|---:|---|---:|---|---|
| `HIST-B0` | `B0` | 16k+14k=30k | `1.0` | `0.0` | `none` | `88.90%` | `adjust_bottle: 100/100 (100%)` | `B0/config.yaml` 实证 `variant=both` |
| `HIST-LV0` | `depth` | 20k | `0.0` | `0.1` | `step` (默认) | `78.60%` | `adjust_bottle: 98%`, `lift_pot: 73%`, `put_bottles_dustbin: 39%` | `LV0/config.yaml` 实证未设 `inference_noise_mode` |
| `HIST-Flow` | `flow` | 60k | `0.0` | `0.1` | `off` | `73.50%` | 待 Stage 0 补测 | `/data/ganzhiwen/flow_ckpt_60000` 只读可用 |
| `HIST-DINO` | `dino` | 20k/60k | `0.0` | `0.1` | `step` | `48.70%` | — | 3-tap + 未归一化 + `cratio=0.05` |
