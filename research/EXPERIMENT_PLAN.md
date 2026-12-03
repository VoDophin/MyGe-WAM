# MyGe-WAM 长线总实验方案 (EXPERIMENT_PLAN.md)

> **总目标（双线并进、面向顶会论文级产出）**：
> 1. **Track A（科学发现）**：严格拆解「像素/视频（B0） vs 3D 几何（DA3） vs 2D 运动（CoTracker3） vs 语义（DINOv3） vs 纯动作（A0）」对操作策略能力的因果影响——明确各自推高了哪些能力、牺牲了哪些能力、在 OOD 视觉扰动下谁更抗干扰。
> 2. **Track B（方法突破 — MyGe-WAM / GeMo-WAM）**：基于诊断发现解决当前四大结构瓶颈（视频先验丢弃、推理逐步噪声抖动、三相机拼图跨缝失真、1D/3D RoPE 错位），提出**视角解耦 + 3D RoPE 对齐 + 共享 480-slot 几何与运动联合预测 + 视频先验保留训练/零错位 1 帧快速推理**架构，在 RoboTwin 2.0 `demo_clean` 上**超越 B0（88.9%）**，在 `demo_randomized` OOD 与推理速度上取得显著优势，并在第二基准（LIBERO-Plus）验证跨环境泛化。

---

## 一、统一实验基座与评测协议（冻结不变量）

为了彻底根除历史实验的多变量混杂，从 Stage 1 起所有正式训练强制锁定以下不变量：

| 控制项 | 冻结标准 | 说明 |
|---|---|---|
| 主干与动作头 | `Wan2.2-TI2V-5B` + `ActionDiT` (`dual_system_self_attn`) | 与上游 OpenWAM B0 一致 |
| 训练数据集 | RoboTwin 2.0 `aloha-agilex`, `variant=both` (`clean_50 + randomized_500`) | 杜绝 `clean_50` 误用 |
| 步数与全局 Batch | 统一 **30,000 步**，全局 batch = **64**（4 卡 × bs16 × accum1，或 8 卡 × bs8 × accum1） | 对齐总样本数与 cosine LR 退火曲线 |
| 优化器与精度 | AdamW (`lr=1e-4`, `betas=[0.9, 0.95]`, `wd=0.01`, `warmup=5%`, cosine 到 `1e-6`), `bf16`, ZeRO-2 | 与 `configs/train.yaml` 一致 |
| 随机种子 | `project.seed=42` | 可复现采样与数据顺序 |
| 辅助梯度尺度 | 运行 `scripts/calibrate_aux_loss_scale.py` 标定 `loss_scale`，对齐 step-0 主干梯度范数比 `‖g_aux‖/‖g_action‖ = 0.25` | 消除各表征原始损失量级偏差 |
| 快速验证子集（Dev-10） | 从 50 任务中按 6 大能力维度抽 10 个代表任务 × 50 种子（500 集） | 用于推理噪声消融、P02 结构消融与快速迭代 |
| 正式全量评测（Full-50） | **50 任务 × 100 连续种子（5,000 集）**，四组同种子配对 | 区分 ID (`demo_clean`) 与 OOD (`demo_randomized`) |
| 统计检验 | `scripts/analyze_robotwin_repr.py`：精确双侧 **McNemar 检验** + 95% Wilson CI + OOD 保持率 `SR_ood / SR_clean` + 推理延迟（ms/chunk） | `p < 0.01` 视为统计显著 |

---

## 二、分阶段实验总蓝图（Stage 0 → Stage 4）

### Stage 0：零重训深度诊断（0 训练卡时，仅需评测 GPU / 已有结果）
**目的**：在花大算力重训之前，先从已有 4 组 ckpt（`B0`, `LV0@20k`, `LV0_ns0@20k`, `flow@60k`, `dino@20k`）榨出最大信息量，验证核心假设 H1/H3/H4/H5。

| 实验编号 | 内容 | 成本 | 对应假设与预期产出 |
|---|---|---|---|
| **E0.1** | **全量配对重建与能力拆解**：将 pro6000 & 5880 已有 50 任务 × 100 集日志导入 `analyze_robotwin_repr.py`，重建 `task_table_final.csv` | CPU 5 分钟 | 产出首张 6 能力维度对比表 + 逐任务 McNemar 检验 + 找出 `LV0 > flow` / `flow > LV0` 的代表任务 |
| **E0.2** | **推理噪声模式消融**：用已有 `LV0@20k`、`LV0_ns0@20k`、`flow@60k`、`dino@20k` 在 Dev-10 上分别测 `inference_noise_mode ∈ {step, fixed, off}` | 仅评测 ~2h | 验证 **H1（逐步噪声抖动假设）**，确定后续全线统一的推理噪声默认模式 |
| **E0.3** | **OOD 视觉泛化摸底（`demo_randomized`）**：用已有 4 个 ckpt 在 `demo_randomized`（先 Dev-10，若趋势强则扩 Full-50）跑一轮 | 仅评测 ~4–12h | 验证 **H4（外观不变性假设）**：看 B0 在外观扰动下掉点是否远大于 LV0 / Flow |
| **E0.4** | **因果表征探针（`probe_aux_reliance.py`）**：统计各层 ActionDiT → 480 AuxToken 的注意力权重占比；做测试期 **Aux Token 置零 / 空间打乱** 干预实验 | 仅评测 ~2h | 验证 **H5**：证明策略究竟是“真的在读预测出的几何/运动表征”，还是仅把辅助损失当成了权重正则 |

> **Stage 0 → Stage 1 决策点**：
> - 若 E0.2 显示 `fixed` 或 `off` 明显优于 `step`，则冻结该模式用于后续全部实验；
> - 若 E0.3 显示 `LV0/Flow` 的 OOD Retention Ratio 显著高于 `B0`，则立刻把 **OOD 外观鲁棒性** 升级为论文核心卖点之一！

---

### Stage 1：严格受控的表征对照闭环矩阵（Track A 主表，统一 30k 步）
**目的**：消除“步数不同 + 关视频先验混杂 + DINO 塌缩 + 梯度量级未对齐”四个历史缺陷，产出无懈可击的 **Paper Table 1**。

| 实验编号 | Arm 名称 | `λ_video` | Aux 目标 | `λ_aux` | `timestep_mode` | 核心科学问题 |
|---|---|---:|---|---:|---|---|
| **E1.0** | **`A0` (Action-Only)** | 0.0 | 无 | 0.0 | — | **真实下界**：纯 MoT 动作模仿（无视频先验、无辅助表征）到底是多少分？ |
| **E1.1** | **`B0` (Video-Prior)** | 1.0 | 无 | 0.0 | — | **官方基线**（确认严格 30k 步 + `both` 的准确基准分） |
| **E1.2** | **`LV0` (3D Geometry)** | 0.0 | DA3（4 层） | 0.1 | `zero` | 纯 3D 几何相对 `A0` 涨多少？相对 `B0` 差在哪类任务？ |
| **E1.3** | **`Flow0` (2D Motion)** | 0.0 | CoTracker3（4 层，标定 `loss_scale`） | 0.1 | `zero` | 纯多步运动相对 `A0` 与 `LV0` 各自擅长什么任务？ |
| **E1.4** | **`DINO0-fixed` (Semantics)** | 0.0 | DINOv3（P0 修复版：4 层 + Target LN + 全层 VICReg） | 0.1 | `zero` | 消除塌缩与尺度失配后，语义表征的真实上限是多少？ |
| **E1.5** | **`LV1-Depth`** | 1.0 | DA3 | 0.1 | `inherit` | **互补性检验 #1**：保留视频先验 + 3D 几何，是 1+1>2 还是冗余？ |
| **E1.6** | **`LV1-Flow`** | 1.0 | CoTracker3 | 0.1 | `inherit` | **互补性检验 #2**：保留视频先验 + 2D 运动，能否补齐动态接触任务？ |

> **关键加测（E1.5 / E1.6 的“零成本快推理”彩蛋）**：
> 利用 `mask_modes.py` 中 Action 天然不看未来视频帧的性质，对训好的 `LV1-Depth` 和 `LV1-Flow` 同时评测两种推理模式：
> - **Full-Video Inference**（9 帧，慢） vs **1-Frame Fast Inference**（只留首帧 + 480 aux token，提速 ~2–3×）！
> 若 1-Frame Fast Inference 几乎不掉点且超越 B0，这将成为极其亮眼的工程+学术贡献（呼应 FastWAM / Faster-WAM）。

---

### Stage 2：结构瓶颈消融（P02 — 释放表征潜力的关键升级）
**目的**：在 Dev-10（通过后扩 Full-50）上用 2×2 消融证明我们发现的两大结构缺陷（拼图跨缝失真 & 1D/3D RoPE 错位）是真实瓶颈，产出 **Paper Table 2 (Ablation)**。

| 实验编号 | 变体 | 教师视角处理 | Query RoPE | 验收目标 |
|---|---|---|---|---|
| **E2.0** | `LV0` / `Flow0` 基线 | 拼接 L-canvas (`num_views=1`) | 1D RoPE (`0..479`) | 对照锚点 |
| **E2.1** | `+ View-Decoupled` | 三相机切分独立过 Teacher + 分视角 `motion_w` | 1D RoPE | 验证消除接缝与腕部 ego-motion 污染的增益 |
| **E2.2** | `+ 3D Spatial RoPE` | 拼接 L-canvas | Wan 原生 3D RoPE `(t=1, h, w)` | 验证空间位置编码对齐带来的收敛加速与精度提升 |
| **E2.3** | **`+ Both (P02 Full)`** | **三相机解耦** | **3D Spatial RoPE** | 预期单表征在 `demo_clean` & `demo_randomized` 均提升 **+3~6pp** |

---

### Stage 3：核心新方法 — **MyGe-WAM (GeMo-WAM)**（Track B 旗舰主表）
**目的**：融合 Stage 1（视频先验保留 + 1 帧快推理）与 Stage 2（视角解耦 + 3D RoPE）的全部正收益，打破当前“三选一互斥”限制，冲击 **Full-50 `demo_clean` > 90%（超越 B0 88.9%）+ `demo_randomized` 大幅领跑 + 推理速度显著快于 B0**！

| 实验编号 | 模型设计 | 核心机制 | 对比指标 |
|---|---|---|---|
| **E3.1** | **`GeMo-WAM (lv0)`** | 共享 480 slot（P02 视角解耦 + 3D RoPE）+ **双头联合预测（DA3 几何 + CoTracker3 多步运动）** + EMA 自适应梯度平衡，`λ_video=0` | 验证“几何 + 运动”无视频流能否逼近甚至追平 B0（证明 1+1>2） |
| **E3.2** | **`GeMo-WAM (lv1 + FastInfer)`** | 在 E3.1 基础上保留视频先验共训练（`λ_video=1.0` 或余弦退火 `1.0 → 0.2`），**推理期切换为 1-Frame Fast Inference** | **旗舰主模型**：同时对比 `B0` 的 Clean SR、Randomized OOD SR、以及单次推理耗时（ms/chunk） |
| **E3.3** | **`GeMo-3DFlow` (进阶探索)** | 用 DA3 逐帧深度把 CoTracker3 2D 轨迹升维为 **伪 3D Scene Flow `(Δx, Δy, Δz)`**，测试统一 3D 动力学目标是否比分离双头更强 | 探索性高潜力加分项（若 Dev-10 显著优于 E3.2 再扩 Full-50） |

---

### Stage 4：跨基准泛化验证（防过拟合评审质疑）
**目的**：顶会审稿人最常质疑“只在 RoboTwin 2.0 有效”。利用本仓库 `benchmarks/libero-plus/` 现成桥接：
- **E4.1**：将 `B0`、`A0`、`LV0` 与旗舰 `MyGe-WAM (E3.2)` 迁移微调/评测到 **LIBERO-Plus**（含背景、视角、光照、物体位置等系统性 OOD 扰动，直接对标 Faster-WAM 基准），验证表征规律与 `MyGe-WAM` 增益具有跨环境普适性。

---

## 三、Go / No-Go 核心决策树

```mermaid
flowchart TD
    S0["Stage 0: 零重训诊断 (噪声消融 + OOD + 探针)"] --> D1{"E0.2 推理噪声 fixed/off\n是否显著优于 step?"}
    D1 -- 是 --> F1["锁定最优 inference_noise_mode 写入全线默认"]
    D1 -- 否 --> F2["保留原配置, 排查其他掉点源"]
    F1 --> S1["Stage 1: 30k 严格控制矩阵 (A0/B0/LV0/Flow0/DINO0/LV1)"]
    F2 --> S1
    S1 --> D2{"LV1 (Video+Aux) 是否\n超越 B0 且支持 1-Frame 快推理?"}
    D2 -- 是 --> S2["Stage 2: P02 视角解耦 + 3D RoPE 2x2 消融"]
    D2 -- 否 --> A1["先分析 Probe 结果: 是 Aux 未被读到\n还是梯度干扰? 调低 λ_aux/做门控后重验"]
    A1 --> S2
    S2 --> S3["Stage 3: 旗舰 MyGe-WAM (GeMo 联合 + FastInfer)"]
    S3 --> D3{"Clean > B0 (88.9%)\n且 OOD & 延迟双优?"}
    D3 -- 是 --> S4["Stage 4: LIBERO-Plus 跨基准验证 + 上游 PR + 论文定稿"]
    D3 -- 否 --> A2["切入 E3.3 伪 3D Scene Flow 或\n测试期 Aux Verifier Best-of-N 采样"]
    A2 --> S4
```

---

## 四、论文主表 / 附图映射（每一张卡都为论文服务）

| 论文位置 | 图表内容 | 直接对应实验 |
|---|---|---|
| **Table 1（主表）** | RoboTwin 2.0 Full-50（`demo_clean` + `demo_randomized` + OOD 保持率 + 推理延迟）：`A0` / `B0` / `LV0` / `Flow0` / `DINO0-fixed` / `LV1` / **`MyGe-WAM`** | Stage 1 + Stage 3 |
| **Figure 1（核心洞察图）** | 6 大能力维度雷达图 / 柱状图 + 逐任务 McNemar 显著性热图（展示 Geometry vs Motion vs Pixel 各自推高和牺牲的能力） | Stage 0 (E0.1) + Stage 1 |
| **Figure 2（机制解释图）** | ActionDiT → AuxToken 逐层注意力权重分布 + 测试期 Aux 置零/打乱因果干预掉点曲线 | Stage 0 (E0.4) |
| **Table 2（结构消融表）** | P02 2×2 消融（视角解耦 × 3D RoPE）+ 推理噪声模式（`step/fixed/off`）+ `GeMo` 双头 vs 单头 + 1-Frame Fast Inference 速度-精度权衡 | Stage 0 (E0.2) + Stage 2 + Stage 3 |
| **Table 3（跨基准泛化）** | LIBERO-Plus 多维 OOD 评测对比 `B0` vs `MyGe-WAM` | Stage 4 |
| **Figure 3（定性失败归因）** | 典型任务对比拼图 + 四类失败模式（几何定位误差 / 运动时机滑脱 / 语义混淆 / 长程卡死）占比堆叠图 | Stage 0 + Stage 3 |

---

## 五、当前阶段与近期本地可执行排期（无需等待实验室服务器）

在正式 GPU 跑 Stage 0–3 之前，本地夜间波次（23:00 & 04:00）已排定无缝衔接的工程与原型交付：
1. **Wave 1**：`W1-1` 实现 **E0.4 因果探针脚本 `scripts/probe_aux_reliance.py`** + 单测；`W1-2` 实现 **P02 `multiview_canvas.py` 视角解耦切分/回拼与分视角光流权重** + 单测。
2. **Wave 2**：`W2-1` 实现 **P02 Wan 原生 3D Spatial RoPE (`rope_mode="spatial_3d"`)** + 单测；`W2-2` 实现 **P03 `gemo_group.py`（共享 480-slot 几何+运动双头原型 + `lv1` 训练 / `1-Frame` 快推理一致性测试）**。
3. **Wave 3**：`W2-3` 编写 **Google Cloud / Colab 一键冒烟与标定脚本**（跑通 Gate 1 的 `pytest` + `calibrate_aux_loss_scale.py` + 50 步冒烟），随时等你云端或实验室 GPU 就绪直接点火开跑！
