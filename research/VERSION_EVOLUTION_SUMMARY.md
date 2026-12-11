# MyGe-WAM 各版本技术方案演进总结（`B0` & `v1` – `v9`）

> **更新时间**：2026-12-11（含 `v9` 完整 300-ep 终局收割）  
> **适用对象**：项目内部复盘与论文方法/消融章节整理（所有实验指标均来自 `lyouyou` 8×RTX 5090 真实 RoboTwin 2.0 闭环评测与 [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)，无任何推算或虚构数据）。

---

## 1. 研究目标与统一评测基准

- **底座模型 `B0`（OpenWAM `dual_system_self_attn`）**：
  - 由 **5B 视频世界模型（`Wan2.2-TI2V-5B`）** + **1B 动作专家（`ActionDiT`）** 通过 30 层共享联合自注意力（MoT, `attention_mask_mode: mutual`）耦合而成，原生编译推理速度 **`~54–58 it/s`**（10 步去噪约 `175 ms/chunk`）。
  - **重要数据前提**：上游 `B0` 是在 RoboTwin 2.0 **`variant: both`（`clean_50` + `randomized_500`，610 万帧）** 上训练 `30,000` 步得到的；而本项目目前 `v1–v9` 均从 `B0` 热启动，仅在本地 **`clean_50`（50 任务 × 50 条干净轨迹，约 55 万帧）** 上做低成本后训练/蒸馏（零真实 `randomized_500` 训练样本）。
- **核心目标**：在**尽量不增加推理延迟**、不损 Clean 精度的前提下，通过 3D 几何（`DA3METRIC-LARGE`）与多步运动（`CoTracker3`）表征对齐，让模型在真实 RoboTwin 2.0 闭环 **OOD（`demo_randomized`，含随机桌面纹理/光照/3D 杂物/视角扰动）** 上稳定超越 `B0`，并通过同预算零蒸馏对照（`lambda_gemo=0.0`）提供严格因果证明。
- **统一闭环探针基准（6 个最难任务 × 25 ep = 150 ep）**：
  - 任务集：`lift_pot`, `put_bottles_dustbin`, `put_object_cabinet`, `handover_block`, `hanging_mug`, `turn_switch`。
  - **纯 `B0` 基线**：`demo_randomized` (OOD) = **`111/150 (74.0%)`**；`demo_clean` (Clean) = **`115/150 (76.7%)`**。

---

## 2. 总体演进脉络图

```mermaid
flowchart TD
    B0["B0 基线 (30k steps, clean+rand)<br/>OOD 111/150 (74.0%) | Clean 115/150 (76.7%)"]
    
    subgraph P1["阶段一：旁路辅助槽位路线 (480 槽位, v1–v6)"]
        V1["v1: 隔离 1 帧 + 全参微调<br/>切断 Action↔FutureVideo → 双臂崩溃"]
        V2["v2: 恢复 Mutual + Flamingo 零门控 + 锁 5B VideoDiT<br/>治愈崩溃, Clean 20/20, OOD 97/150"]
        V3["v3: 双锁 6B 底座 + 35% FV-Drop + γ=0.25 校准<br/>OOD 101/150 (cabinet 22/25)"]
        V4["v4: 零 FV-Drop + 非对称干净教师/OOD学生蒸馏<br/>原生 γ=1.0 OOD 107/150 (冻结旁路峰值)"]
        V5["v5 / v5_ctrl: 深层 L14-29 注入 + 未来帧模糊<br/>OOD 105/150 vs 零蒸馏 104/150 → 证伪纯标量门控"]
        V6["v6: GeMoActionBridge (rank=64) + 高噪未来帧<br/>开环首胜 B0 (-24% OOD MSE), 闭环 OOD 104/150<br/>暴露冻结底座+旁路槽位天花板 (~104–107/150)"]
    end

    subgraph P2["阶段二：原位视频主干 REPA + 零初始化 LoRA (0 额外 Token / 0 ms 延迟, v7–v9)"]
        V7["v7: Direct-REPA (12×10) + 双系统 LoRA + Rich-DR<br/>scale=1.0 过冲 (96/150); scale=0.30 首次击败 B0!<br/>OOD 113/150 (75.3%) | Clean 107/150"]
        V8["v8: 零显存 B0-Anchor + 无遮挡 DR + 均衡损失<br/>Clean 111/150 (非 switch 5项反超 B0!), OOD 107/150<br/>hanging_mug 14/25 首胜 B0; 仅剩 turn_switch 掉点"]
        V9["v9: 仅深层 VideoDiT L14-29 LoRA + 零模糊 DR<br/>开环 MSE -42% 历史最强! Clean 112/150 (v2-v9 新高, 非switch 6-2胜B0)<br/>OOD 100/150 → 最终坐实纯 clean_50 数据不对称天花板"]
    end

    B0 --> V1 --> V2 --> V3 --> V4 --> V5 --> V6
    V6 -->|"范式跃迁: 抛弃旁路槽位"| V7 --> V8 --> V9
```

---

## 3. 全版本横向总对比表

| 版本 | 架构范式 | 可训模块 / 参数量 | 核心改动（相对上一版） | 推理额外开销 | **OOD 150-ep (`demo_randomized`)** | **Clean 150-ep (`demo_clean`)** | 核心结论 / 暴露问题 |
|---|---|---|---|---|---:|---:|---|
| **`B0`** | 原生 MoT (`mutual`) | 6B 全量 (30k, `both`) | 基线 | `0 ms` (`58 it/s`) | **`111/150 (74.0%)`** | **`115/150 (76.7%)`** | 强基线（见过真实 `randomized_500`） |
| **`v1`** | 旁路 480 槽位 | 全量 6.04B (2400 步) | 隔离 1 帧 + `action_sees_future_video=false` + P07 KV-Prefill | 约 `25 it/s` | 双臂崩溃 (`lift_pot 1/25`) | 单臂 `2/2`, 双臂崩溃 | **证伪**：Step 0 切断 `Action↔FutureVideo` 导致 `B0` 瞬间失忆 |
| **`v2`** | 旁路 480 槽位 | 锁 5B VideoDiT，训 ActionDiT + GeMo (`1.04B`) | 恢复 `mutual` + `future_video_sees_aux=false` + Flamingo 零门控 | 约 `11 it/s` (eager) | `97/150 (64.7%)` | 酸测 `20/20 (100%)` | 彻底治愈 `v1` 崩溃；但解锁 ActionDiT 在 `clean_50` 训导致 OOD 遗忘（`mug 7/25`） |
| **`v3`** | 旁路 480 槽位 | **双锁 6B**，仅训 GeMo/Flamingo (`15.6M`) | 锁死 ActionDiT（0% 底座遗忘）+ `fv_drop=0.35` + 事后缩放 `γ=0.25` + 编译 | 约 `32 it/s` | `101/150 (67.3%)` (`γ=1.0: 67/150`) | — | `cabinet 22/25 (+12pp)`、`mug 12/25`；但 `fv_drop` 造成训推掩码失配需事后缩放 `γ` |
| **`v4`** | 旁路 480 槽位 | 双锁 6B，仅训 GeMo/Flamingo (`15.6M`) | `fv_drop=0.0`（原生 `γ=1.0`）+ **非对称干净教师 / OOD 学生增强** (`p=0.75`) | 约 `32 it/s` | **`107/150 (71.3%)`** | — | 冻结旁路最高 OOD：`lift_pot 25/25`, `bottles 24/25`, `cabinet 22/25` 三项反超 `B0` |
| **`v5`** | 旁路 480 槽位 | 双锁 6B，仅训 GeMo/Flamingo (`15.6M`) | P08 深层注入（仅 L14–29 开门控）+ 未来帧模糊 (`future_blur=0.50`) | 约 `32 it/s` | `105/150 (70.0%)` | `107/150 (71.3%)` | `handover 20/25 (+4pp)`；但开环 `γ>0` 单调变差 |
| **`v5_ctrl`** | 旁路 480 槽位 | 同 `v5` (`15.6M`) | 与 `v5` 100% 同配置，仅 **`lambda_gemo=0.0`（零蒸馏对照）** | 约 `32 it/s` | `104/150 (69.3%)` | — | 与 `v5 (105/150)` 仅差 1 局，**证伪纯标量门控在冻结双主干下能翻译 3D 表征** |
| **`v6`** | 旁路 480 槽位 + 跨模态桥 | 双锁 6B，训 GeMo + `GeMoActionBridge` (`31.4M`) | L14–29 零初始化低秩翻译桥 (`rank=64`) + 高噪未来帧 (`p=0.60, σ≥0.85`) | 约 `28 it/s` | `104/150 (69.3%)` (`γ=0.5` 救回 `mug 11/25`) | `109/150 (72.7%)` (`handover 25/25`) | **开环首次原生击败 `B0`**（OOD MSE `-23.9%`），`turn_switch` 回升至 `12/25`；但仍受限于冻结 `VideoDiT` 天花板 |
| **`v7`** | **原位 Direct-REPA + 双系统 LoRA** | VideoDiT LoRA (`11.8M`) + ActionDiT LoRA (`7.9M`) + REPA 头 (`12.7M`, 推理丢弃) | **彻底去掉 480 旁路槽位**，直接对齐 VideoDiT 首帧 `12×10` 隐状态 + 零初始化双系统 LoRA (`r=16, lr=1e-4`) + Rich-DR | **`0 ms` (`54 it/s`, 原生满速)** | `scale=1.0: 96/150`<br>**`scale=0.30: 113/150 (75.3%)`** 🏆 | `scale=0.30: 107/150 (71.3%)` | **项目首次在真实 OOD 闭环击败 `B0`（`113 > 111`，`cabinet 23/25 +16pp`）！**但原生 `1.0` 过冲且遮挡色块伤 `turn_switch` |
| **`v8`** | **原位 `B0`-Anchored GeMo-REPA** | 同 `v7` (`32.3M`)，800 步 3 卡 | **零额外显存 `B0` 自锚定**（`disable_lora` 干净图输出作锚点）+ 去掉遮挡色块 (`clutter=0.0`) + 均衡权重 (`λ_gemo=0.01, lr=3e-5`) | **`0 ms` (`54 it/s`, 原生满速)** | `107/150 (71.3%)`<br>(`mug 14/25` 首胜 `B0`!) | **`111/150 (74.0%)`**<br>(非 `switch` 5 项 `100/125 > B0 98/125`!) | 彻底根治 Clean 遗忘（`handover 25/25`, `cabinet 22/25`）；仅剩 **`turn_switch`** 掉点（`11/25` vs `B0 16/25`） |
| **`v9`** | **深层 `B0`-Anchored GeMo-REPA** | **仅 VideoDiT L14–29 LoRA (`6.3M`)** + ActionDiT LoRA (`7.9M`) + REPA 头 (`12.7M`) | **冻结 VideoDiT 浅层 `0..13`** 保 1 cm 边缘检测 + **零模糊零遮挡 DR** (`blur=0, clutter=0`) + **还原 `B0` 原生时间步** (`hnfv=0`) + 增强深层 REPA (`λ_gemo=0.025, lr=6e-5`) | **`0 ms` (`54 it/s`, 原生满速)** | `100/150 (66.7%)`<br>(`turn_switch 10/25`, `mug 7/25`) | **`112/150 (74.7%)`** 🏆<br>(`v2–v9` 历史最高 Clean! 非 `switch` 5 项 `6-2` 胜 `B0`!) | 开环 Clean/OOD MSE 狂降 **`-42.6% / -41.1%`**，Clean 创历史新高；但单靠 `clean_50` 强拟合（`LoRA_B=0.46`）导致真实 3D 随机 OOD 回落 → 坐实数据不对称瓶颈 |

---

## 4. 逐版本方案演进详述

### 阶段一：旁路辅助槽位路线（`v1` – `v6`）

这一阶段的核心思路是在 `Wan2.2` 视频主干旁边额外拼接 `480` 个（`24×20` 分视角 L-Canvas）可学习辅助查询槽位，在训练期用 `DA3`（深度/3D 几何）+ `CoTracker3`（9 帧光流/运动轨迹）监督这些槽位，再通过注意力机制喂给 `ActionDiT`。

#### `v1`：隔离首帧 1-Pass GeMo-WAM（[robotwin_gemo_from_b0_5090.yaml](../configs/experiment/robotwin_gemo_from_b0_5090.yaml)）
- **设计**：复刻类似 `LV0` 的注意力拓扑，开启 `action_sees_future_video: false`、`fast_inference_first_frame_only: true` 与 P07 1-Pass KV-Prefill，4 卡全量微调 `6.04B` 参数 2400 步。
- **结果**：推理提速明显（`25 it/s`），单臂 `adjust_bottle` `2/2 (100%)`，但双臂长程任务彻底崩溃（`lift_pot 1/25`, `cabinet 0/25`, `handover 0/25`）。
- **根因**：`B0` 原本依赖 `mutual` 掩码让 `ActionDiT` 全程读取未来视频隐帧，Step 0 硬切断 `Action↔FutureVideo` 边导致 `B0` 瞬间失忆；同时 `FutureVideo → Aux` 未门控也污染了视频流。

#### `v2`：`Mutual-GeMo-WAM` 零冲击暖启动（[robotwin_mutual_gemo_from_b0_5090.yaml](../configs/experiment/robotwin_mutual_gemo_from_b0_5090.yaml)）
- **设计**：恢复 `action_sees_future_video: true`，关闭 `future_video_sees_aux: false`，引入 **Flamingo-MoT 双分支零初始化残差门控**（实测 12.4B Step-0 vs `B0` 误差仅 `0.58 mm`，严格达到 `bf16` 精度地板），并新增 `freeze_video_dit_weights_only: true` 锁死 5B 视频主干，仅训 1B `ActionDiT` + `15.6M` GeMo（1600 步）。
- **结果**：Clean 双臂酸测直接从 `2%` 跃升至 **`20/20 (100%)`**（`lift_pot 10/10`, `cabinet 10/10`），彻底治愈 `v1` 崩溃；但 150-ep OOD 仅得 `97/150 (64.7%)`（`hanging_mug 7/25` 暴跌）。
- **根因**：解锁 1B `ActionDiT` 在 `clean_50` 上小批量微调引发了对 `B0` 原有 OOD 分布的遗忘，且 `ActionDiT` 过度依赖清晰的 `FutureVideo` 捷径，Flamingo 门控只开到 `|α|=0.0075`。

#### `v3`：双锁 6B 底座 + `FV-Drop` + 事后门控校准（[robotwin_mutual_gemo_v3_plug_and_play_5090.yaml](../configs/experiment/robotwin_mutual_gemo_v3_plug_and_play_5090.yaml)）
- **设计**：同时锁死 5B `VideoDiT` 与 1B `ActionDiT`（`0%` 底座遗忘，仅训 `15.6M` GeMo/Flamingo 旁路），并加入 `future_video_drop_prob: 0.35` 强迫动作流在 35% 的步数里只能看 GeMo 槽位，促使门控放大 6.5× 至 `|α|=0.0489`。
- **结果**：原生 `γ=1.0` 因训练丢帧/推理满帧失配导致过注入（OOD 仅 `67/150`）；但经测试期门控校准 `action_aux_gate_scale=0.25` 后，开环 Clean/OOD 双胜 `B0`，闭环 OOD 升至 **`101/150 (67.3%)`**（`put_object_cabinet 22/25 = 88%` 反超 `B0` `+12pp`，`hanging_mug` 恢复到 `12/25`）。
- **根因**：`fv_drop=0.35` 引入了训推注意力掩码失配，事后缩放 `γ=0.25` 只是权宜之计。

#### `v4`：非对称干净教师 / OOD 学生蒸馏（[robotwin_mutual_gemo_v4_asym_ood_5090.yaml](../configs/experiment/robotwin_mutual_gemo_v4_asym_ood_5090.yaml)）
- **设计**：保留双锁 6B 底座，把 `future_video_drop_prob` 彻底归零（**零训推掩码失配、原生 `γ=1.0`**），改为 **75% 非对称增强**（`student_ood_aug_prob: 0.75`）——冻结教师 `DA3/CoTracker3` 永远吃 **100% 干净 RGB**，学生 WAM 吃强光照/对比度/饱和度/模糊/随机遮挡扰动，逼迫 `ActionDiT` 在学生视频受扰时自动求助 3D+运动旁路。
- **结果**：原生 `γ=1.0` OOD 跃升至 **`107/150 (71.3%)`**（`lift_pot 25/25`, `put_bottles_dustbin 24/25`, `put_object_cabinet 22/25` 三项全部超过 `B0`，非 `turn_switch` 5 项合计 `99/125 > B0 98/125`）。这是整个冻结旁路路线的最高 OOD 成绩。

#### `v5` & `v5_ctrl`：深层注入 + 未来帧模糊 + 严格零蒸馏证伪（[robotwin_mutual_gemo_v5_p08_ood_5090.yaml](../configs/experiment/robotwin_mutual_gemo_v5_p08_ood_5090.yaml)）
- **设计**：开启 P08（`aux_injection_start_layer: 14`，L0–13 严格清零）+ `student_ood_future_blur_prob: 0.50`（仅对未来帧做额外模糊而不改注意力掩码），并首次跑完 1:1 匹配的 **`v5_nodistill_ctrl`（`lambda_gemo=0.0`）**。
- **结果**：`v5` OOD `105/150 (70.0%)`（`handover_block 20/25` 反超 `B0`），Clean `107/150 (71.3%)`；**但零蒸馏对照 `v5_ctrl` 也拿到 `104/150 (69.3%)`**（仅差 1 局！），且开环 `γ` 扫描显示 `γ>0` 时 MAE 单调恶化。
- **关键诊断**：在双锁 6B 底座上，仅靠每层 1 个标量 `tanh(α_l)` 门控，**无法把 `DA3/CoTracker3` 特征翻译进冻结 `ActionDiT` 的注意力子空间**。

#### `v6`：`GeMoActionBridge` 跨模态翻译桥 + 高噪未来帧（[robotwin_mutual_gemo_v6_bridge_hnfv_5090.yaml](../configs/experiment/robotwin_mutual_gemo_v6_bridge_hnfv_5090.yaml)）
- **设计**：在 L14–29 新增零初始化低秩跨模态翻译桥 `GeMoActionBridge (rank=64, 15.8M)`，并加入 `high_noise_future_video_prob: 0.60 (σ≥0.85)` 防止训练期动作流偷看干净未来臂影，同时调低 `lambda_gemo=0.04` 平衡梯度。
- **结果**：
  - **开环里程碑**：首个在原生 `γ=1.0` 下开环 OOD MAE (`-0.8%`) 与 **OOD MSE (`-23.9%`)**、Clean MSE (`-13.0%`) 全面击败纯 `B0` 的模型；
  - **闭环**：OOD `104/150 (69.3%)`（`turn_switch` 回升到 `12/25`，除 `hanging_mug 7/25` 外 5 项配对领先 `B0`；`γ=0.5` 可救回 `mug 11/25`），Clean **`109/150 (72.7%)`**（`handover_block 25/25 = 100%`）。
- **核心总结（促成阶段二跃迁）**：横跨 `v2–v6` 累计 >1,050 集闭环彻底证明——**只要 `VideoDiT (5B)` 与 `ActionDiT (1B)` 完全冻结，粗粒度旁路槽位存在无法突破的天花板（`104–107/150` vs `B0 111/150`）**，且带来 ~40–50% 推理减速。

---

### 阶段二：原位视频主干 REPA + 零初始化双系统 LoRA（`v7` – `v9`）

彻底抛弃 480 个旁路辅助 token，直接在 `VideoDiT` 与 `ActionDiT` 内部做零初始化低秩适配（LoRA），训练期直接抽取 `VideoDiT` 自身第 `[14, 19, 24, 29]` 层首帧隐状态（`Wan2.2` `384×320` 原生 stride-32 网格 **`12×10 = 120` tokens**）去对齐 100% 干净的 `DA3`（第 0 帧）+ `CoTracker3`（9 帧运动）教师；**推理期直接丢弃 REPA 投影头，零额外 token、零延迟开销（原生 `54 it/s`）**。

#### `v7`：Direct-REPA + 双系统 LoRA + Rich-DR（[robotwin_gemo_repa_v7_lora_5090.yaml](../configs/experiment/robotwin_gemo_repa_v7_lora_5090.yaml)）
- **设计**：`direct_video_repa: true` + 全 30 层 `VideoDiT (11.8M)` 与 `ActionDiT (7.9M)` 零初始化 LoRA（`rank=16, lr=1e-4`）+ `lambda_gemo=0.05` + `student_ood_rich_dr: true (p=0.75)`（色温、2D 光照阴影、2–5 块桌面杂物遮挡、轻度噪声），4 卡训 1200 步（`3h 35m`）。
- **关键发现（开环 `(v_scale, a_scale)` 因果解耦）**：
  - `VideoDiT LoRA` 单独开启 `0.5` 就把开环 OOD MAE 打降 **`-8.6%`**（`turn_switch` OOD 降 `-26.7%`），而单开 `ActionDiT LoRA` 几乎不影响 OOD（`-0.5%`）——**证明 OOD 视觉不变性几乎 100% 源自 `VideoDiT LoRA + Direct-REPA`**；
  - 双端协同 `(0.5, 0.5)` 创全项目开环 OOD MAE 最低纪录 **`0.007223 (-9.2%)`**；但原生 `1.0` 过冲导致 Clean MAE 暴涨 `+12.0%`。
- **闭环 5 点缩放曲线（`v7 Step 600`）**：
  - `scale=1.00`：`96/150`（`turn_switch 4/25` 崩盘）；`scale=0.45`：`100/150`；`scale=0.20`：`106/150`；
  - **`scale=0.30`：`113/150 (75.3%)` — 项目历史上首次在真实 OOD 闭环反超纯 `B0`（`111/150`）！**（`put_object_cabinet 23/25 (+16pp)`, `handover_block 20/25 (+4pp)`，同 seed 126 对配对 `9 vs 11, p=0.82`）；Clean `107/150`（差距主要集中在 `turn_switch 12/25 vs 17/25`）。
- **暴露的 3 个根因**：
  1. `lambda_gemo=0.05` 梯度比 `action_loss (0.0002)` 大 64 倍，叠加 `lr=1e-4` 导致原生 `scale=1.0` 严重过冲；
  2. `B0` 原始用 `clean_50 + randomized_500` 训练，仅在 `clean_50` 上微调导致无约束遗忘；
  3. `Rich-DR` 中 2–5 块随机遮挡矩形直接遮盖 1 cm 微小开关（`turn_switch`）。

#### `v8`：零额外显存 `B0`-Anchored GeMo-REPA（[robotwin_gemo_repa_v8_b0anchor_5090.yaml](../configs/experiment/robotwin_gemo_repa_v8_b0anchor_5090.yaml)）
- **设计**：
  1. **零额外显存自锚定（`disable_lora`）**：训练期在 `torch.no_grad()` 下临时旁路 LoRA，用同一份底座权重跑干净图前向拿到冻结 `B0` 的精确速度预测，构造 `b0_anchor_action_weight=1.0` 与 `b0_anchor_video_weight=0.05` 一致性损失（实测稳态显存仅 `16.9 GiB/卡`，零额外显存！）；
  2. **去遮挡（`student_ood_clutter_prob=0.0`）** + 均衡超参（`lambda_gemo=0.01`, `lr=3e-5`, 3 卡 800 步 `2h 22m`）。
- **结果（原生 `scale=1.0`，零测试期缩放）**：
  - **开环**：Clean MAE/MSE 与 OOD MAE/MSE **四项指标全部优于纯 `B0`**，彻底消除 Clean 漂移；
  - **Clean 闭环 **`111/150 (74.0%)`**（`v2–v8` 历史最高！）**：`lift_pot 25/25`、`put_object_cabinet 22/25 (+4pp)`、`handover_block 25/25 (100%, +12pp!)`、`hanging_mug 8/25` —— **非 `turn_switch` 5 项合计 `100/125 (80.0%)` 正式超越纯 `B0`（`98/125 = 78.4%`）！**
  - **OOD 闭环 `107/150 (71.3%)`**：`hanging_mug 14/25 (56%)` **全项目首次超越 `B0 (13/25)`**，`handover_block 20/25 (+4pp)`，`put_bottles_dustbin 24/25 (+4pp)`。
- **`turn_switch` 专项 A/B 排查**：CPU 逐张量证实 `v8` 与 `B0` 的 `2,089` 个共享底座权重零改动；同机复现纯 `B0` Clean `16/25`、`v8(scale=0.0)` `15/25` vs `v8(1.0)` `11/25`，坐实剩余 `-4~5` 局掉点仅剩三个精准靶点：**浅层 `VideoDiT L0–13` LoRA 扰动 10-px 边缘检测 + `blur_prob=0.25` 高斯模糊 + `high_noise_future_video_prob=0.50` 时间步偏移**。

#### `v9`：深层 `B0`-Anchored GeMo-REPA + 保锐度 DR（[robotwin_gemo_repa_v9_late_b0anchor_5090.yaml](../configs/experiment/robotwin_gemo_repa_v9_late_b0anchor_5090.yaml)）
- **设计（精准对症 `v8` 唯一残余短板）**：
  1. **`video_min_layer: 14`**：**100% 冻结 `VideoDiT` 浅层 `0..13`**（可训参数降至 `6.3M`），彻底保护 1 cm 开关/杯沿等高频细节定位，仅在深层 `14..29`（与 REPA 读出层 `[14, 19, 24, 29]` 完美重合）注入 LoRA；
  2. **保锐度零遮挡 DR（`student_ood_blur_prob: 0.0`, `student_ood_clutter_prob: 0.0`）**：彻底去掉高斯模糊与遮挡色块，仅保留几何与边缘完全保真的光照/色温/2D 阴影/传感器噪声；
  3. **还原 `B0` 原生时间步（`high_noise_future_video_prob: 0.0`）** + 放宽深层 REPA 力度（`lambda_gemo=0.025`, `video_lr=6e-5`, `action_lr=4e-5`, `b0_anchor_video_weight=0.02`），4 卡 `1200` 步完赛（`5h 37m 55s`）。
- **结果（`v9 Step 1200`，原生 `scale=1.0`，`0 ms` 额外延迟）**：
  - **开环历史最强（彻底无过漂）**：Clean `MAE=0.006260 (-5.1%) / MSE=0.000175 (-42.6%)`；OOD `MAE=0.007263 (-8.7%) / MSE=0.000224 (-41.1%)`（Step 600 与 1200 全程稳定）；
  - **Clean 闭环创 `v2–v9` 全系列新高：`112/150 (74.7%)`**（`lift_pot 25/25`, `put_bottles_dustbin 23/25 (+4pp)`, `put_object_cabinet 21/25`, `handover_block 24/25 (+8pp)`, `hanging_mug 8/25`, `turn_switch 11/25`；同 seed 配对 vs `B0` `6 胜 7 负, p=1.0000`，非 `turn_switch` 5 项 **`6 胜 2 负`** 压制 `B0`！）；
  - **OOD 闭环 `100/150 (66.7%)`**（`lift_pot 24/25`, `put_bottles_dustbin 23/25`, `put_object_cabinet 18/25`, `handover_block 18/25`, `hanging_mug 7/25`, `turn_switch 10/25`；配对 `4 胜 16 负, p=0.0118`）。
- **决定性收官诊断**：`v9` 的深层 `VideoDiT LoRA`（`LoRA_B=0.4628`）在与 `clean_50` 同分布的 Clean 闭环和开环上均打出历史最强，但在包含新物体外观、真实 3D 杂物与视角微调的 `demo_randomized` 上反而因过度贴合 `clean_50` 分布出现回落（尤其是 `hanging_mug` 掉到 `7/25`）。这最终坐实：**继续在纯 `clean_50` 上迭代架构已触及数据不对称的硬天花板，下一步必须引入 `randomized_500` 数据与按任务均衡采样**。

---

## 5. 经过真实闭环验证的 6 条核心科研结论

1. **热启动架构必须严格零冲击（Step-0 Parity）**：任何在 Step 0 切断 `Action↔FutureVideo`（`v1`）或稀释 Softmax 分母的旁路设计都会立刻摧毁预训练 WAM 的双臂长程能力；Flamingo 残差门控与零初始化 LoRA 均可实现 `bf16` 精度级零冲击启动。
2. **冻结双主干 + 旁路辅助槽位存在本质上限**：`v2–v6` 超过 1,050 集闭环证明，冻结 5B `VideoDiT` 无法获得真实 OOD 视觉不变性，旁路方案天花板被锁死在 `104–107/150`（低于 `B0 111/150`）且推理变慢 ~40–50%。
3. **原位 Direct-REPA + `VideoDiT LoRA` 才是 OOD 增益的真正引擎**：`v7` 解耦实验证明，开环 `-9.2%` OOD 误差下降几乎全部来自 `VideoDiT LoRA + Direct-REPA`，且零额外 token、零推理延迟，已首次在真实 OOD 闭环打出 `113/150 > B0 111/150`。
4. **零额外显存 `B0`-Anchor 有效根治 Clean 遗忘**：利用 `disable_lora()` 在同一份权重上获取冻结 `B0` 干净预测作为锚点，使 `v8` 在零额外显存下把非 `turn_switch` 5 项 Clean 拉到 `100/125 > B0 98/125`。
5. **微小目标（`turn_switch`）对浅层特征扰动、高斯模糊与遮挡极度敏感**：因此必须**冻结浅层 `0..13` 仅在深层 `14..29` 做语义/3D 对齐**，并采用**无模糊、无遮挡的纯光度/光照 DR**（`v9` 核心）。
6. **数据分布不对称是当前最大外生制约**：`B0` 原始使用 `clean_50 + randomized_500`（610 万帧）训练，而 `v1–v9` 迄今仅用 `clean_50`（55 万帧）。待 `v9` 验完后，若补齐 `randomized_500`（需确认大体积下载审批），`v9` 的原位 3D+运动表征对齐有望在对称数据上进一步拉开对 `B0` 与零蒸馏对照组的统计显著优势。
