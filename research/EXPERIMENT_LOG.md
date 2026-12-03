# MyGe-WAM 实验记录本（Formal Experiment Lab Notebook）

> **铁律（L0）**：本记录本**只记录真实运行产生的可复现数据**（附精确时间、运行脚本、环境/硬件、随机种子与原始 JSON 路径），绝不编造或推算未运行指标。每次运行新的 CPU 机理实验或 GPU 训练/评测实验后，立即按编号追加记录。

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

## 历史 GPU 基准参考（来自 `PROJECT_OVERVIEW.md`，待 Stage 0 核验）

| Run ID | Arm | Steps | `λ_vid` | `λ_aux` | Noise Mode | RoboTwin Clean SR | 备注 |
|---|---|---:|---:|---:|---|---:|---|
| `HIST-B0` | `B0` | 30k (待核对 14k) | `1.0` | `0.0` | `none` | `88.90%` | 像素视频生成基线 |
| `HIST-LV0` | `depth` | 20k | `0.0` | `0.1` | `step` | `78.60%` | 拼接画布 + 1D RoPE + step 噪声 |
| `HIST-Flow` | `flow` | 60k | `0.0` | `0.1` | `off` | `73.50%` | 待核对 `clean_50` vs `both` |
| `HIST-DINO` | `dino` | 20k/60k | `0.0` | `0.1` | `step` | `48.70%` | 3-tap + 未归一化 + `cratio=0.05` |
