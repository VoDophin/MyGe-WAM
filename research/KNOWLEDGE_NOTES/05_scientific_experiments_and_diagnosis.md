# 知识精讲 05：机器人策略的严谨实验设计、配对统计检验与训练期实时诊断

> 对应核心代码：[analyze_robotwin_repr.py](file:///d:/vla-repr-main/scripts/analyze_robotwin_repr.py)、[analyze_libero_plus_repr.py](file:///d:/vla-repr-main/scripts/analyze_libero_plus_repr.py)、[calibrate_aux_loss_scale.py](file:///d:/vla-repr-main/scripts/calibrate_aux_loss_scale.py)、[stage1_watchdog.py](file:///d:/vla-repr-main/scripts/stage1_watchdog.py)、[harvest_robotwin_results.py](file:///d:/vla-repr-main/scripts/harvest_robotwin_results.py)。

---

## 1. 为什么直接比较「`88.9%` vs `78.6%` vs `73.5%`」是不严谨的？—— 消除四大混杂因子

很多机器人论文/实验在对比不同世界表征时容易落入「多变量混杂（Confounding）」陷阱。在本项目早期基线中，我们排查出 4 个必须先锁死的混杂变量：

1. **训练步数与数据配方不一致**：`B0` 30k 步、`LV0` 20k 步、`flow` 60k 步（需核实 `clean_50` vs `both`）、`dino` 20k 步中断。任何跨表征横向对比必须锁死 **相同步数（30k）+ 相同数据配方（`both`）+ 相同全局 Batch Size（64）+ 相同种子**。
2. **原始损失量纲不一致（Gradient-Norm Confound）**：
   - DA3 蒸馏损失是 `cos + LN-MSE`，量级 $O(2.0)$；
   - CoTracker3 光流 EPE 损失量级 $O(0.3)$；
   - 就算大家都设 `lambda_aux = 0.1`，实际注入共享 5B 骨干的梯度范数 $\|\nabla_{\text{trunk}} (\lambda_{\text{aux}}\mathcal{L}_{\text{aux}})\|$ 可能相差 **5–10 倍**！
   - **解法（[calibrate_aux_loss_scale.py](file:///d:/vla-repr-main/scripts/calibrate_aux_loss_scale.py)）**：在第 0 步分别测出动作梯度范数 $g_a = \|\nabla_{\text{trunk}} \mathcal{L}_{\text{action}}\|$ 与辅助梯度范数 $g_{\text{aux}}$，反解出标定系数：
     $$s_{\text{cal}} = \frac{\rho_{\text{target}} \cdot g_a}{g_{\text{aux}}}$$
     把每路表征在第 0 步对主干的梯度压力严格标定到统一比例（如 $\rho_{\text{target}} = 0.25$）！
3. **推理噪声模式混杂**：`LV0`/`dino` 默认 `inference_noise_mode="step"`（每步重抽噪声抖动 ODE），而 `flow` 用 `"off"`。Stage 0 `E0.2` 通过 [patch_ckpt_inference_noise.py](file:///d:/vla-repr-main/scripts/patch_ckpt_inference_noise.py) 做**零重训**三模式扫评（`step` / `fixed` / `off`）先剥离此误差。
4. **缺少 `A0`（纯动作基线）与 `LV1`（视频+辅助联训）对照**：没有 `A0`（`lambda_video=0, lambda_aux=0`）就分不清辅助流到底带来了**正增益**还是在**扯后腿**；没有 `LV1` 就分不清掉点是因为「辅助表征本身不行」，还是因为「丢掉 Wan2.2 预训练视频流损失了动态先验」。

---

## 2. 如何判断 +2.5% 提升是真本事还是随机运气？—— 精确配对 McNemar 检验与 Wilson 置信区间

在 RoboTwin 2.0 上，每个任务测 100 个固定随机种子（`seed 0..99`）。因为两个策略（比如 `GeMo-WAM` 与 `B0`）在**完全相同的 `(task, seed)` 初始物体布局**上评测，样本是**严格配对（Paired）**的，绝不能用低检验功效的独立样本 $t$ 检验！

### 2.1 精确配对 McNemar 检验（[analyze_robotwin_repr.py](file:///d:/vla-repr-main/scripts/analyze_robotwin_repr.py)）
只统计两个模型**结果不一致**的配对数：
- $n_{01}$：`B0` 失败、新模型成功的 `(task, seed)` 对数；
- $n_{10}$：`B0` 成功、新模型失败的 `(task, seed)` 对数。

在零假设 $H_0$（两模型实力相同）下，$n_{01} \mid (n_{01}+n_{10}) \sim \operatorname{Binomial}(n_{01}+n_{10},\ 0.5)$，双尾精确 $p$ 值为：
$$p = 2 \sum_{k=0}^{\min(n_{01}, n_{10})} \binom{n}{k} 0.5^n, \qquad n = n_{01} + n_{10}$$
当 $p < 0.05$（`$^\star$`）或 $p < 0.01$（`$^{\star\star}$`）时，才能宣布统计显著胜出。

### 2.2 Wilson 95% 置信区间（比正态近似更稳健）
当成功率接近 90%–100%（如简单任务 98/100）时，传统 $\hat{p} \pm 1.96\sqrt{\hat{p}(1-\hat{p})/n}$ 会算出超过 `100%` 的荒谬区间；**Wilson 区间**严格保证落在 $[0, 1]$ 内且小样本覆盖率精确。

### 2.3 OOD 保留率（OOD Retention Ratio）
除了看干净环境（`demo_clean`）成功率，世界表征真正的试金石是**外观/光照/桌面材质剧变（`demo_randomized`）下的抗退化能力**：
$$\text{OOD Retention} = \frac{\text{SR}_{\text{randomized}}}{\text{SR}_{\text{clean}}}$$
同时我们在 [analyze_libero_plus_repr.py](file:///d:/vla-repr-main/scripts/analyze_libero_plus_repr.py) 中把 LIBERO-Plus 的 7 类扰动显式拆解为 **几何扰动均值**（Objects Layout / Camera Viewpoints / Robot Initial States）与 **外观扰动均值**（Light Conditions / Background Textures / Sensor Noise），直接验证核心假设。

---

## 3. GPU 训练期 2k/5k 步自动熔断守卫（Kill Criteria Watchdog）

对应代码：[stage1_watchdog.py](file:///d:/vla-repr-main/scripts/stage1_watchdog.py)。

8×H100 跑满 30k 步成本高昂，绝不能等训完 30 小时才发现模型第 1000 步就坍缩或梯度没接通！Watchdog 自动解析训练日志（JSONL），按明确红线返回 `GO (0)` / `WARN (1)` / `KILL (2)`：
1. **数值发散**：任意损失出现 `NaN` / `Inf` → 立刻 `KILL`；
2. **DINO / V-JEPA 坍缩**：步数 $\ge 2000$ 且 `pred_std_min < 0.05` 或 `ln_collapse_ratio < 0.15` → 立刻 `KILL`；
3. **光流头未生效 / 退化为零预测**：步数 $\ge 2000$ 且 `flow_epe >= 0.98 * flow_zero_baseline`（连全零预测都打不过！）→ 立刻 `KILL`；
4. **动作主任务恶化**：步数 $\ge 5000$ 且 `loss_action` 高于对照基线 `> 25%` → 发出 `WARN` / 触发 `KILL` 止损排查。
