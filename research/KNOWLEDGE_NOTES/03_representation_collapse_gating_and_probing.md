# 知识精讲 03：表征坍缩（VICReg）、零初始化自适应门控、因果探针与无验证器 Best-of-K 推理

> 对应核心代码：[dinov3_teacher_port.py](file:///d:/vla-repr-main/openwam/model/video_backbone/dinov3_teacher_port.py)、[dino_group_loss.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/dino_group_loss.py)、[vjepa_group.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/vjepa_group.py)、[repr_gate.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/repr_gate.py)、[aux_probe.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/aux_probe.py)、[aux_verifier.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/aux_verifier.py)。

---

## 1. 为什么 DINOv3 原版直接蒸馏会崩到 `48.7%`？—— Pre-Norm ViT 的 $O(30)$ 尺度与维度坍缩

在 OpenWAM 早期实验里，`dino` 辅助流的成功率只有 `48.7%`（而 `LV0` 深度为 `78.6%`、`B0` 视频为 `88.9%`），并且日志里出现 `cratio = 0.05`（严重表征坍缩）。这背后有两个深刻的数学原因：

### 1.1 Pre-Norm ViT 残差流的「$O(30)$ 尺度爆炸 + 各向异性」
现代 ViT（DINOv3、V-JEPA 2.1）采用 **Pre-LayerNorm** 结构：$x_{l+1} = x_l + f_l(\text{LN}(x_l))$。
因为残差主干上没有归一化，到了第 12～24 层，特征向量的幅值会累积到 **$O(30)$**（而普通单位方差特征是 $O(1)$），并且所有 patch token 共享一个极强的公共均值方向（anisotropy）。
我们在审计仓库里官方的 [vjepa21.py](file:///d:/vla-repr-main/openwam/model/video_backbone/encoder/vjepa21.py#L98-L105) 时发现，V-JEPA 2.1 编码器自己就显式做了一层 per-token `LayerNorm` 才把 $O(30)$ 特征压回 $O(1)$！

如果直接拿未归一化的 DINOv3 目标 $Y^*$ 做 `cos + LN-MSE` 蒸馏，学生头只需要把 480 个槽位全部输出成同一个常数均值方向 $\bar{y}$，余弦相似度就已经接近 `0.95`——**空间信息完全丢失，却能骗过损失函数！**

### 1.2 VICReg 方差-协方差防坍缩正则（[dino_group_loss.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/dino_group_loss.py)）
为了彻底杜绝「常数坍缩」与「维度坍缩」，我们在对教师目标做逐 token `LayerNorm`（`normalize_targets=true`）的基础上，把 **VICReg（Variance-Invariance-Covariance Regularization）** 推广到**全部 4 个读取层**（`regularize_all_layers=true`，原版只加在最后一层，导致前 3 层照样坍缩）：

1. **方差项（Variance Hinge）**：强迫每个特征维度 $j \in \{1,\dots,D\}$ 在 batch×slots 上的标准差 $\sigma_j$ 至少达到目标阈值 $\gamma = 1.0$：
   $$\mathcal{L}_{\text{var}}(Z) = \frac{1}{D}\sum_{j=1}^{D} \max\big(0,\ \gamma - \sqrt{\operatorname{Var}(Z_{:,j}) + \varepsilon}\big)$$
2. **协方差项（Covariance Decorrelation）**：惩罚不同维度间的非对角协方差，防止所有维度学成同一套线性相关特征：
   $$\mathcal{L}_{\text{cov}}(Z) = \frac{1}{D}\sum_{i \neq j} \big[\operatorname{Cov}(Z)\big]_{ij}^2$$
3. **在线健康监控指标**：每步自动上报 `pred_std_min`（最差维度标准差）和 `ln_collapse_ratio`（归一化后有效空间方差比），一旦 `pred_std_min < 0.05` 或 `ln_collapse_ratio < 0.15`，[stage1_watchdog.py](file:///d:/vla-repr-main/scripts/stage1_watchdog.py) 会自动触发 **Kill Criteria（退出码 2）** 止损！

---

## 2. 为什么不能把 480 个随机辅助 Token「硬塞」进 5B 预训练骨干？—— 零初始化自适应门控（`repr_gate.py`）

当你拿一个已经训好的 `B0` 权重（`88.9%`）或 Wan2.2-TI2V-5B 预训练权重，在第 0 步往 MoT 自注意力里突然拼进 480 个随机初始化的辅助 token 时：
- 在第 0 步，这 480 个 token 没有任何 3D/运动语义，但它们立刻参与了 30 层 Self-Attention 的 Softmax 分母，把原本属于首帧视频的注意力权重抢走一大块——**这就是「Step-0 预训练先验休克（Step-0 Trunk Shock）」！**

### 零初始化 `tanh` 门控的数学巧思（受 Flamingo / ControlNet 启发）
在 [repr_gate.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/repr_gate.py) 里，我们对辅助查询 token 乘以一个零初始化门控：
$$\tilde{Q}_{b,i} = \tanh\big(\alpha_{v(i)} + g_\phi(\bar{c}_b)_{v(i)}\big) \odot Q_{b,i}, \qquad \alpha^{(0)} = 0$$
其中 $v(i) \in \{\text{head}, \text{left}, \text{right}\}$ 是槽位所属视角，$\bar{c}_b$ 是当前指令文本语义池化向量。

**为什么一定要用 $\tanh(0) = 0$ 而不用 $\text{sigmoid}$ 或硬常数缩放？**
1. **第 0 步严格零休克**：$\tanh(0) = 0 \implies \tilde{Q}^{(0)} \equiv \mathbf{0}$，保证 B0 热启动第 0 步对主干动作预测的扰动降到最低；
2. **第 0 步满额单位梯度**：导数 $\left.\frac{d}{dx}\tanh(x)\right|_{x=0} = \operatorname{sech}^2(0) = \mathbf{1.0}$（不像 $\text{ReLU}(0)$ 或饱和 Sigmoid 会死梯度！），一旦辅助表征开始学出有效 3D/光流信号，门控参数 $\alpha$ 就能以最大效率自动平滑打开！
3. **支持 3 种模式对比**：`scalar`（全局 1 标量）、`per_view`（头/左腕/右腕 3 个独立门控）、`context_adaptive`（随任务语言指令自适应调节各视角门控）。

---

## 3. 如何判断 ActionDiT 到底「真用了」还是「无视了」辅助表征？—— 因果探针（`aux_probe.py`）

光看最终任务成功率（比如 `78.6%` vs `88.9%`）是黑盒的——你不知道模型是因为**没学好 3D**，还是**学好了 3D 但 ActionDiT 根本没去注意它**！

[aux_probe.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/aux_probe.py) 与 [probe_aux_reliance.py](file:///d:/vla-repr-main/scripts/probe_aux_reliance.py) 实现了两层**白盒因果诊断**：

1. **逐层注意力质量与 HeadLight 熵（Attention Mass & Entropy）**：
   - 统计每一层 ActionDiT 对 `[V_first, V_future, Aux, Action]` 四段 token 的注意力权重占比；
   - 计算跨注意力头的归一化香农熵 $H_{\text{norm}} \in [0, 1]$：熵低说明有少数「专职 3D/运动头」在精准读辅助特征；熵高且质量低说明注意力弥散、未真正对齐。
2. **推理期反事实因果干预（Counterfactual Intervention）**：
   在完全相同的观测与噪声种子下，推理时在线拦截辅助 token：
   - `zero`：把 480 个辅助 token 全部清零；
   - `shuffle`：随机打乱 480 个槽位的空间顺序（破坏空间对应关系，保留幅值分布）；
   - `view_zero`：仅清零头顶相机（320 槽）或仅清零腕部相机（80+80 槽）。
   然后按物理自由度分组计算动作偏移 RMSE（`left_xyz` / `left_rot` / `left_grip` / `right_xyz` / `right_rot` / `right_grip`）。**如果清零腕部 3D 槽位导致夹爪开合和末端精定位 RMSE 暴增，就构成了严格的因果证据！**

---

## 4. 无额外训练的测试期增强：内部一致性 Best-of-$K$ 筛选器（`aux_verifier.py`）

对应代码：[aux_verifier.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/aux_verifier.py) 与 [eval_best_of_k.py](file:///d:/vla-repr-main/scripts/eval_best_of_k.py)。

扩散策略在同一个观测下从 $K$ 个不同高斯噪声种子出发，会采出 $K$ 条候选动作轨迹（比如 $K=4$）。**不额外训练任何外部 Reward Model，如何挑出最靠谱的那一条？**
利用 `GeMo-WAM` 自带的 4 层内部读取头 `[14, 19, 24, 29]`，计算两个**零外部依赖的内部物理一致性分数**：
1. **跨层表示一致性（Cross-Layer Self-Consistency）**：高质量/高置信度的动作轨迹，其浅层到深层（14→19→24→29）读出的 3D 几何预测方向高度一致（相邻层余弦相似度高）；而「幻觉/犹疑」轨迹在各层间自相矛盾。
2. **运动学-光流一致性（Kinematic Coherence）**：把候选动作块预测的末端位移幅度 $\|\Delta p_{\text{eef}}\|$ 与同一次前向里光流头预测的视觉运动幅度 $\|\hat{u}_{\text{flow}}\|$ 做归一化比值校验——如果动作喊着「机械臂大步向右移动」但光流头预测「画面几乎静止」，立刻打低分淘汰！

---

## 5. 本仓库真实 PyTorch 机理对照实验实测数据（2026-12-03 云端 CPU 实跑，来源：[micro_exp_cpu_verified.json](../reports/micro_exp_cpu_verified.json)）

以下所有数字均由 [run_mechanism_micro_experiments.py](../../scripts/run_mechanism_micro_experiments.py) 在真实 PyTorch (`myge-wam-gate1-cpu`) 上实际前向/反向/AdamW 训练测得：

| 实验 | 对照项 | 实测核心指标 | 真实科研结论与新发现 |
|---|---|---|---|
| **M3：DINOv3 $O(30)$ 坍缩修复** | 原始未归一化 (`target_rms=26.53`) vs **P0 LayerNorm + 全层 VICReg (`target_rms=1.0`)** | `pred_std_min`: `0.4082` → **`0.8640`** (+2.1×)<br>`cos`: `0.7125` → **`0.8460`** (+13.35 pp) | 实证确认逐 token LayerNorm + 全层 VICReg 显著抑制前层坍缩并提升余弦对齐精度 |
| **M4：P07 1-Pass Aux-KV Prefill** | 10 步全骨干 vs **1 遍 Prefill + 10 步缓存 ActionDiT** | `max_abs_diff = 0.0`（**比特级严格等价！**）<br>CPU 实测 `106.16ms` → **`70.50ms` (1.51×)** | 即使在极轻量 mock 骨干下已实测提速 1.51× 且误差为绝对 `0.0`；换到 5B Wan2.2 骨干将逼近 **18× 骨干减负 / 22× 注意力加速** |
| **M1：零初始化门控 (`repr_gate`)** | `none` vs `per_view` ($\alpha_0 = 0$) | `step0_token_norm`: `0.929` → **`0.0`**<br>`mean_abs_gate`: `0.0` → **`0.0471`** (15步平滑开启)<br>**意外发现**：`step0_action_delta_l2` 仍为 `0.416` | **重要新发现！** 仅把输入 token 乘 `0` 无法完全消除 B0 热启动第 0 步扰动，因为 480 个零向量仍会在 Layer 0 的 AdaLN/偏置和 Softmax 分母里分流注意力权重！下一轮 (`WU-4`) 应升级为 **Softmax Logit 零初始化偏置门控** 才能实现数学上绝对的零扰动热启动！ |
| **M2：3D vs 1D RoPE** | mock 骨干（未调用 `rope_apply`） | 两者均为 `2.7821 → 2.4230`（诚实记录 mock 局限） | 上游 `_MockVideoBackbone` 未在 `pre_attn_at_layer` 里实际应用 `vstate.rope_freqs`；下一轮 (`WU-4`) 将接入真实 Wan `rope_apply` 做纯净对比实验 |

