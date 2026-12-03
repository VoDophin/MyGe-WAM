# 知识精讲 01：World-Action Model (WAM)、Flow Matching 与 Mixture-of-Transformers (MoT) 架构

> 本系列教程专为 `MyGe-WAM` 项目定制，把代码库中真正用到的核心算法、数学原理与工程细节讲透，每一节都直接对应到仓库里的真实代码文件。

---

## 1. 什么是 World-Action Model (WAM)？它和传统 VLA 有何本质区别？

传统 **VLA（Vision-Language-Action）**（如 OpenVLA、RT-2、$\pi_0$）直接学习映射：
$$(\text{当前观测 } o_t,\ \text{指令 } \ell,\ \text{本体状态 } s_t) \longrightarrow \text{动作序列 } a_{t:t+H}$$
它的短板在于：模型只看当前静态图，没有被强迫去理解「动作执行后物理世界会发生什么变化」（碰撞、遮挡、重力、物体滑动、夹爪接触形变）。

**World-Action Model (WAM)**（如 OpenWAM、Fast-WAM、DreamZero）则建立在**大规模预训练视频扩散大模型（如 Wan2.2-TI2V-5B）**之上，让一个联合骨干同时预测**未来世界演化**和**机器人动作**：
$$p_\theta(V_{t+1:t+T},\ A_{t:t+H} \mid V_t,\ \ell,\ s_t)$$

本项目 `MyGe-WAM` 回答的核心科学问题就是：
> **「未来世界表示」到底该预测什么？** 像素视频 (`B0`)？3D 几何 (`DA3 / LV0`)？多步 2D 光流 (`CoTracker3 / flow`)？语义特征 (`DINOv3 / dino`)？隐式自监督视频潜变量 (`V-JEPA 2.1`)？还是我们设计的几何+运动统一流 (**`GeMo-WAM`**)？

---

## 2. Flow Matching（流匹配 / Rectified Flow）的核心直觉与公式

本仓库里，**视频流**和**动作流**都用 **Flow Matching（流匹配）** 训练与推理，而不是老式 DDPM 的离散高斯马尔可夫链。对应代码见 [base.py](file:///d:/vla-repr-main/openwam/model/architectures/base.py#L1372-L1407)。

### 2.1 训练阶段：直线插值 + 预测速度场
给定真实样本 $x_0$（未来视频潜变量或真实动作块 $A \in \mathbb{R}^{H \times D_a}$）和标准高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$，随机采样噪声比例 $\sigma \in [0, 1]$，构造直线插值状态：
$$x_\sigma = (1 - \sigma)\,x_0 + \sigma\,\epsilon$$
它沿 $\sigma$ 方向的真实速度场（Velocity）是一个极其简单的常数向量：
$$v^* = \frac{dx_\sigma}{d\sigma} = \epsilon - x_0$$
神经网络 $v_\theta(x_\sigma, \sigma, c)$ 只需要用均方误差拟合这个速度场：
$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{\sigma, x_0, \epsilon}\Big[ w(\sigma)\,\big\| v_\theta(x_\sigma, \sigma, c) - (\epsilon - x_0) \big\|_2^2 \Big]$$
在代码里就是 `base.py:1375-1376`：
```python
inputs["latents"] = (1 - sigma_bc) * inputs["input_latents"] + sigma_bc * video_noise
video_target = video_noise - inputs["input_latents"]
```
注意 **TI2V 首帧条件（First-Frame Conditioning）**：第 0 帧是已知观测图像，**不能加噪**，所以 `base.py:1379` 会立刻把第 0 帧覆盖回干净潜变量 `first_frame_latents`，并在计算视频损失时跳过第 0 帧（`n_skip = max(num_clean_prefix, 1)`）。

### 2.2 推理阶段：欧拉 ODE 积分
推理时从纯噪声 $x_1 \sim \mathcal{N}(0, I)$ 出发，沿时间表 $\sigma_0 = 1 > \sigma_1 > \dots > \sigma_K = 0$（通常只需 $K=10$ 步！），每步做一次欧拉更新：
$$x_{\sigma_{i+1}} = x_{\sigma_i} + (\sigma_{i+1} - \sigma_i)\,v_\theta(x_{\sigma_i}, \sigma_i, c)$$
因为 $\sigma_{i+1} - \sigma_i < 0$，减去速度场就把纯噪声一步步「拉回」干净动作轨迹 $x_0$。
这就是为什么我们特别关注 **推理期时间表（`shift`）** 与 **步间辅助噪声模式（`inference_noise_mode`）**：ODE 积分对第 0 步（$\sigma=1.0$）的方向极其敏感；如果 `inference_noise_mode="step"` 在 10 步里每步给辅助 query 重新抽一份全新高斯噪声，相当于每一步都在人为抖动 ODE 向量场，直接把动作轨迹吹歪！

---

## 3. 双系统 Mixture-of-Transformers (MoT) 是怎么拼接视频与动作的？

对应代码：[joint_self_attn.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/joint_self_attn.py) 和 [mot_driver.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/mot_driver.py)。

视频骨干（Wan2.2-5B，`dim=3072`）与动作骨干（ActionDiT，`dim` 较小）拥有**各自独立的权重**（QKV 投影、AdaLN 调制、FFN、交叉注意力），但在每一层 $l \in \{0,\dots,29\}$ 共享**相同的注意力头数与每头维度**（`num_heads`, `head_dim=128`）：

1. **各自前处理（`pre_attn_at_layer`）**：
   - 视频/辅助流算出 $(Q_v, K_v, V_v)$（含 3D RoPE）；
   - 动作流算出 $(Q_a, K_a, V_a)$。
2. **序列维拼接做一次联合自注意力（`_mixed_attention`）**：
   $$Q_{\text{cat}} = [Q_v;\ Q_a],\quad K_{\text{cat}} = [K_v;\ K_a],\quad V_{\text{cat}} = [V_v;\ V_a]$$
   $$\text{Out} = \text{SDPA}(Q_{\text{cat}}, K_{\text{cat}}, V_{\text{cat}}, \text{mask})$$
3. **拆回各自后处理（`post_attn_at_layer`）**：
   分别走各自独立的残差连接、文本/本体 Cross-Attention 与 FFN。

**为什么 MoT 比直接把动作拼进单个 Transformer 更好？**
因为视频潜变量和机器人关节角分布截然不同；MoT 允许各自保有独立的 FFN 与归一化参数（保护 Wan2.2-5B 的预训练视觉权重不被动作梯度冲坏），同时在每层 Self-Attention 里实现细粒度跨模态信息交换。

---

## 4. 跨模态注意力掩码与两大提速核心：1-Frame FastInfer 与 P07 精确 Aux-KV Prefill

对应代码：[mask_modes.py](file:///d:/vla-repr-main/openwam/model/architectures/utils/mask_modes.py#L175-L280)。

当加入 480 个辅助空间查询 token（`Aux`）后，序列顺序为 `[V_first (120) | V_future (960 或 0) | Aux (480) | Action (32)]`，注意力可见性矩阵如下：

| Query \ Key | `V_first` (120) | `V_future` (960) | `Aux` (480) | `Action` (32) |
|---|:---:|:---:|:---:|:---:|
| **`V_first`** | ✅ | ❌ | ❌ | ❌ |
| **`V_future`** | ✅ | ✅ (视频规则) | ✅ (`lv1` 联训) | ❌ |
| **`Aux`** | ✅ | ❌ | ✅ | `aux_sees_action` (`True`/`False`) |
| **`Action`** | ✅ | ❌ | ✅ | ✅ |

仔细看这张表，你会立刻明白两个**数学上严格无损**的推理加速定理：

### 定理 1：为什么 `lv1` 联训模型在推理时可以直接丢掉 8 帧未来视频（3.10× 注意力提速）？
看 `Aux` 和 `Action` 两行的 `V_future` 列——**全是 ❌！**
也就是说，即使训练时开了 $\lambda_{\text{video}} = 1.0$（保留了 960 个未来视频 token 来保住 Wan2.2 预训练动态先验），`Aux` 和 `Action` 在前向传播时**一个像素也没看过 `V_future`**！
因此，推理阶段（`eval()`）把序列从 `1112`（B0 9帧）直接截断为 `120 + 480 + 32 = 632`（`GeMo_FastInfer_1frame`），对 Action 输出而言**注意力计算数学上 100% 等价**，而每层注意力复杂度直接降低：
$$\frac{1112^2}{632^2} \approx \mathbf{3.10\times}$$

### 定理 2（P07 核心创新）：为什么设 `aux_sees_action=False` 可以再提速到 18× 骨干减负 / 22× 注意力加速？
在原版代码里，`Aux -> Action` 是硬编码为 ✅ 的，这带来两个隐患：
1. **训练-推理动作泄露错位**：训练时 $\sigma_a$ 经常很小，动作几乎是干净真值，`Aux` 可以靠偷看动作来“作弊”预测未来 3D/光流；但推理第 0 步动作是纯高斯噪声，`Aux` 读到一堆噪声直接输出错乱的 3D 特征。
2. **10 步重复计算 5B 骨干**：因为 `Aux` 每步都依赖变化的 `Action`，5B Wan 骨干必须每步重跑 10 遍！

把 `aux_sees_action` 设为 `False` 后，整个计算图变成严格有向无环图（DAG）：
$$V_{\text{first}} \longrightarrow \text{Aux}_{480} \longrightarrow \text{Action}_{32}$$
在推理时（1 帧条件 + 固定/关闭辅助噪声），`[V_first | Aux]` 的 30 层 $(K_l, V_l)$ 与动作噪声完全无关！因此：
- **第 0 步（Prefill）**：只跑 **1 遍** 5B Wan 骨干（600 tokens），缓存 30 层 $(K_l, V_l)$（见 [mot_driver.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/mot_driver.py) `prefill_video_aux_kv`）。
- **第 1～10 步（Action Denoising）**：**完全跳过 5B Wan 骨干**，只跑 32 个 token 的轻量 ActionDiT 去查缓存的 600-token KV（`run_action_with_cached_kv`）。

单 chunk（10 步去噪）计算量对比：
- **B0（9帧 × 10步）**：5B 骨干处理 `10,800` tokens，单层总注意力对 `12,365,440`；
- **GeMo + P07 Aux-KV Prefill**：5B 骨干只处理 **`600` tokens（降 18.0×）**，单层总注意力对 `600² + 10×32×632 = 562,240`（**降 22.0×**），且数值上与 10 步全跑**严格等价（误差 $< 10^{-5}$）**！
