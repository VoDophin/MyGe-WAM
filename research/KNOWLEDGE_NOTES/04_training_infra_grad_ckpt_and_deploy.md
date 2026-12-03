# 知识精讲 04：大规模训练工程、梯度检查点防状态污染、Flamingo-MoT 零休克热启动与部署引擎

> 对应核心代码：[mot_driver.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/mot_driver.py)、[base.py](file:///d:/vla-repr-main/openwam/model/architectures/base.py)、[ckpt_model_loader.py](file:///d:/vla-repr-main/openwam/train/utils/ckpt_model_loader.py)、[server.py](file:///d:/vla-repr-main/openwam/deploy/server.py)、[engine.py](file:///d:/vla-repr-main/openwam/deploy/engine.py)、[dit_cache.py](file:///d:/vla-repr-main/openwam/deploy/optimizations/dit_cache.py)。

---

## 1. 为什么训练 5B 视频-动作模型必须理解 Activation Checkpointing（梯度检查点）及其隐蔽 Bug？

### 1.1 显存账本：为什么 80GB H100 也会 OOM？
在 30 层 Wan2.2-5B + ActionDiT 上，每层有 `dim=3072`、序列长度 `L=1592`（`lv1` 9帧+480 辅助槽位），如果普通训练保留全部 30 层的中间激活张量（Q/K/V、Softmax、MLP 隐层），单 batch 显存轻松超过 60–90 GB。
**Activation Checkpointing（重计算）** 的核心思想是「用时间换空间」：
- **前向传播（Forward）**：只保存每一层入口的 `(vstate.hidden_states, astate.x_action)`，**丢弃**层内所有中间张量；
- **反向传播（Backward）**：当梯度反传到第 $l$ 层时，临时用第 $l$ 层入口输入**重跑一遍前向**再算梯度。

### 1.2 本项目 MoT 架构里的「浅拷贝与状态截断」隐蔽陷阱（[mot_driver.py:254-320](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/mot_driver.py#L254-L320)）
在双系统 MoT 中，`vstate` 是一个可变容器对象（dataclass），里面除了 `hidden_states` 外，还有 `rope_freqs` 和 `time_mod`。
辅助流在进入 30 层循环前，把 `vstate.rope_freqs` 和 `vstate.time_mod` 从 `120`（视频）扩展到 `600`（`120 视频 + 480 辅助`）；**出循环后，`extract_depth_group_tokens` 会把它们原地截断回 `120`！**
如果 `torch.utils.checkpoint` 闭包直接捕获外层 `vstate` 对象引用，那么**反向传播重算第 $l$ 层时，看到的是已经截断成 `120` 的 `rope_freqs` 和 `time_mod`，与 `600` 长的 `hidden_states` 立刻相撞崩溃**（`size of tensor a (600) must match tensor b (120)`）！

**正确解法（`mot_driver.py:294-306`）**：
1. 在进入 `_step_checkpointed` 时，**按值捕获**当层的 `captured_freqs = vstate.rope_freqs` 和 `captured_time_mod = vstate.time_mod`；
2. 闭包内部用 `copy.copy(vstate)` 创建浅拷贝，绝不原地修改外层容器；
3. 新增可学习标量参数（例如我们的 **Flamingo-MoT 层门控 `action_aux_gate_alpha[layer_id]`**）必须作为**显式 Tensor 参数**传进 `torch.utils.checkpoint.checkpoint(_run, vx0, ax0, action_aux_gate_alpha, use_reentrant=False)`，才能保证梯度 100% 穿透重计算图！

---

## 2. 为什么「仅把输入辅助 Token 乘 0」挡不住 B0 热启动休克？—— Flamingo-MoT 精确零休克残差门控

在 `WU-3` 的真实 PyTorch 实验 **EXP-001** 中，我们把 `B0` 权重加载进 `depth_group` 后，即使通过 `repr_gate` 把第 0 步辅助输入范数压到 `0.000000`，第 0 步动作预测相对 `B0` 依然产生了 **`delta_l2 = 0.4156`** 的剧烈偏移！

### 2.1 数学根因：Softmax 分母稀释（Softmax Denominator Dilution）
在联合 Self-Attention 中，动作查询 $Q_a$ 同时看 $[V_0 \mid \text{Aux} \mid A]$：
$$\operatorname{Softmax}\!\Big(\frac{Q_a [K_{V_0}, K_{\text{aux}}, K_a]^\top}{\sqrt{d}}\Big)$$
即使辅助输入 token $Q_{\text{aux}}^{\text{in}} = \mathbf{0}$：
1. 经过 Layer 0 的 `AdaLN` 和线性投影偏置 `b_k`，产生的 $K_{\text{aux}} = W_k \cdot \text{AdaLN}(\mathbf{0}) + b_k \neq \mathbf{0}$；
2. 就算 $K_{\text{aux}} = \mathbf{0}$，指数函数 $\exp(0) = \mathbf{1}$！480 个辅助槽位立刻往 ActionDiT 的 Softmax 分母里硬塞进了 **480 个 `+1` 项**，直接把 Action 原先给首帧视频 $V_0$（120 tokens）的注意力权重砍掉大半！

### 2.2 精确解法：Flamingo-MoT 双分支残差门控（`action_aux_residual_gate=True`）
我们在 [mot_driver.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/mot_driver.py) 中把 ActionDiT 的注意力精确拆为两个正交分支：
$$\text{Attn}_a^{(l)} = \underbrace{\operatorname{SDPA}\!\big(Q_a,\ [K_{V_0}, K_a],\ [V_{V_0}, V_a]\big)}_{\text{纯净 } B_0 \text{ 分支（分母零稀释！）}} \;+\; \tanh(\beta_l)\cdot \underbrace{\operatorname{SDPA}\!\big(Q_a,\ K_{\text{aux}},\ V_{\text{aux}}\big)}_{\text{辅助物理表征残差分支}}, \qquad \beta_l^{(0)} = 0$$
它同时满足两条黄金性质：
1. **第 0 步严格数学等价（零休克）**：$\beta_l = 0 \implies \tanh(0) = 0$，且 `K_aux` 完全不进入 $B_0$ 分支的 Softmax 分母 $\implies$ **`step0_action_delta_l2 == 0.000000`**！
2. **第 0 步满额单位梯度（零梯度消失）**：$\frac{\partial \text{Attn}_a^{(l)}}{\partial \beta_l}\big|_{\beta_l=0} = \operatorname{sech}^2(0)\cdot \text{Attn}_{a,\text{aux}} = \mathbf{1.0}\cdot \text{Attn}_{a,\text{aux}}$，无需任何启发式退火就能从第 0 步平滑打开！
3. **热启动加载安全守卫（[ckpt_model_loader.py](file:///d:/vla-repr-main/openwam/train/utils/ckpt_model_loader.py)）**：`finetune_ckpt_path` 从 `B0` 热启动时自动放行新增的 aux 参数（`allow_missing_aux_stream=True`），但部署路径 [model_loader.py](file:///d:/vla-repr-main/openwam/deploy/model_loader.py) 永远锁死 `strict=True`，杜绝部署静默漏权。

---

## 3. 实时机器人部署引擎：WebSocket 协议、`DiTVelocityCache` 与 P07 自动 KV-Prefill

对应代码：[server.py](file:///d:/vla-repr-main/openwam/deploy/server.py)、[engine.py](file:///d:/vla-repr-main/openwam/deploy/engine.py)、[dit_cache.py](file:///d:/vla-repr-main/openwam/deploy/optimizations/dit_cache.py)。

### 3.1 为什么评测客户端和策略模型要隔着 WebSocket 分进程？
RoboTwin（Sapien / ManiSkill）与 LIBERO-Plus（MuJoCo 3.3.2）各有严格且互相冲突的 Python/渲染依赖。OpenWAM 采用**瘦客户端 + 胖服务端**解耦设计：
- **客户端**只负责发送每路相机的无损 PNG base64 + 原始文本指令 + 本体状态；
- **服务端 (`PolicyServer`)** 依据 checkpoint 自带的 `config.yaml` 与 `normalization_stats.npy` 完成多视角 L-Canvas 拼图、动作反归一化与二值夹爪投影，并在 `PING → PONG` 握手里把训练期 `repr_contract` 广播给客户端做强校验，彻底杜绝「训练和评测视角/动作空间不一致」的静默掉点。

### 3.2 两大部署期推理加速机制对比
| 机制 | 工作原理 | 是否有近似误差 | 加速潜力 |
|---|---|---|---|
| **`DiTVelocityCache`** ([dit_cache.py](file:///d:/vla-repr-main/openwam/deploy/optimizations/dit_cache.py)) | 比较相邻两步去噪速度场的余弦相似度（视频和动作需**同时** $\ge 0.99$），满足则跳过 DiT 前向复用旧速度场（最多连跳 3 步） | 有轻微近似误差（依赖阈值 `0.99`） | ~1.5×–2.5× |
| **P07 `Aux-KV Prefill`** ([base.py](file:///d:/vla-repr-main/openwam/model/architectures/base.py#L1907-L1955) `generate(..., use_aux_kv_prefill=True)`) | 当 `aux_sees_action=False` 且 `decode_video=False` 时，在去噪循环前只跑 **1 遍** 5B Wan 骨干缓存 30 层 `[V_0 | Aux]` 的 K/V，10 步循环内只跑 32-token ActionDiT | **绝对零误差（`max_abs_diff = 0.0`）** | **5B 骨干减负 18.0× / 总注意力 22.0×** |

### 3.3 我们审计抓出的真实多卡/部署隐蔽 Bug 清单（引以为戒）
1. **`base.py:639` `set_dtype_device` 遗漏新 aux stream**：原代码只搬移 `depth/flow/dino`，漏掉 `gemo/vjepa` 会导致 DeepSpeed 多卡第 0 步 CPU/GPU 混算崩溃（已在 `W7-3` 修复并加单测）。
2. **`joint_self_attn.py` 辅助流 `torch.compile` 刷屏**：部署默认 `compile.enabled=true`，辅助流因需逐层收集 readout 无法走 compile，旧代码每步打一次 warning（每条轨迹刷屏 500 次！已在 `W11-4` 修复为启动跳过一次）。
3. **YAML 1.1 布尔陷阱**：未加引号的 `inference_noise_mode: off` 会被 PyYAML 解析成 `False`（已在 `flow_group.yaml` 与 `patch_ckpt_inference_noise.py` 中强制加引号 `"off"` 并在门禁校验）。
