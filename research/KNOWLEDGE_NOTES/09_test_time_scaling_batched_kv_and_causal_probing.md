# 知识精讲 09：测试期扩展（P07 批处理 Best-of-K 72× 提速）、因果注意力探针与 Step-0 梯度标定

> 对应核心代码：[aux_verifier.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/aux_verifier.py)、[mot_driver.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/mot_driver.py)、[aux_probe.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/aux_probe.py)、[calibrate_aux_loss_scale.py](file:///d:/vla-repr-main/scripts/calibrate_aux_loss_scale.py)。

---

## 1. 为什么传统 World-Action Model 根本用不起 Best-of-$K$ 测试期扩展？我们的 P07 如何做到 72× 减负？

2025–2026 年的 VLA/WAM 推理研究（CoVer-VLA、MG-Select、SDN）证明：对同一帧观测，用不同噪声种子采 $K=4$ 或 $K=8$ 条候选动作轨迹再择优，往往能白捡 **+3%～+8%** 成功率。

但对传统 `B0`（Wan2.2-5B 9 帧视频+动作联生）而言，Best-of-4 是一场延迟灾难：
$$4 \text{ 候选} \times 10 \text{ 步去噪} \times 1080 \text{ 视频 token} = \mathbf{43,200} \text{ 次 5B 骨干 token 前向 / chunk！}$$

### P07 批处理 Best-of-$K$（零拷贝 KV 广播）的数学魔法
在我们的因果架构（`aux_sees_action=False` + 1-frame FastInfer + 固定辅助噪声）下，`[V_0 | Aux]` 的 30 层 $(K_l, V_l)$ 与动作采样种子**完全无关**！
因此（见 [mot_driver.py:614-620](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/mot_driver.py#L614-L620) 与 [joint_self_attn.py:1185-1198](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/joint_self_attn.py#L1185-L1198)）：
1. **单次 Prefill**：对单帧观测（`B = 1`）只跑 **1 遍** 5B Wan2.2 骨干（`600` tokens），缓存 30 层 `(K_l, V_l)`，并免费拿到 4 层 GeMo 读出预测；
2. **零拷贝广播并行去噪**：调用 `k_v.expand(K, -1, -1)`（**零额外显存拷贝！**），在 **同一个 Batch=`K` 前向** 里把全部 $K$ 条动作候选轨迹同时跑完 10 步轻量 ActionDiT 去噪！
3. **无验证器择优（Medoid 共识 + 运动学光流一致性）**：
   - 运动学一致性（`score_kinematic_coherence_pure`）：对比每条候选动作的末端位移幅度与 GeMo 预填充光流幅度；
   - 共识 Medoid 得分（`score_action_medoid_consistency_pure`）：$\exp(-d_i / \text{median}(d))$，自动踢掉远离扩散分布主峰的偶发幻觉离群轨迹！

算力对比（Best-of-4，10 步去噪）：
- **传统 `B0` Best-of-4**：`43,200` 5B-trunk tokens；
- **GeMo 串行 Best-of-4**：`24,000` 5B-trunk tokens (`1.8×`)；
- **GeMo + P07 批处理 KV-Prefill Best-of-4**：**`600` 5B-trunk tokens（直降 `72.0×`！）**，且与串行跑 4 遍数值**严格等价（`max_abs_diff < 1e-5`）**！

---

## 2. 因果注意力探针（`AuxAttentionRecorder`）在 P07 KV-Prefill 下的兼容性原理

原版 [aux_probe.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/aux_probe.py) 通过临时包装 `DualSystemMoTDriver._mixed_attention(q_cat, k_cat, v_cat, attn_mask)` 来拦截并计算 `Action` 对 `[V_first, V_future, Aux, Action]` 的注意力质量。
- 在标准 MoT 下，`q_cat` 长度是 `s_video + s_aux + s_action`（方阵）；
- 在 P07 KV-Prefill 下，`q_cat` 只有 `s_action`（32），而 `k_cat` 长度是 `prefix + s_video + s_aux + s_action`（矩形矩阵！）。

我们在 `WU-6` 中扩展了 `AuxAttentionRecorder`，使其同时支持方阵 MoT 与矩形 P07 KV-Prefill，并在 **EXP-012** 中实测两者每层记录到的 `action_to_aux` 注意力质量误差严格 `< 1e-5`！

---

## 3. Step-0 梯度范数标定的隐蔽工程陷阱与精确解法（`calibrate_aux_loss_scale.py`）

为了公平比较 5 路辅助表征（DA3 / Flow / DINO / GeMo / V-JEPA），我们需要在第 0 步分别测出：
$$g_{\text{act}} = \|\nabla_{\theta_{\text{trunk}}} \mathcal{L}_{\text{action}}\|_2, \qquad g_{\text{aux}} = \|\nabla_{\theta_{\text{trunk}}} (\lambda_{\text{aux}}\mathcal{L}_{\text{aux}})\|_2$$

**为什么不能直接设 `lambda_action = 0` 来测 `g_aux`？**
因为 `base.py:1455` 在 `lambda_action == 0` 时会传入 `noisy_actions = None`，而 `joint_self_attn.py:901` 遇到 `noisy_actions is None` 会直接走纯视频分支、**跳过整个 MoT 联合循环与辅助流读出**，导致崩溃！

**精确零近似解法（同种子梯度差分法）**：
1. 固定本 batch 随机种子 `seed_b`，跑 `lambda_action = 1.0, lambda_aux = 0.0` 得到精确梯度向量 $\mathbf{g}_{\text{act}}$；
2. 复位**完全相同的 `seed_b`**，跑 `lambda_action = 1.0, lambda_aux = λ` 得到联合梯度向量 $\mathbf{g}_{\text{joint}}$；
3. 利用微分的线性性质，逐参数精确相减：
   $$\mathbf{g}_{\text{aux}} = \mathbf{g}_{\text{joint}} - \mathbf{g}_{\text{act}} \equiv \nabla_{\theta_{\text{trunk}}}(\lambda_{\text{aux}}\mathcal{L}_{\text{aux}})$$
既完整保留了真实的 MoT 跨模态前向计算图，又在数学上精确到机器浮点精度，同时覆盖全部 5 路辅助流！
