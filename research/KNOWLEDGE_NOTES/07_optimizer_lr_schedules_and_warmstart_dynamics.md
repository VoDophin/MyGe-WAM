# 知识精讲 07：优化器分组、差分学习率、零权重衰减门控与 B0 热启动动力学

> 对应核心代码：[optimizer_groups.py](file:///d:/vla-repr-main/openwam/train/utils/optimizer_groups.py)、[openwam_trainer.py](file:///d:/vla-repr-main/openwam/train/openwam_trainer.py)、[video_prior_schedule.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/video_prior_schedule.py)、[aux_selfcheck.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/aux_selfcheck.py)。

---

## 1. 为什么给 5B 预训练模型加新辅助头时，「单一学习率 + 统一权重衰减」是隐蔽杀手？

当你从已经收敛到 `88.9%` 的 **`B0` checkpoint 热启动**（`finetune_ckpt_path`）接入新的 `GeMo-WAM` 辅助流时，模型里同时存在**三类处于完全不同优化阶段的参数**：

| 参数组 | 初始化状态 | 理想学习率 | 权重衰减（AdamW WD） |
|---|---|---|---|
| **1. `video_backbone` (Wan2.2-5B)** | 已在 10,000h 视频 + 30k RoboTwin 收敛 | 极低（如 `1e-5`），保护预训练动力学先验 | 标准 `0.01` |
| **2. `action_backbone` (ActionDiT)** | 已在 30k RoboTwin 收敛 | 低（如 `2e-5`），平稳适配新特征 | 标准 `0.01` |
| **3. `*_group_stream`（查询 + 线性读出头）** | **第 0 步完全随机初始化！** | **较高（`aux_lr = 1e-4`，5×–10× 主干 LR）**，快速对齐 DA3/CoTracker3 教师 | 标准 `0.01` |
| **4. 零初始化 1D 门控（`action_aux_gate_alpha` / `aux_gate.alpha`）** | **精确初始化为 `0.0`** | 同 `aux_lr`（或较高） | **必须 `weight_decay = 0.0`！** |

### 为什么 1D 门控标量绝对不能加 AdamW 权重衰减？
AdamW 的解耦权重衰减每步执行：
$$\alpha_{t+1} = (1 - \eta \cdot \lambda_{\text{wd}})\,\alpha_t - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$$
因为 Flamingo-MoT 的 $\beta_l$ 只有 30 个标量、初始为 `0.0`，如果在早期刚微微打开到 `0.02` 时就被权重衰减往 `0` 回拉，门控会长期滞留在零附近！在 [optimizer_groups.py](file:///d:/vla-repr-main/openwam/train/utils/optimizer_groups.py) 中，我们自动识别所有 `action_aux_gate_alpha` 与 `aux_gate.alpha` 参数并单独拆组设为 **`weight_decay = 0.0`**，同时在没有任何覆盖时保持返回纯列表（严守 `R1`）。

---

## 2. 为什么需要「视频先验余弦退火（`video_prior_schedule.py`）」？

对比两种训练策略：
- **纯 `lv0`（`lambda_video = 0`）**：丢掉 Wan2.2 预训练视频动力学先验，表征掉点严重；
- **纯 `lv1`（`lambda_video = 1.0` 全程常数）**：早期能牢牢保住 Wan2.2 预训练先验，但后期像素重建损失（9 帧 RGB 纹理细节）仍占据大量骨干容量与梯度，可能把辅助 3D/运动表征的优化空间挤小。

因此我们在 [video_prior_schedule.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/video_prior_schedule.py) 与 [openwam_trainer.py](file:///d:/vla-repr-main/openwam/train/openwam_trainer.py) 中实现了可选的**视频先验退火调度**（`lambda_video_schedule: cosine`）：
- **前 10% 步（Warmup）**：保持 $\lambda_{\text{video}} = 1.0$，锚定 Wan2.2 预训练物理动力学；
- **后 90% 步（Cosine Decay）**：平滑退火至 $\lambda_{\text{video}} = 0.2$，逐步把骨干容量平滑交接给显式 3D 几何 + 运动表征（`GeMo-WAM`），同时**推理时依然走 1-frame FastInfer + P07 Aux-KV Prefill（绝对零误差！）**。

---

## 3. 训练期如何「看穿」30 层黑盒？—— 实时门控遥测（`collect_aux_gate_telemetry`）

在 [aux_selfcheck.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/aux_selfcheck.py) 与 [openwam_trainer.py](file:///d:/vla-repr-main/openwam/train/openwam_trainer.py) 中，我们接通了零开销实时门控遥测，训练日志会自动画出 6 条极具科学价值的曲线：
- `train/aux_flamingo_gate_shallow_mean`（浅层 `0..14` 平均 $|\tanh(\beta_l)|$）
- `train/aux_flamingo_gate_deep_mean`（深层 `15..29` 平均 $|\tanh(\beta_l)|$）
- `train/aux_flamingo_gate_abs_max`（最活跃层的门控开度）
- `train/aux_repr_gate_{head, left, right}`（头顶 / 左腕 / 右腕三视角各自的门控开度）

**直接回答两个根本问题**：
1. 如果 `deep_mean >> shallow_mean`，说明 ActionDiT 自发忽略了浅层未监督辅助 token、只在深层读取 3D/运动特征——直接印证 **P08 层选择性注入** 的物理直觉；
2. 如果精细抓取任务里 `left/right` 腕部门控显著打开而大范围搬运任务里 `head` 门控主导，就能直接观测到多视角物理表征的分工！
