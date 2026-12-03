# 知识精讲 06：四大冻结视觉基础教师模型（DA3 / CoTracker3 / DINOv3 / V-JEPA 2.1）深度拆解

> 对应核心代码：[da3_teacher_port.py](file:///d:/vla-repr-main/openwam/model/video_backbone/da3_teacher_port.py)、[flow_teacher_port.py](file:///d:/vla-repr-main/openwam/model/video_backbone/flow_teacher_port.py)、[dinov3_teacher_port.py](file:///d:/vla-repr-main/openwam/model/video_backbone/dinov3_teacher_port.py)、[vjepa_group.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/vjepa_group.py)、[vjepa21.py](file:///d:/vla-repr-main/openwam/model/video_backbone/encoder/vjepa21.py)。

---

## 1. 一图看懂四大世界表征教师的本质差异

在 `MyGe-WAM` 中，我们把 4 类截然不同的视觉世界先验全部统一映射到**完全相同的 `24 × 20 = 480` 空间槽位**上，确保科学对照是严格单变量的：

| 教师模型 | 表征类型 | 输入窗口 | 原始空间网格 → 480 槽位 | 特征维度 / 尺度 | 擅长操控能力 | 核心短板 |
|---|---|---|---|---|---|---|
| **Depth Anything 3 (DA3-Large)** | 显式 3D 几何（单/多视角相对与度量深度中间特征） | 末帧 $t=T$ (`1` 帧) | `504×504` / patch 14 = `36×36` → `adaptive_avg_pool2d` 到 **`24×20`** | `2048` 维 (4 层 `[11,15,19,23]`) | 精准 3D 定位、插孔/叠放高度、遮挡前后关系、抗光照外观漂移 | 仅监督单帧静态目标，缺过程接触动力学 |
| **CoTracker3 (Offline)** | 显式多步 2D 运动轨迹（点追踪） | 全窗口 `0..8` (`9` 帧) | 直接在 `24×20` 网格中心发射 **480 个点查询**（零池化！） | `2K=8` 维 (`dx, dy` × 4 视野 `2,4,6,8`) | 抓取接触瞬间的运动方向、物体滑动/倾倒、双臂协同轨迹 | 缺深度 $z$ 维信息；腕部 ego-motion 易吞噬头部物体运动；`CC-BY-NC` 协议 |
| **DINOv3 (ViT-B/16)** | 显式稠密语义（自监督图像表征） | 末帧 $t=T$ (`1` 帧) | `384×320` / patch 16 = **`24×20`**（1:1 零插值！） | `768` 维 (4 层 `[3,6,9,12]`)，**$O(30)$ Pre-Norm 残差尺度！** | 物体类别识别、指令语义对齐、开放词汇泛化 | 未归一化极易维度坍缩（历史 `cratio=0.05`, `48.7%`）；缺精确度量几何与动力学 |
| **V-JEPA 2.1 (ViT-L/G)** | 隐式自监督时空预测潜变量（JEPA） | 全窗口 `0..8` (`9` 帧) | `spatial_compression=16` → `384/16 × 320/16` = **`24×20`**（1:1 零插值！） | `1024 / 1408` 维，**$O(30)$ 尺度**（须 LayerNorm → $O(1)$） | 隐式编码物理连续性与时空演化，无需像素重建 | 直接替换 Wan VAE 会清空 5B 预训练权重；需走我们的辅助流蒸馏插件（P05）才公平 |

---

## 2. 逐个拆解：为什么每个教师在工程接入时都有「隐蔽坑」？

### 2.1 Depth Anything 3 (DA3) — `da3_teacher_port.py`
- **为什么取中间 4 层 `[11, 15, 19, 23]` 而不是最终深度图？**
  最终单通道深度图丢失了物体表面法向、相对尺度上下文与多视角一致的 3D 几何语义；提取 DA3 骨干 4 个深层的 `2048`-d patch token 并映射到 Wan2.2-5B 相对深度对齐的 `[14, 19, 24, 29]` 层，能保留最丰富的 3D 几何信息。
- **跨 checkpoint 层号陷阱（`depth_group.py:287-321`）**：不同 DA3 变体暴露的 `net.out_layers` 不同（例如 `vitl` 可能是 `(4, 11, 17, 23)` 而不是 `(11, 15, 19, 23)`），因此必须自动读取 checkpoint 旁的 `config.json` 做校验。
- **L-Canvas 接缝畸变 & LIBERO-Plus 跳黑块**：开启 `per_view_canvas=True` 将 3 视角拆成独立单目图喂给 DA3；在 LIBERO-Plus 2 相机场景下开启 `active_views=("head", "left")`，**直接跳过右下角黑块的 DA3 推理（省 33.3% 教师算力！）**并置零输出。

### 2.2 CoTracker3 — `flow_teacher_port.py`
- **为什么选点追踪（CoTracker3）而不是稠密光流（RAFT）？**
  1. 一次前向同时给出 $t=2,4,6,8$ 四个时间跨度的长程轨迹（RAFT 两帧间位移超过 25 像素就崩，链式累积误差巨大）；
  2. 原生自带 `visibility`（遮挡掩码），遮挡点自动不计入损失；
  3. 480 个查询点直接放在 `24×20` 槽位中心，与学生槽位严格 1:1 对齐。
- **工程必知细节**：
  - `flow_group_epe_loss` 采用 **运动加权 EPE**（静止背景权小、运动点权大），但在 3 相机拼接图上必须开 **`per_view_motion_weight=True`** 分别对头/左腕/右腕归一化，否则腕部相机的剧烈 ego-motion 会把头顶相机的物体运动权重全部吸干！
  - `active_views=("head", "left")` 下直接跳过右腕黑块并将该区域 `visibility` 全部置 `False`，100% 不参与 EPE 损失。

### 2.3 DINOv3 — `dinov3_teacher_port.py`
- **CLS + Register Token 必须剥离**：DINOv3 序列前部有 `num_prefix_tokens`（1 个 CLS + 4 个 Register tokens），必须切片 `tokens[:, self.num_prefix_tokens:, :]` 才刚好剩下 `24 × 20 = 480` 个空间 patch token。
- **三大 P0 救命修复**：
  1. `normalize_targets=True`（逐 token `LayerNorm` 将 $O(30)$ 残差流压回 $O(1)$）；
  2. `regularize_all_layers=True`（4 层全部加 VICReg 方差+协方差正则，已在 **EXP-003** 实测将 `pred_std_min` 从 `0.408` 提升至 **`0.864`**、`cos` 从 `0.713` 提升至 **`0.846`**）；
  3. 4 层读取对齐 `[3, 6, 9, 12] → [14, 19, 24, 29]`，与 DA3/Flow 保持完全一致的层深预算。

### 2.4 V-JEPA 2.1 — `vjepa_group.py`（Proposal P05）
- **为什么官方把 V-JEPA 塞进 `video_backbone.encoder` 替换 Wan VAE 是不公平对比？**
  因为 Wan2.2-5B DiT 的输入通道是按 Wan 48-ch VAE 预训练的；一换 V-JEPA 编码器就必须 `from_scratch=true` 从零随机初始化 5B 骨干，直接丢掉 10,000 小时视频预训练知识！
- **P05 辅助流蒸馏插件的优势**：
  - **100% 保留 Wan2.2-5B 预训练权重**，把冻结 V-JEPA 2.1 的时空潜变量（`last_latent` 或 `mean_future`，逐 token LayerNorm 后）蒸馏到同样的 480 辅助槽位；
  - 网格 `384/16 × 320/16 = 24 × 20` 恰好 1:1 零插值对齐！这样就能在**完全公平的单变量条件**下，回答「**隐式自监督世界潜变量（V-JEPA 2.1）vs 显式几何+运动（GeMo-WAM）谁更适合机器人操控？**」这一核心开放问题。

---

## 3. 为什么 GeMo-WAM（DA3 + CoTracker3 共享 480 槽位）是理论最优组合？

1. **物理互补性**：DA3 补齐 3D 深度与空间几何，CoTracker3 补齐多时间步接触动力学；
2. **零额外 MoT 序列开销**：共享同一组 480 槽位，推理序列长度与单路 `LV0` 完全一致（632 tokens），配合 P07 `Aux-KV Prefill` 更是只需 1 遍 5B 骨干前向；
3. **动态量纲均衡**：`GeMoLossBalancer` 用去梯度 EMA 实时拉平 DA3（`cos+LN-MSE`）与 CoTracker3（`EPE`）的损失量级，防止单路主导梯度。
