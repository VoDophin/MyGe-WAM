# 知识精讲 02：Wan2.2 3D 因子化 RoPE、多视角 L-Canvas 几何与伪 3D Scene Flow

> 对应核心代码：[spatial_query_rope.py](file:///d:/vla-repr-main/openwam/model/video_backbone/wan/spatial_query_rope.py)、[multiview_canvas.py](file:///d:/vla-repr-main/openwam/model/video_backbone/multiview_canvas.py)、[scene_flow_3d.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/scene_flow_3d.py)、[temporal_geometry.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/temporal_geometry.py)。

---

## 1. 旋转位置编码（RoPE）为什么在 Wan2.2 里是「3D 复数因子化」的？

### 1.1 1D RoPE 的核心性质
对于任意位置标量 $p \in \mathbb{R}$ 和特征维对 $(x_{2i}, x_{2i+1})$（视为复数 $z_i = x_{2i} + \mathrm{i} x_{2i+1}$），RoPE 对其乘以复数旋转因子 $e^{\mathrm{i}\,p\,\omega_i}$，其中频率 $\omega_i = \theta^{-2i/d}$。
它的魔力在于：**Query 在位置 $p$ 与 Key 在位置 $q$ 做内积时，结果只取决于相对位移 $(p - q)$**：
$$\langle R(p)\,q,\ R(q)\,k \rangle = \operatorname{Re}\sum_i q_i \bar{k}_i\,e^{\mathrm{i}(p - q)\omega_i}$$

### 1.2 Wan2.2-5B 的 3D 因子化切分 `(22, 21, 21)`
视频 patch 有三维坐标 $(f, h, w)$（帧号、行、列）。Wan2.2 的每头维度 `head_dim = 128`，即 **64 个复数对**。它没有把 3D 压扁成 1D，而是按 `wan/models/dit.py:103-116` 的精确公式拆成三段互不干扰的旋转子空间：
- **时间轴 $f$**：占 `64 - 2 * (64 // 3) = 22` 个复数对（44 维）；
- **高度轴 $h$**：占 `64 // 3 = 21` 个复数对（42 维）；
- **宽度轴 $w$**：占 `64 // 3 = 21` 个复数对（42 维）。

总计 $22 + 21 + 21 = 64$ 个复数对。因此两个视频 token 的注意力亲和度同时编码了 $\Delta f$、$\Delta h$、$\Delta w$ 三个正交的相对坐标！

### 1.3 原版辅助流为什么用 1D RoPE 会「丢掉空间先验」？我们的 P02 怎么修？
原版 `depth_group` 给 480 个辅助查询 token 分配了**独立 1D 位置索引**（且在所有 64 个复数对上都填 1D 频率），这导致：
- 第 $k$ 个 3D 槽位 $(r, c)$ 在 Wan2.2 预训练注意力头眼里，与它正下方的第 0 帧视频 patch $(h_v, w_v)$ **完全没有几何邻近关系**——模型必须从头靠学习去死记「480 个 1D 索引分别对应画布哪一块」！

在 [spatial_query_rope.py](file:///d:/vla-repr-main/openwam/model/video_backbone/wan/spatial_query_rope.py) 里，我们提出了 **Wan-Native 连续 3D 空间查询 RoPE（`rope_mode="spatial_3d"`）**：
由于视频经 Wan VAE (16× 压缩 + 2×2 patchify) 后空间网格为 $(v_h, v_w) = (12, 10)$，而辅助查询槽位网格为 $(g_h, g_w) = (24, 20)$（恰好每 1 个视频 patch 精确覆盖 $2\times 2$ 个查询槽位），我们用**像素中心对齐公式**给每个槽位 $(r, c)$ 赋连续 3D 坐标：
$$f_k = 1.0,\quad h_k = (r + 0.5)\frac{v_h}{g_h} - 0.5,\quad w_k = (c + 0.5)\frac{v_w}{g_w} - 0.5$$
验证一下最左上角的 4 个子槽位 $(r,c) \in \{0,1\}\times\{0,1\}$：
- $h \in \{-0.25, +0.25\}$，$w \in \{-0.25, +0.25\}$；
- **它们的几何重心恰好等于 $(0.0, 0.0)$——精确落在左上角视频 patch $(0,0)$ 的正中心**！
- 同时 $f_k = 1.0$ 使其与首帧视频 $f=0$ 在时间轴恰好相差 $\Delta f = 1$（代表「未来一步的 3D/运动状态」），**第 0 步就直接继承了 Wan2.2 预训练的 3D 空间局部注意力偏置**！
- **真实 PyTorch 实证（EXP-011，见 [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md)）**：使用官方 `dit.py` 的 `precompute_freqs_cis_3d` + `rope_apply` `(22,21,21)`，在**零 `slot_pe` + 每步全新随机视觉场景（杜绝死记硬背）**的 60 步对照中，`wan_rope_1d` 仅达 `cos = 0.1482`（MSE 降 `2.9%`），而 **`wan_rope_spatial_3d` 飙升至 `cos = 0.6494`（4.38×！）且 MSE 骤降 `36.6%`**！

---

## 2. 多视角 L-Canvas 拼接的「隐形陷阱」与解耦修复

对应代码：[multiview_canvas.py](file:///d:/vla-repr-main/openwam/model/video_backbone/multiview_canvas.py)（已逐像素核对对齐 `openwam/dataloader/transforms/multiview.py:85-109`）。

### 2.1 RoboTwin 2.0 与 LIBERO-Plus 的 L-Canvas 布局
为了让单路视频骨干一次处理多相机，数据加载器把 3 个视角拼成一张 `384 × 320` 的大画布（对应 `24 × 20 = 480` 个网格槽位，每格 $16\times 16$ 像素）：

```text
+-----------------------------------+  row 0..255   (grid row 0..15,  16×20 = 320 slots)
|            HEAD CAMERA            |
|             256 × 320             |
+-----------------+-----------------+  row 256..383 (grid row 16..23)
|   LEFT WRIST    |   RIGHT WRIST   |
|    128 × 160    |    128 × 160    |  left: col 0..9 (80 slots), right: col 10..19 (80 slots)
+-----------------+-----------------+
```

### 2.2 直接把拼接画布喂给冻结 Teacher（DA3 / CoTracker3 / DINOv3）的三大危害
1. **3D 相机投影畸变（DA3）**：DA3 假设输入来自**单个针孔相机**。把三个不同位姿、不同内参的相机硬贴在一张图上，DA3 的全局自注意力会在接缝处产生虚假深度跳变，把腕部背景当成头顶相机的前景桌面！
2. **光流跨缝漂移与「腕部运动吞噬头部运动」（CoTracker3）**：
   - 机械臂移动时，**腕部相机是装在手上的**——全画面背景都在剧烈反向移动（ego-motion），几乎所有 160 个腕部槽位像素位移都极大；
   - 而**头顶相机是静止的**——画面里只有被抓取的小物体在动（仅占十几个槽位）。
   - 原版 `flow_group_loss` 对全画布 480 槽位统一归一化运动权重，导致腕部相机的大位移直接把权重池吃光，头顶相机里最关键的物体操作运动权重被压扁！
3. **跨本体黑块污染（LIBERO-Plus）**：Franka 单臂只有 `head + left_wrist`，右下角 80 个 `right_wrist` 槽位是纯黑填充块；若不做 `active_views=("head", "left")` 掩码，模型会被迫浪费 1/6 辅助损失去拟合黑屏。

**P02 修复方案**：
- 喂给教师前按精确像素坐标拆分成 3 张独立单目图 (`split_lcanvas_pixels`) → 独立跑 DA3 / CoTracker3 / DINOv3 → 按严格双射索引表拼回行主序 480 槽位 (`reassemble_lcanvas_tokens`)；
- 光流运动权重改为**按视角独立归一化** (`compute_per_view_motion_weights_pure`)，头顶相机的物体运动与腕部相机的精细抓取运动互不挤压；
- LIBERO-Plus 通过 `active_views=("head", "left")` 精确屏蔽右下角 80 个黑块槽位。

---

## 3. 为什么 GeMo-WAM 要把 3D 几何 + 多步运动合在同一个 480 槽位上？

对比纯 3D 几何（`LV0`: `78.6%`）与纯 2D 光流（`flow`: `73.5%`）：
- **DA3 几何特征**强在**静态空间精度**（深度、3D 遮挡、物体朝向），但只监督最后一帧 $t=T$，缺乏过程轨迹动力学；
- **CoTracker3 光流**强在**多时间步动力学**（$t=2,4,6,8$ 的接触与运动方向），但缺失深度 $z$ 维度的 3D 距离感。

`GeMo-WAM`（[gemo_group.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/gemo_group.py)）让两者**共享同一组 480 个查询槽位**（**零额外序列长度！**），只在读取层 `[14, 19, 24, 29]` 挂两个轻量化线性头 + **EMA 动态损失均衡器**（`GeMoLossBalancer`），防止量纲不同的两个损失互相碾压。

### 进阶扩展 1：E3.3 伪 3D Scene Flow（`scene_flow_3d.py`）
把 CoTracker3 的 2D 轨迹 $(x_k, y_k)$ 与 DA3 逐帧深度图 $z_k = D_k(x_k, y_k)$ 结合，升级为每个时间步 3 通道的 3D 运动：
$$(\Delta x_{\text{grid}},\ \Delta y_{\text{grid}},\ \Delta\log z) = \left(\frac{x_k - x_0}{s_x},\ \frac{y_k - y_0}{s_y},\ \log\frac{z_k}{z_0}\right)$$
**为什么用 $\Delta\log z$ 而不用 $z_k - z_0$？**
因为不同场景/单目深度模型的绝对尺度有全局漂移 $z \mapsto \alpha z$，而 $\log(\alpha z_k / (\alpha z_0)) = \log(z_k / z_0)$ **严格尺度不变**，且数值量级天然与网格位移 $(\Delta x, \Delta y)$ 匹配！

### 进阶扩展 2：P06 多关键帧 3D 几何演化（`temporal_geometry.py`）
如果因为 CoTracker3 的 `CC-BY-NC` 协议限制想走纯 DA3 路线，只需在共享 480 槽位上同时读取中间接触帧 $t=4$ 与目标帧 $t=8$ 的 DA3 几何特征，并显式加入**帧间几何变化量损失**：
$$\mathcal{L}_{\Delta\text{geom}} = \mathcal{D}\big(\hat{F}_{t=8} - \hat{F}_{t=4},\ F^*_{t=8} - F^*_{t=4}\big)$$
用纯 DA3 也能同时捕获 3D 空间结构与跨阶段几何演化，且序列长度依然保持 480 不变！
