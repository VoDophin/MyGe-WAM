# MyGe-WAM 对源项目 (`KarasuAk1/vla-repr`) 修改记录总表

> **基准源项目**：`upstream = https://github.com/KarasuAk1/vla-repr`（基于 OpenWAM `dual_system_self_attn` / `Wan2.2-TI2V-5B` + `ActionDiT`）
> **当前派生仓库**：`origin = https://github.com/VoDophin/MyGe-WAM`（分支 `agent/autonomous`）
> **维护约定**：每次修改源项目既有文件或新增核心代码/配置，均同步更新本文档，并保证 **R1 向后兼容铁律**（所有新增特性默认关闭，源项目 `B0` / `LV0` / `depth` / `flow` / `dino` 旧 checkpoint 与默认行为零破坏）。
> **最后更新**：2026-12-07

---

## 一、总览与 PR 拆分结构

我们把相对源项目的全部改动清晰划分为 **2 大类（修改原有文件 vs 全新文件）** 与 **4 个可独立合回上游的 PR 切片**：

| PR 切片 | 主题 | 涉及范围 | 兼容性 (`R1`) |
|---|---|---|---|
| **PR-1** | 源项目 P0 Bug 修复（`LV1` 塌陷、DINO 4 层不对齐/坍缩、启动脚本） | 修改 12 个原文件 + 新增 1 个测试 | 100% 兼容旧权重 |
| **PR-2** | P02 视图解耦 L-Canvas + Wan 原生 3D 空间 RoPE | 修改 7 个原文件 + 新增 5 个文件 | 默认 `rope_mode="1d"` / `per_view_canvas=false` |
| **PR-3** | P03–P08 核心架构（GeMo-WAM、Flamingo 零冲击门控、P07 1-Pass KV 预填、P08 层选择注入、V-JEPA 2.1、P04 Best-of-K） | 修改 6 个原文件 + 新增核心模块与工具 | 默认全关，opt-in 启用 |
| **PR-4** | 32 GB GPU 训练与推理系统优化（UMT5-XXL CPU 卸载、暖启动组件快路径、差分学习率与零 WD 门控） | 修改 9 个原文件 + 新增 1 个实验配置 | 默认 `offload_text_encoder=false` / `aux_lr=null` |
| **内部研究资产** | `research/`、`scripts/run_lyouyou_*` 等（**绝不混入上游 PR**） | 仅留在 `MyGe-WAM` 仓库 | 自动由 `check_upstream_pr_hygiene.py` 隔离 |

---

## 二、对源项目**原有文件**的逐一修改清单

### 2.1 核心模型架构（`openwam/model/`）

| 原文件路径 | PR 切片 | 具体修改内容 | 修改原因 | 默认兼容 (`R1`) |
|---|---|---|---|---|
| `openwam/model/architectures/dual_system/joint_self_attn.py` | PR-1 / PR-2 / PR-3 | 1. 修复 `lv1`（`lambda_video=1.0 + aux`）下误将视频帧压缩为 1 帧导致 `noise_pred` 维度不匹配的 P0 Bug；<br>2. 接入 `gemo_group_stream`、`vjepa_group_stream`、`aux_probe` 干预钩子、`aux_sees_action` 因果掩码；<br>3. 支持 `use_aux_kv_prefill` 1-Pass KV 预填与 P07 Batched Best-of-K 零拷贝 KV 广播；<br>4. 修复 aux 模式下 `torch.compile` 重复触发告警刷屏，并新增 opt-in `allow_aux_eval_compile`（`eval()` 下跳过无用读出 dict 收集，让 `Mutual-GeMo v2` 也能启用 `torch.compile(reduce-overhead)` 对齐 `B0` 推理速度）；<br>5. 接入 E3.3 伪 3D 场景流与 P06 多关键帧几何目标。 | 修复上游 `lv1` 必崩 Bug；统一 5 条辅助流分支并实现推理零额外 5B 开销 / 与 `B0` 同速编译。 | 未开启 `gemo`/`vjepa`/`aux_kv_prefill`/`allow_aux_eval_compile` 时走原始逻辑。 |
| `openwam/model/architectures/dual_system/mot_driver.py` | PR-3 | 1. 新增 **Flamingo-MoT 零冲击残差门控**（`action_aux_residual_gate`）与 **`v6` 零初始化跨模态翻译桥**（`aux_action_bridges` / `GeMoActionBridge`，在冻结 `ActionDiT` 下以低秩 K/V/O 残差桥将蒸馏后的 3D+运动表征对齐到动作注意力子空间，Step 0 严格 `0.000000` 增量）；<br>2. 新增 P07 `AuxKVCache`、`prefill_video_aux_kv()`、`run_action_with_cached_kv()`（含 `K` 份零拷贝 `expand` 批采样）；<br>3. 新增 P08 `aux_injection_start_layer` 分层注入开关与 `collect_aux_readouts=False`（配合 `eval()` 期 `torch.compile` 免 dict 收集）。 | 实测纯标量门控在双锁主干下无法旋转 3D/运动子空间，零初始化跨模态桥在保持 0% `B0` 遗忘的同时赋予 `ActionDiT` 完整读出表达力；P07 在 RTX 5090 上把 10 步推理提速 `2.31×`。 | 默认 `action_aux_residual_gate=false`、`action_aux_bridge_rank=0`、`aux_injection_start_layer=0`、`collect_aux_readouts=True`。 |
| `openwam/model/architectures/base.py` | PR-1 / PR-3 / PR-4 | 1. 在 `load_checkpoint()` 新增 `allow_missing_aux_stream` 参数（仅 `finetune_ckpt_path` 暖启动启用，部署严格为 `False`）；<br>2. 修复 `set_dtype_device()` 遗漏 `gemo_group_stream` / `vjepa_group_stream` 的 Bug；<br>3. 在 `generate()` 接入 `use_aux_kv_prefill` 与 `best_of_k`（含异步去噪调度兼容）；<br>4. 在 `prepare_inputs()` / `compute_loss()` 接入 opt-in `student_ood_aug_prob`、`student_ood_future_blur_prob`、`high_noise_future_video_prob`（训练期高噪未来帧对齐，零掩码失配），并在 `lambda_video=lambda_aux=0` 无蒸馏对照下通过精确零权重 `+ 0.0 * video_noise_pred.sum()` 释放 PyTorch 非重入检查点视频帧，根治 `0.189 GB/step` 显存泄漏。 | 使 `B0` 权重可直接暖启动新辅助流；消除训练期 GT 未来帧作弊与无蒸馏对照组 OOM。 | 默认 `allow_missing_aux_stream=False`、`use_aux_kv_prefill=False`、`best_of_k=1`、`student_ood_aug_prob=0.0`、`high_noise_future_video_prob=0.0`。 |
| `openwam/model/architectures/utils/mask_modes.py` | PR-3 | 1. 新增 `aux_sees_action=False` 对应的 3-stream 因果块注意力掩码（`[V_0, Aux]` 不看 `Action`，`Action` 看 `[V_0, Aux, Action]`）；<br>2. 新增 `action_sees_future_video=True` + `future_video_sees_aux=False`（`Mutual-GeMo v2` 暖启动保护模式，保留 `B0` 的 `Action <-> FutureVideo` 双向可见性且防止 480 未训练 Aux token 稀释 `FutureVideo` Softmax，实测全量 12.4B `B0` 权重 Step-0 `MAE=0.000588`）。 | 支持 P07 精确 1-Pass KV 预填，并彻底解决 `B0` 暖启动时的双源 Step-0 冲击。 | 默认 `aux_sees_action=True`、`action_sees_future_video=False`、`future_video_sees_aux=True`（保持上游掩码）。 |
| `openwam/model/architectures/dual_system/depth_group.py` | PR-2 / PR-3 | 扩展 `DepthGroupSpec` 支持 opt-in 的 `rope_mode="spatial_3d"`、`per_view_canvas`、`aux_gate_mode`、`aux_sees_action`、`action_aux_residual_gate`、`aux_injection_start_layer`、`action_sees_future_video`、`future_video_sees_aux`、`future_video_drop_prob`、`action_aux_gate_scale`、`student_ood_aug_prob`、`student_ood_future_blur_prob`。 | 统一各辅助流基座接口，支持零冲击暖启动、随机 FutureVideo Dropout、非对称 OOD 蒸馏与测试时门控标定。 | 所有新字段默认值保持与源项目完全一致。 |
| `openwam/model/architectures/dual_system/depth_group_loss.py` | PR-2 | 支持 `per_view_canvas` 下的分视角有效掩码归一化。 | 配合 P02 视角解耦消除黑边与拼缝污染。 | 默认走原全图加权逻辑。 |
| `openwam/model/architectures/dual_system/flow_group.py` | PR-2 / PR-3 | 接入 `per_view_canvas` 分视角运动加权、`spatial_3d` RoPE、Flamingo 门控与 P07/P08 字段。 | 解决 L-Canvas 跨摄像头拼接处出现虚假跨视角光流轨迹的问题。 | 新字段全默认关闭。 |
| `openwam/model/architectures/dual_system/dino_group.py` | PR-1 / PR-2 / PR-3 | 1. 补齐 4 层读出对齐与 `normalize_targets`、`regularize_all_layers` 配置传递；<br>2. 接入 P02/P07/P08 统一字段。 | 修复上游 DINO 仅用 3 层触发回退、权重被静默降为 `(1,1,1)` 的问题。 | 兼容旧配置加载。 |
| `openwam/model/architectures/dual_system/dino_group_loss.py` | PR-1 | 1. 对齐教师目标 `LayerNorm`（解决 DINOv3 `O(30)` 幅度导致的表征坍缩）；<br>2. 将 VICReg 正则覆盖全部 4 个读出层；<br>3. 新增 `pred_std_min` 与 `ln_collapse_ratio` 坍缩监测指标。 | 实测 `pred_std_min` 从 `0.41` 恢复到 `0.86`，消除静默坍缩。 | 由 YAML 显式控制。 |
| `openwam/model/video_backbone/da3_teacher_port.py` | PR-2 | 接入 `per_view_canvas`（先按 3 相机裁开再分别喂 DA3，避免拼缝断崖）及 `active_views`（LIBERO-Plus 跳过黑图视角省 `33.3%` 计算）。 | 防止 L-Canvas 边界被 DA3 误判为虚假深度跳变。 | 默认 `per_view_canvas=False`。 |
| `openwam/model/video_backbone/flow_teacher_port.py` | PR-2 | 接入 `per_view_canvas` 与 `active_views`，每个摄像头独立跑 CoTracker3 轨迹追踪。 | 消除跨视角边界伪光流并支持双目任务跳过黑图。 | 默认 `per_view_canvas=False`。 |
| `openwam/model/video_backbone/dinov3_teacher_port.py` | PR-1 / PR-2 | 支持 4 层教师特征提取（`[3,6,9,12]`）、`per_view_canvas` 独立视角编码与 `active_views` 跳过黑图。 | 与 `[14,19,24,29]` 四层读出严格对齐。 | 默认兼容原单图路径。 |
| `openwam/model/video_backbone/wan/action_tokens.py` | PR-2 | `build_aux_query_rope()` 新增 `rope_mode="spatial_3d"` 分支，复用 Wan 原生 3D 复数 RoPE 频率表为 `24×20` 辅助查询赋予真实 2D 空间坐标。 | 实测 RTX 5090 上空间对齐余弦相似度提升 `5.23×`（`0.154 → 0.804`）。 | 默认 `rope_mode="1d"`。 |
| `openwam/model/video_backbone/wan/encode.py` | PR-4 | 在 `encode_text()` 中支持 `text_encoder` 位于 CPU 时的自动设备桥接（CPU 编码后把结果搬到目标 GPU）与 `prompt_embed_cache` 命中复用。 | 让 11 GB 冻结 UMT5-XXL 可常驻主机内存而不占显存，单张 32 GB RTX 5090 可跑训练与闭环仿真。 | `text_encoder` 在 GPU 时走零额外开销原路径。 |
| `openwam/model/video_backbone/wan/pipeline_builder.py` | PR-4 | 新增暖启动 `components` 快路径：当 `finetune_ckpt_path` 对应配置已自带 `components` 时直接构造空壳架构等待加载权重，不再强制下载 25 GB 原始 `Wan2.2-TI2V-5B` 底座。 | 直接复用 `B0` 权重暖启动，省去重复 25 GB 下载与加载耗时。 | 无 `components` 或非暖启动时走原加载路径。 |

### 2.2 训练与部署引擎（`openwam/train/`、`openwam/deploy/`）

| 原文件路径 | PR 切片 | 具体修改内容 | 修改原因 | 默认兼容 (`R1`) |
|---|---|---|---|---|
| `openwam/train/openwam_trainer.py` | PR-3 / PR-4 | 1. 接入 `lambda_gemo`、`lambda_vjepa` 与 `lambda_video_schedule` 退火调度；<br>2. 启动时打印 5 臂统一自检横幅（`aux_selfcheck.py`），并在 `log_step()` 补充 `gemo`/`vjepa` 与 Flamingo 门控遥测（兼容 DDP `unwrap_model`）；<br>3. 接入 `aux_lr` 与 `aux_gate_zero_wd` 优化器分组；<br>4. 新增 `training.offload_text_encoder: true` + 冻结 CPU prompt 嵌入缓存（每卡省 `~10.5 GB` 显存）、`training.freeze_video_dit_weights_only: true`（锁死 5B 视频主干防遗忘）与 `training.freeze_action_dit_weights_only: true`（锁死 1B ActionDiT+proprio 实现零 OOD 遗忘的即插即用 GeMo 训练）。 | 解决 32 GB RTX 5090 单卡/多卡显存约束、锁死 `B0` 视频与动作世界模型防 `clean_50` 过拟合漂移，并让门控打开过程可观测、可断点续训。 | 全部新选项默认关闭。 |
| `openwam/train/utils/ckpt_model_loader.py` | PR-4 | 当使用 `override_cfg` 进行 `finetune_ckpt_path` 暖启动时，传 `allow_missing_aux_stream=True` 加载 `B0` 权重。 | 解决源项目从无辅助流 `B0` 暖启动新辅助流时 `strict=True` 报错崩溃的问题。 | 部署与普通 resume 仍严格校验。 |
| `openwam/train/utils/optimizer_groups.py` | PR-4 | 新增 `aux_lr`（为新初始化辅助流设置独立学习率）与 `aux_gate_zero_wd`（对 Flamingo / `repr_gate` 的零初始化 1D 门控标量豁免 AdamW 权重衰减）。 | 防止 AdamW weight decay 把零初始化的 `tanh(α)` 门控持续拉回 `0` 导致辅助流死锁。 | 默认 `aux_lr=None`、`aux_gate_zero_wd=False`。 |
| `openwam/train/utils/training_utils.py` | PR-3 | 补齐 `lambda_gemo` / `lambda_vjepa` 在训练配置解析与日志聚合中的透传支持。 | 保持 5 条辅助流分支在训练循环中一等公民地位。 | 默认权重均为 `0.0`。 |
| `openwam/deploy/engine.py` | PR-3 / PR-4 | 1. 接入 `optimization.aux_kv_prefill`（P07 1-Pass KV 预填）；<br>2. 接入 `optimization.best_of_k`（P04+P07 批采样）；<br>3. 接入 `optimization.offload_text_encoder`（启动后将 UMT5-XXL 移至 CPU，服务端显存从 `24.67 GB → 14.20 GB`）及有界 `prompt_embed_cache`。 | 使 `Deploy Server + RoboTwin SAPIEN` 可共驻单张 32 GB RTX 5090，并启用推理加速。 | 三项优化默认全为 `false`/`1`。 |
| `openwam/deploy/server.py` | PR-3 / PR-4 | 新增命令行参数 `--aux-kv-prefill`、`--best-of-k`、`--offload-text-encoder` 并映射到 Hydra/OmegaConf 配置。 | 方便评估脚本免改 YAML 一键切换加速与省显存模式。 | 不传参时保持 `configs/deploy.yaml` 默认值。 |

### 2.3 原有配置文件与启动脚本（`configs/`、`train.sh`、`scripts/`）

| 原文件路径 | PR 切片 | 具体修改内容 | 修改原因 |
|---|---|---|---|
| `configs/model/depth_group.yaml` | PR-1 | 显式声明 `inference_noise_mode: fixed`。 | 消除推理噪声模式隐式歧义。 |
| `configs/model/flow_group.yaml` | PR-1 | 显式声明 `inference_noise_mode: "off"`（加引号防 YAML 1.1 把 `off` 解析成 `False`）。 | 修复 YAML 1.1 布尔陷阱并匹配训练分布。 |
| `configs/model/dino_group.yaml` | PR-1 | 补齐 4 层对齐 `teacher_layers: [3,6,9,12]`、`readout_layers: [14,19,24,29]`、`normalize_targets: true`、`regularize_all_layers: true`、`inference_noise_mode: fixed`。 | 修复上游缺第 14 层触发 `(1,1,1)` 静默回退与表征坍缩。 |
| `configs/train.yaml` | PR-3 / PR-4 | 注册 opt-in 字段：`aux_lr: null`、`aux_gate_zero_wd: false`、`offload_text_encoder: false`、`lambda_gemo: 0.0`、`lambda_vjepa: 0.0`、`lambda_video_schedule`。 | 保持 Hydra strict 校验通过且 `R1` 默认全关。 |
| `configs/deploy.yaml` | PR-3 / PR-4 | 在 `optimization:` 下注册 `aux_kv_prefill: false`、`best_of_k: 1`、`offload_text_encoder: false`。 | 统一部署开关配置。 |
| `train.sh` | PR-1 | 将错误的 `TIMESTEP_MODE=sampled` 改为 `TIMESTEP_MODE=inherit`。 | 防止 `lambda_video=1.0` 时未来视频帧被丢弃。 |
| `scripts/run_depth_group.sh` | PR-1 | 改为 `TIMESTEP_MODE="inherit"`，修复 Hydra override（`++model.architecture.depth_group.timestep_mode=...`）与 `wandb.run_name` 透传。 | 修复上游脚本传参报错与 W&B 运行名缺失。 |
| `scripts/run_flow_group.sh` | PR-1 | 默认 `FLOW_GROUP_VARIANT="both"` 并透传 `project.wandb.run_name`。 | 恢复 2D+轨迹完整配置与实验可追踪性。 |
| `scripts/run_dino_group.sh` | PR-1 | 透传 `project.wandb.run_name`。 | 实验日志命名规范化。 |

---

## 三、MyGe-WAM **全新新增**的文件清单

### 3.1 核心算法与架构模块（`openwam/`）

| 新增文件 | 所属提案 / PR | 功能简介 |
|---|---|---|
| `openwam/model/video_backbone/multiview_canvas.py` | P02 / PR-2 | L-Canvas 三视角无损切分（`head 256×320`、`left/right 128×160`）、`480` 槽位还原与 LIBERO `active_views` 黑图掩码。 |
| `openwam/model/video_backbone/wan/spatial_query_rope.py` | P02 / PR-2 | Wan2.2 原生 3D 复数 RoPE 映射器，将 `24×20` 辅助查询绑定到对应像素空间坐标。 |
| `openwam/model/architectures/dual_system/gemo_group.py` | P03 / PR-3 | **GeMo-WAM 主干模块**：共享 `480` 槽位同时蒸馏 DA3 3D 几何 + CoTracker3 多步运动、EMA 动态平衡器（支持 `state_dict` 续训）、E3.3 伪 3D 场景流与 P06 多关键帧接口。 |
| `openwam/model/architectures/dual_system/vjepa_group.py` | P05 / PR-3 | V-JEPA 2.1 隐式世界表征辅助流插件（保留 Wan2.2-5B 底座，LayerNorm 对齐 `O(30)→O(1)`）。 |
| `openwam/model/architectures/dual_system/repr_gate.py` | P03+ / PR-3 | 零初始化自适应表征门控（`scalar` / `per_view` / `context_adaptive`）。 |
| `openwam/model/architectures/dual_system/aux_probe.py` | P01 / PR-3 | 因果依赖探针（Action→Aux 分层注意力占比、HeadLight 熵、推理期 `zero`/`shuffle`/`view_zero` 干预）。 |
| `openwam/model/architectures/dual_system/aux_verifier.py` | P04 / PR-3 | 测试时 Best-of-K 动作候选打分器（跨层一致性、运动学光流一致性、Medoid 离群点剔除）。 |
| `openwam/model/architectures/dual_system/aux_selfcheck.py` | Ops / PR-3 | 5 臂统一启动配置自检横幅与 Flamingo / `repr_gate` 实时遥测采集器。 |
| `openwam/model/architectures/dual_system/scene_flow_3d.py` | E3.3 / PR-3 | 2D 光流 + DA3 度量深度抬升为尺度不变 3D 场景流 `(Δx, Δy, Δlog_z)` 目标构建器。 |
| `openwam/model/architectures/dual_system/temporal_geometry.py` | P06 / PR-3 | 多关键帧 3D 几何与帧间几何差分损失。 |
| `openwam/model/architectures/dual_system/video_prior_schedule.py` | Track B / PR-3 | `lambda_video` 余弦/线性退火调度器。 |
| `openwam/model/architectures/dual_system/aux_action_bridge.py` | v6 / PR-3 | 零初始化分层跨模态 `Aux -> Action` 翻译桥（`K/V` 低秩适配 + 零初始化输出投影）。 |
| `openwam/model/architectures/utils/lora.py` | v7 / PR-3 | 零外部依赖的零初始化 `LoRALinear(nn.Linear)`（保持 `B0` `state_dict` 键名 100% 兼容、支持热启动与推理权重合并）。 |

### 3.2 新增配置、评测与工程工具（`configs/`、`scripts/`）

- **新增配置**：
  - `configs/model/gemo_group.yaml`、`configs/model/vjepa_group.yaml`（新辅助流模型配置）
  - `configs/experiment/robotwin_gemo_from_b0_5090.yaml`（4×RTX 5090 `B0 → GeMo-WAM` 主实验配方）
- **新增通用分析 / 标定 / 压测脚本（可随 PR-3 合回）**：
  - `scripts/run_gemo_group.sh`、`scripts/run_vjepa_group.sh`、`scripts/run_action_only.sh`
  - `scripts/calibrate_aux_loss_scale.py`（Step-0 共享主干梯度范数标定器）
  - `scripts/probe_aux_reliance.py`（因果干预评测 CLI）
  - `scripts/eval_best_of_k.py`（Best-of-K 评测 CLI）
  - `scripts/harvest_robotwin_results.py`、`scripts/analyze_robotwin_repr.py`、`scripts/analyze_libero_plus_repr.py`（配对 McNemar 检验、Wilson 置信区间、OOD 保持率）
  - `scripts/benchmark_inference_latency.py`（MoT / P07 延迟与显存基准）
  - `scripts/patch_ckpt_inference_noise.py`（零重训安全修改 checkpoint `inference_noise_mode` 工具）
  - `scripts/stage1_watchdog.py`（训练健康看门狗）、`scripts/build_experiment_dashboard.py`、`scripts/plot_repr_diagnostics.py`、`scripts/failure_taxonomy_summary.py`、`scripts/export_latex_tables.py`
  - `scripts/verify_local.py`（本地零依赖语法 + 单元测试门禁）、`scripts/check_upstream_pr_hygiene.py`（上游 PR 切片 & 密钥/路径审计门禁）
- **新增本机 / `lyouyou` 专属运维脚本（仅留 `MyGe-WAM`，不入上游 PR）**：
  - `scripts/lyouyou_env.sh`、`scripts/lyouyou_download_robotwin50.sh`、`scripts/lyouyou_phase3_preflight.py`、`scripts/run_lyouyou_stage0_shadow_eval.sh`、`scripts/run_lyouyou_train_gemo_from_b0.sh`、`scripts/inspect_gemo_ckpt.py`
  - `scripts/run_stage0_eval_sweep.sh`、`scripts/run_stage4_libero_plus_eval.sh`、`scripts/init_myge_wam_git.ps1`、`scripts/cloud_gate1_runner.sh`、`scripts/run_mechanism_micro_experiments.py`、`scripts/run_wu4..7_experiments.py`、`scripts/colab_selfcontained_cuda_bench.py`

### 3.3 新增自动化测试（`tests/`，共 28 个新测试文件，RTX 5090 上 262/262 全通过）

- `tests/test_aux_p0_fixes.py`、`tests/test_multiview_canvas.py`、`tests/test_spatial_3d_rope.py`、`tests/test_libero_plus_aux_compat.py`
- `tests/test_gemo_group.py`、`tests/test_vjepa_group.py`、`tests/test_repr_gate.py`、`tests/test_aux_probe.py`、`tests/test_aux_verifier.py`
- `tests/test_causal_aux_kv_prefill.py`、`tests/test_flamingo_mot_gate_and_generate_kv.py`、`tests/test_p08_layer_selective_and_deploy_kv.py`
- `tests/test_optimizer_aux_groups_and_telemetry.py`、`tests/test_wu6_probe_batched_bestofk_calibrator.py`、`tests/test_wu7_deploy_bestofk_and_async_kv.py`
- `tests/test_deploy_aux_audit.py`、`tests/test_warmstart_aux_and_gradckpt.py`、`tests/test_scene_flow_and_schedule.py`、`tests/test_temporal_geometry_and_latency.py`
- `tests/test_analyze_robotwin_repr.py`、`tests/test_analyze_libero_plus_repr.py`、`tests/test_harvest_robotwin_results.py`、`tests/test_stage1_watchdog.py`、`tests/test_experiment_dashboard.py`、`tests/test_export_latex_tables.py`、`tests/test_failure_taxonomy_summary.py`、`tests/test_plot_repr_diagnostics.py`、`tests/test_paper_pipeline_e2e.py`

### 3.4 内部研究文档（`research/`，不入上游 PR）

- 研究总控：`CHARTER.md`、`TASK_CONSTRAINTS.md`、`ROADMAP.md`、`LEDGER.md`、`CONTEXT.md`、`HANDOFF.md`、`EXPERIMENT_PLAN.md`、`EXPERIMENT_LOG.md`、`UPSTREAM_DIFF_LOG.md`（本文件）
- 提案与知识库：`PROPOSALS/P01..P08.md`、`KNOWLEDGE_NOTES/01..10.md`、`LITERATURE.md`、`references.bib`
- 评测清单与实验报告：`dev10_tasks.txt`、`robotwin_dev10_taxonomy.json`、`stage1_matrix.yaml`、`reports/*.json`、`reports/DASHBOARD.md`、`logs/*.md`

---

## 四、后续维护规范与自动化审计

1. **每次修改源项目既有文件或新增核心模块**：必须在本文件对应章节追加条目，写明 **文件路径 / PR 切片 / 修改内容 / 修改原因 / R1 兼容性**。
2. **每次提 PR 或合回上游前**：必须跑通双门禁：
   ```powershell
   D:\miniconda\python.exe scripts/verify_local.py
   D:\miniconda\python.exe scripts/check_upstream_pr_hygiene.py
   ```
3. **Git 提交建议**：保持 `origin`（`VoDophin/MyGe-WAM`）按 Conventional Commits 持续记录增量提交；向 `upstream`（`KarasuAk1/vla-repr`）贡献时按 PR-1 → PR-2 → PR-3 → PR-4 顺序干净 cherry-pick，绝不携带 `research/`、`结论.md` 或机器私有路径。
