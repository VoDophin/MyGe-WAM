# MyGe-WAM 核心技术知识精讲目录（Knowledge Notes）

> 本目录系统拆解 `MyGe-WAM` / `OpenWAM` 代码库中涉及的全部核心原理、数学推导与工程实现细节，每一节都直接链接到可运行的源码和真实 PyTorch 实测证据。

| 编号 | 主题 | 核心知识点 | 对应核心代码 |
|---|---|---|---|
| **01** | [WAM、Flow Matching 与 MoT 架构](01_wam_mot_and_flow_matching.md) | VLA vs WAM、Flow Matching 速度场与 ODE 积分、双系统 MoT 联合注意力、1-Frame FastInfer (3.10×) 与 P07 精确 Aux-KV Prefill (18× 骨干减负 / 22× 注意力加速) | `base.py`, `joint_self_attn.py`, `mot_driver.py`, `mask_modes.py` |
| **02** | [3D 因子化 RoPE、L-Canvas 几何与 3D 运动](02_3d_rope_and_multiview_geometry.md) | Wan2.2 复数 3D RoPE `(22,21,21)` 中心对齐推导、L-Canvas 三视角接缝畸变与腕部 ego-motion 权重吞噬、GeMo 共享槽位、E3.3 `Δlog z` 伪 3D Scene Flow、P06 多关键帧几何演化 | `spatial_query_rope.py`, `multiview_canvas.py`, `gemo_group.py`, `scene_flow_3d.py`, `temporal_geometry.py` |
| **03** | [表征坍缩、零初始化门控与因果探针](03_representation_collapse_gating_and_probing.md) | Pre-Norm ViT $O(30)$ 尺度爆炸与 VICReg 全层防坍缩、零初始化 `tanh` 门控与 B0 热启动、ActionDiT 因果注意力探针与反事实干预、无验证器 Best-of-K 内部一致性筛选 | `dino_group_loss.py`, `vjepa_group.py`, `repr_gate.py`, `aux_probe.py`, `aux_verifier.py` |
| **04** | [训练工程、梯度检查点、Flamingo-MoT 零休克门控与部署引擎](04_training_infra_grad_ckpt_and_deploy.md) | Activation Checkpointing 浅拷贝与状态截断陷阱、Softmax 分母稀释根因与 Flamingo-MoT 精确零休克残差门控、WebSocket 部署协议、`DiTVelocityCache` 与 P07 自动 KV-Prefill | `mot_driver.py`, `base.py`, `ckpt_model_loader.py`, `server.py`, `engine.py`, `dit_cache.py` |
| **05** | [机器人策略的严谨实验设计、配对统计检验与训练期诊断](05_scientific_experiments_and_diagnosis.md) | 消除四大混杂因子、Step-0 梯度范数标定、精确配对 McNemar 检验与 Wilson CI、OOD 保留率与 7 扰动分解、2k/5k 步 Kill Criteria 自动熔断 | `analyze_robotwin_repr.py`, `analyze_libero_plus_repr.py`, `calibrate_aux_loss_scale.py`, `stage1_watchdog.py` |
