# MyGe-WAM 核心技术知识精讲目录（Knowledge Notes）

> 本目录系统拆解 `MyGe-WAM` / `OpenWAM` 代码库中涉及的全部核心原理、数学推导与工程实现细节，每一节都直接链接到可运行的源码和真实 PyTorch 实测证据。

| 编号 | 主题 | 核心知识点 | 对应核心代码 |
|---|---|---|---|
| **01** | [WAM、Flow Matching 与 MoT 架构](01_wam_mot_and_flow_matching.md) | VLA vs WAM、Flow Matching 速度场与 ODE 积分、双系统 MoT 联合注意力、1-Frame FastInfer (3.10×) 与 P07 精确 Aux-KV Prefill (18× 骨干减负 / 22× 注意力加速) | `base.py`, `joint_self_attn.py`, `mot_driver.py`, `mask_modes.py` |
| **02** | [3D 因子化 RoPE、L-Canvas 几何与 3D 运动](02_3d_rope_and_multiview_geometry.md) | Wan2.2 复数 3D RoPE `(22,21,21)` 中心对齐推导、L-Canvas 三视角接缝畸变与腕部 ego-motion 权重吞噬、GeMo 共享槽位、E3.3 `Δlog z` 伪 3D Scene Flow、P06 多关键帧几何演化 | `spatial_query_rope.py`, `multiview_canvas.py`, `gemo_group.py`, `scene_flow_3d.py`, `temporal_geometry.py` |
| **03** | [表征坍缩、零初始化门控与因果探针](03_representation_collapse_gating_and_probing.md) | Pre-Norm ViT $O(30)$ 尺度爆炸与 VICReg 全层防坍缩、零初始化 `tanh` 门控与 B0 热启动、ActionDiT 因果注意力探针与反事实干预、无验证器 Best-of-K 内部一致性筛选 | `dino_group_loss.py`, `vjepa_group.py`, `repr_gate.py`, `aux_probe.py`, `aux_verifier.py` |
| **04** | [训练工程、梯度检查点、Flamingo-MoT 零休克门控与部署引擎](04_training_infra_grad_ckpt_and_deploy.md) | Activation Checkpointing 浅拷贝与状态截断陷阱、Softmax 分母稀释根因与 Flamingo-MoT 精确零休克残差门控、WebSocket 部署协议、`DiTVelocityCache` 与 P07 自动 KV-Prefill | `mot_driver.py`, `base.py`, `ckpt_model_loader.py`, `server.py`, `engine.py`, `dit_cache.py` |
| **05** | [机器人策略的严谨实验设计、配对统计检验与训练期诊断](05_scientific_experiments_and_diagnosis.md) | 消除四大混杂因子、Step-0 梯度范数标定、精确配对 McNemar 检验与 Wilson CI、OOD 保留率与 7 扰动分解、2k/5k 步 Kill Criteria 自动熔断 | `analyze_robotwin_repr.py`, `analyze_libero_plus_repr.py`, `calibrate_aux_loss_scale.py`, `stage1_watchdog.py` |
| **06** | [四大冻结视觉基础教师（DA3 / CoTracker3 / DINOv3 / V-JEPA 2.1）拆解](06_frozen_vision_teachers_da3_cotracker3_dinov3_vjepa.md) | 4 大教师网格/尺度/短板对比、DA3 跨 ckpt 层对齐与黑块跳过、CoTracker3 vs RAFT、DINOv3 Prefix 剥离与 $O(30)$ 修复、V-JEPA 2.1 保留 5B 预训练权重的公平蒸馏 | `da3_teacher_port.py`, `flow_teacher_port.py`, `dinov3_teacher_port.py`, `vjepa_group.py`, `vjepa21.py` |
| **07** | [优化器分组、差分学习率、零权重衰减门控与热启动动力学](07_optimizer_lr_schedules_and_warmstart_dynamics.md) | 5B 骨干 vs 新辅助头差分学习率 (`aux_lr`)、1D 零初始化门控零权重衰减原理、视频先验余弦退火、实时浅/深层与三视角门控遥测 | `optimizer_groups.py`, `openwam_trainer.py`, `video_prior_schedule.py`, `aux_selfcheck.py` |
| **08** | [端到端单步训练 & 推理全链路 Tensor 追踪与实战 FAQ](08_end_to_end_code_walkthrough_and_faq.md) | 从 3 相机原始图到 32 步动作块全流程张量形状追踪、1-Frame FastInfer + P07 KV-Prefill 部署链路、实训/评测排障高频 FAQ | 全链路贯穿指南 |
| **09** | [测试期扩展（P07 批处理 Best-of-K 72× 提速）、因果探针与 Step-0 梯度标定](09_test_time_scaling_batched_kv_and_causal_probing.md) | 零拷贝 KV 广播实现批处理 Best-of-K（5B 骨干直降 72×）、Medoid 离群剔除、因果探针 P07 兼容原理、同种子精确梯度差分标定法 | `aux_verifier.py`, `aux_probe.py`, `calibrate_aux_loss_scale.py`, `mot_driver.py` |
| **10** | [异步去噪调度、P07 KV 预填等价性与单卡 32GB 闭环部署工程](10_async_denoising_schedules_and_closed_loop_control.md) | `sync` / `video-lead` / `action-lead` 异步去噪与 P07 KV 预填严格零误差等价证明、RTX 5090 `bf16` 实测（`35.0 Hz / 2.31×`）、`--offload-text-encoder` 省 11 GB 显存实现单卡闭环评测与 4×5090 训练预算 | `denoise_schedule.py`, `engine.py`, `server.py`, `encode.py`, `robotwin_gemo_from_b0_5090.yaml` |
