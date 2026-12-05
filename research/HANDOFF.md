# Human ↔ Agent Daytime/Nighttime Handoff Inbox

> **How to use this file**:
> - **Human (Daytime)**: Write any feedback, edits you made, GPU test results, priorities, or approvals under `## Human Notes (Daytime)` below.
> - **Agent (Nighttime)**: Reads this file FIRST at the start of every wave, acts on Human Notes, clears resolved items into `research/LEDGER.md`, and appends concise morning updates + decisions needed under `## Agent Morning Summary` and `## Pending Questions for Human`.

---

## Human Notes (Daytime)
*(请白天直接在这里写你的意见、改动说明、云端/实验室测试结果或新想法)*

- 2026-12-02: 建立共用仓库 `https://github.com/VoDophin/MyGe-WAM`，由 Agent 夜间主力推进，白天由人 review/测试后再视情况合入上游 `KarasuAk1/vla-repr`。前期先用本地 + 云端方案，实验室服务器待评估安全后再开放。
- 2026-12-03 23:44: **正式授权 GPU 主机 `Host lyouyou` (`HostName 172.30.1.244`, `User liujiarui`)**，并立下 **L0 绝对红线（严禁越界）**：对于用户提供的任何 GPU 主机，可以使用里面的 GPU，**但绝对禁止写入根目录 `/`、`/tmp` 目录和自己的 `$HOME` 目录（`/home/liujiarui`），一切文件、代码、缓存、临时文件与输出必须严格放在 `/data/` 目录下！**
- 2026-12-03 23:46: **Windows 本机大数据集存储红线**：本机所有大数据集统一放在外置硬盘 `E:\Data` 目录下。
- 2026-12-03 23:52: **L0 进程安全绝对红线（严禁越界！）**：**绝对禁止 kill 别人起的进程**（禁用 `pkill`/`killall`，仅管理自己在 `/data/liujiarui/myge_wam/pids/` 记录的进程，且只使用 `nvidia-smi` 确认 0 进程空闲的 GPU，**同时使用空闲卡上限 4 张**）。

---

## Pending Questions for Human (需要你白天确认的事项)

1. **`lyouyou` (`172.30.1.244`) 网络路由被本机 Mihomo TUN 截获（需放行局域网网段）**：
   - `2026-12-04 09:57` 实测 `Test-NetConnection 172.30.1.244 -Port 22` 显示流量走到了 `InterfaceAlias: Mihomo (198.18.0.1)`，导致 SSH 在 `banner exchange` 超时；
   - **恢复方式**：在 Mihomo 配置中将 `172.30.0.0/16` 设为 `DIRECT` / 加入 TUN `route-exclude-address`，或恢复直连实验室网络后即可立即恢复全自动 GPU 执行。
2. **首次 GitHub 推送（可选）**：本机 `MinGit 2.56.1` 已安装至 `C:\Users\26948\AppData\Local\Programs\MinGit\cmd`，有空运行一次 [scripts/init_myge_wam_git.ps1](../scripts/init_myge_wam_git.ps1) 完成 GitHub 鉴权推送即可同步 `VoDophin/MyGe-WAM`。

---

## Agent Morning Summary (Latest Work Unit — WU-8, 2026-12-04 00:00–09:58)

1. **首次真实 NVIDIA RTX 5090 (32 GB, SM 12.0, `bf16`) GPU 全量实证完成（[rtx5090_gpu_verified.json](reports/rtx5090_gpu_verified.json) + [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)）**：
   - 在 `lyouyou` 单张空闲 RTX 5090（`GPU 5`）上跑通 **`262 / 262` 全量 PyTorch 回归测试**；
   - **`GPU-EXP-001`**：`GeMo + P07 1-Pass KV-Prefill` 实测 **`28.57 ms` (`35.00 Hz`)**，较 `B0 (66.12 ms)` 提速 **`2.31×`**、较 `GeMo_FastInfer (59.10 ms)` 提速 **`2.07×`**，且 `max_abs_diff = 0.0`；
   - **`GPU-EXP-002`**：RTX 5090 CUDA 上传统零门控 Softmax 分母稀释 L2 扰动高达 `8.303`，**Flamingo-MoT 残差门控 Step-0 扰动严格为 `0.0`** 且梯度正常回传（`0.000627`）；
   - **`GPU-EXP-003`**：Wan2.2 真实 `spatial_3d` RoPE 较 `1d` RoPE 余弦对齐提升 **5.23×（`0.1537 → 0.8043`）**、MSE 降 **55.5%**；
   - **`EXP-015 / EXP-016`**：部署端批处理 Best-of-4 实测提速 **`4.76×`**（200 轮多峰离群拒绝率 `99.5%–100%`）；异步去噪（`video-lead` / `action-lead`）+ P07 KV-Prefill 严格 **`0.0` 误差**（提速 `1.76×`）。
2. **两大 32 GB RTX 5090 关键系统突破（直接解锁单卡评测与 4 卡 5B 热启动训练）**：
   - **单卡 32 GB RoboTwin 2.0 闭环评测**：新增 `--offload-text-encoder`（[engine.py](../openwam/deploy/engine.py), [encode.py](../openwam/model/video_backbone/wan/encode.py), [server.py](../openwam/deploy/server.py)），将 11 GB UMT5-XXL 卸载到 441 GiB 主机内存并复用 `prompt_embed_cache`，服务端显存 `24.4 GB → ~13.5 GB`，单张空闲 5090 即可同卡跑 `Server + SAPIEN`；
   - **免重下 25 GB Wan2.2 的 `B0 → GeMo-WAM` 4×5090 训练链路**：升级 [pipeline_builder.py](../openwam/model/video_backbone/wan/pipeline_builder.py) 支持直接从 `components` 构建骨干并用 `B0`（`checkpoint_step_14000.safetensors`）热启动，完成 4×5090 ZeRO-2 CPU-Offload 配置 [robotwin_gemo_from_b0_5090.yaml](../configs/experiment/robotwin_gemo_from_b0_5090.yaml) 与一键启动器 [run_lyouyou_train_gemo_from_b0.sh](../scripts/run_lyouyou_train_gemo_from_b0.sh)。
3. **`lyouyou:/data/liujiarui/myge_wam/` 预下载完成第一批实训资产（严格零写入 `/`, `/tmp`, `$HOME`）**：
   - 冻结教师 `DA3METRIC-LARGE`（`1.3 GB`）与 `CoTracker3 scaled_offline.pth`（`98 MB`）已就绪；
   - RoboTwin 2.0 `aloha-agilex_clean_50` Dev-10 + `put_bottles_dustbin` 共 **11 任务 550 条专家轨迹（`8.8 GB` 解压完毕）** 已就绪并软链对齐 `B0` 同款 `normalization_stats.npy`；
   - 知识精讲扩充至 **10 篇**（新增 [10_async_denoising_schedules_and_closed_loop_control.md](KNOWLEDGE_NOTES/10_async_denoising_schedules_and_closed_loop_control.md)）。
4. **当前阻塞（仅此一项）**：`09:54` 后本机 `Mihomo` TUN 截获了 `172.30.1.244:22`，导致 SSH banner 超时。一旦恢复 `lyouyou` 直连，我将自动续下剩余 39 任务 `clean_50`、完成 `da3`/`co-tracker` 源码克隆，并第一时间在空闲 5090 上开跑 Stage 0 闭环评测与 Phase-3 `B0 → GeMo-WAM` 实训。

---

### Previous Summary (WU-6, 2026-12-03 19:16–19:48)

1. **已按要求取消旧定时任务，切换为全天 45 分钟连续推进模式**。
2. **深度审计 #14–#16 抓并修复 3 个真实运行时 Bug（`W15-1`）**：
   - 修复 [calibrate_aux_loss_scale.py](../scripts/calibrate_aux_loss_scale.py) 在 `lambda_action=0` 时触发 `noisy_actions=None` 跳过辅助流导致的第 0 步致命崩溃（改用同种子精确梯度差分法 `g_aux = g_joint - g_act` 并补齐 `gemo/vjepa` 5 路支持）；
   - 修复 [aux_probe.py](../openwam/model/architectures/dual_system/aux_probe.py) 在 P07 矩形 KV-Prefill 下漏录注意力层的问题，以及 [probe_aux_reliance.py](../scripts/probe_aux_reliance.py) 在 `GeMo-WAM` 快速推理下的 `s_video_future` 偏移。
3. **新突破：P07 批处理 Best-of-4 零拷贝 KV 广播（`W15-2` / `EXP-013`）**：
   - 单帧 Prefill 缓存的 30 层 `(K_l, V_l)` 零拷贝 `expand(K,-1,-1)` 并行跑 `K=4` 条 10 步动作去噪 + 鲁棒中位数 Medoid 离群剔除；
   - **EXP-013 实测**：`412.45ms → 73.88ms`（**实测 `5.58×` 墙钟提速！**），与串行 4 次数值误差仅 **`2.4e-7`**，5B 骨干理论算力比 B0 Best-of-4 直降 **`72.0×`**！
4. **全量验证与文档更新（`260/260 PASS` + `EXP-012..014`）**：
   - `myge-wam-gate1-cpu` 实测 **`260 passed, 0 failed`（8.56s）** 并立刻停机；`EXP-012`（因果探针）、`EXP-013`（批处理 Best-of-4）、`EXP-014`（Step-0 梯度标定）全部记入 [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)；
   - 知识精讲扩充至 **9 篇**（新增 [09_test_time_scaling_batched_kv_and_causal_probing.md](KNOWLEDGE_NOTES/09_test_time_scaling_batched_kv_and_causal_probing.md)）。

---

### Previous Summary (WU-5, 2026-12-03 15:22–15:40)

1. **真实预训练 DINOv2 (`EXP-010`) + 真实 Wan2.2 3D vs 1D RoPE 决定性实证 (`EXP-011`)**（已写入 [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)）：
   - **EXP-011（P02 3D 空间 RoPE 铁证）**：直接调用官方 `dit.py` 的 `precompute_freqs_cis_3d` + `rope_apply` `(22,21,21)`，在**零 `slot_pe` + 每步全新随机场景（杜绝死记硬背）**下，旧版 1D RoPE 60 步仅达 `cos = 0.1482`（MSE 降 2.9%），而我们的 **`wan_rope_spatial_3d` 飙升至 `cos = 0.6494`（+50.12 pp / 4.38×！）且 MSE 骤降 36.6%（`1.062 → 0.673`）**！
   - **EXP-010（真实 HuggingFace 预训练 `vit_small_patch14_dinov2.lvd142m`）**：实测真实层间 RMS 跨度 **33.3×**（`[0.030, 0.063, 0.175, 0.999]`），P0 修复将 `pred_std_min` 从 `0.4025` 提升至 **`0.9043`（+2.25×）**、`cos` 从 `0.3078` 提升至 **`0.3870`（+7.92 pp）**。
2. **三大系统级工程升级 + `EXP-008 / EXP-009` 实测（`254 passed, 0 failed`）**：
   - **P07 部署引擎接入（`W14-1`）**：将 `optimization.aux_kv_prefill` 与 `--aux-kv-prefill` 接入 `configs/deploy.yaml`、`engine.py`、`server.py`；
   - **P08 层选择性注入（`W14-2` / `EXP-008`）**：新增 `aux_injection_start_layer` 跳过浅层未监督噪声 token，`L_start=4` 使第 0 步动作扰动骤降 **-88.6%**，且与正式 `JointInferenceEngine` P07 KV-Prefill 全档保持 **`max_abs_diff = 0.0`**（实测提速 `1.49×–1.58×`）；
   - **LIBERO-Plus 跳黑块（`W14-3` / `EXP-009`）**：3 大冻结教师端口接入 `active_views=("head","left")`，冻结教师前向直接减少 **33.33%** 且右腕黑块特征严格为 `0.0` / `visible = 0`。
3. **知识精讲扩充至 6 篇（[KNOWLEDGE_NOTES/README.md](KNOWLEDGE_NOTES/README.md)）**：新增 [06_frozen_vision_teachers_da3_cotracker3_dinov3_vjepa.md](KNOWLEDGE_NOTES/06_frozen_vision_teachers_da3_cotracker3_dinov3_vjepa.md) 深度拆解四大冻结视觉教师。

---

### Previous Summary (WU-4, 2026-12-03 11:59–13:17)

1. **正式实验记录本已建立（[research/EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)）**：按时间顺序归档全部真实运行实验 `EXP-000`～`EXP-007`（含命令、硬件、种子、原始指标与根因分析，绝无虚构数据）。
2. **EXP-005 彻底攻克 EXP-001 的 Softmax 分母稀释（Flamingo-MoT 精确零休克残差门控）**：
   - 在 [mot_driver.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/mot_driver.py) 实现双分支解耦注意力 `SDPA(Q_a, [K_v, K_a]) + tanh(β_l)·SDPA(Q_a, K_aux)` 并接入全部 5 路 Spec；
   - 真实 PyTorch 实测：`none` 偏移 `0.0459` / `input_token_gate` 偏移 `0.0435` → **`flamingo_mot_exact_residual_gate` 偏移 `0.0000000`（绝对零休克！）**，且首步梯度 **`0.0928`**（比输入门控更强、零梯度消失），完全兼容 `use_gradient_checkpointing=True`。
3. **EXP-007 将 P07 `AuxKVCache` 接入 `BaseWAMArchitecture.generate()`**：
   - 10 步完整去噪轨迹（开启非零 Flamingo 门控）实测 **`max_abs_diff = 0.0`**，CPU 实测 `119.21ms → 71.92ms`（**1.66× 提速**）。
4. **云端真 PyTorch 回归与 VM 停机**：**`252 passed, 0 failed`（8.01s）**，`myge-wam-gate1-cpu` 已立刻停机；EXP-006（真实 Wan `precompute_freqs_cis_3d` + `rope_apply`）诚实记录了随机 `W_q, W_k` 45 步尚不足以体现预训练 3D RoPE 优势（留待 GPU Stage 2 预训练权重验证）。
5. **知识精讲扩充至 5 篇（[research/KNOWLEDGE_NOTES/README.md](KNOWLEDGE_NOTES/README.md)）**：新增 `04`（梯度检查点、Flamingo-MoT、部署引擎）与 `05`（严谨实验设计、McNemar 检验、2k/5k Watchdog）。

---

### Previous Summary (WU-3, 2026-12-03 10:56–11:43)

本轮 45 分钟工作单位已**按要求彻底暂停论文/LaTeX 写作**，100% 聚焦硬核架构创新、真实 PyTorch 机理对照实验、本机 Git 安装与核心知识精讲：

1. **核心算法突破（P07：因果观测辅助流 + 精确 1-Pass Aux-KV Prefill）**：
   - 修复 [mask_modes.py](file:///d:/vla-repr-main/openwam/model/architectures/utils/mask_modes.py) 硬编码 `aux -> action = True` 的训练期动作泄露，新增 `aux_sees_action` 开关及 [mot_driver.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/mot_driver.py) `AuxKVCache` / `prefill_video_aux_kv` / `run_action_with_cached_kv`（理论 **5B 骨干减负 18.0× / 单 chunk 总注意力提速 22.0×**）。
   - 同时将 **E3.3 伪 3D Scene Flow** 与 **P06 多关键帧 3D 几何** 全链路接入 [joint_self_attn.py](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/joint_self_attn.py)。
2. **云端真 PyTorch 实测全绿（`250 passed, 0 failed in 7.23s`）+ 4 组机理对照实验（[micro_exp_cpu_verified.json](reports/micro_exp_cpu_verified.json)，VM 已停机）**：
   - **M4 (P07 KV Prefill)**：**`max_abs_diff = 0.0`（绝对零误差等价）**，CPU 实测 `106.16ms → 70.50ms`（**1.51× 墙钟提速**）。
   - **M3 (DINOv3 $O(30)$ 防坍缩)**：`pred_std_min` 从 `0.4082` 提升至 **`0.8640` (+2.1×)**，`cos` 从 `0.7125` 跃升至 **`0.8460` (+13.35 pp)**。
   - **M1 (意外新发现！)**：仅将辅助输入 token 零初始化（`norm=0.0`），第 0 步动作仍有 `delta_l2=0.416` 扰动——因为 480 个零向量仍进入 Layer 0 AdaLN/偏置和 Softmax 分母！已锁定下一轮（`WU-4`）升级为 **Softmax-Logit 偏置零初始化门控** 以实现真正零扰动 B0 热启动。
3. **本机 Git 已安装完成**：已免 UAC 安装官方 `MinGit 2.56.1.windows.2` 至 `C:\Users\26948\AppData\Local\Programs\MinGit\cmd` 并写入用户 `PATH`（新开终端直接可用 `git`）。
4. **技术知识精讲系列（[research/KNOWLEDGE_NOTES/](KNOWLEDGE_NOTES/README.md)）**：完成 3 篇系统深度讲解（Flow Matching/MoT/KV Prefill、Wan2.2 3D RoPE/L-Canvas/3D Scene Flow、VICReg 坍缩/零初始化门控/因果探针/Best-of-K）。

---

### Previous Summary (WU-2, 2026-12-03 10:10–10:55)

本轮完整的 45 分钟工作单位（`W10-1`～`W11-7`，累计 **13 项里程碑**）已将 **全部 53 项非 GPU 科研与工程任务推进至 `100% DONE`**，仅剩 `G1-2`、`G1-3`、`G2-1` 三项纯 GPU 实验待算力解锁：

1. **云端真 PyTorch 复验再创新高（`247 passed, 0 failed in 6.79s`，VM 已立即停机）**：
   - 覆盖 P06 多关键帧 3D 几何演化（`temporal_keyframe_indices=(4,8)` + 帧间 Δ 损失）、E3.3 伪 3D Scene Flow（12 通道 `dx, dy, dlog_z`）、B0→Aux 热启动严格加载、梯度检查点 `use_gradient_checkpointing=True`、`vjepa_group`、`repr_gate`、以及全部上游 `depth/flow/dino` 套件。
   - `10:29` 复查 GCP `GPUS_ALL_REGIONS` 配额仍为 `0.0`（等待 Google 审批）；`myge-wam-gate1-cpu` 跑完测试已立刻停机（零闲置计费）。
2. **深度审计 #7 & #8 再抓并修复 2 个真实运行时 Bug**：
   - **B0→Aux 热启动崩溃修复（`W10-1`）**：`base.py` 与 `ckpt_model_loader.py` 在 `finetune_ckpt_path` 场景允许跳过新增 aux stream 权重（`allow_missing_aux_stream=True`），同时部署路径保持 `strict=True` 零妥协，为后续 5k–10k 步低成本热启动 GeMo-WAM 铺平道路。
   - **部署编译浪费与日志刷屏修复（`W11-4`）**：`joint_self_attn.py` 在启用任意 5 路 aux stream 时直接跳过无效的 MoT `torch.compile` 编译并消除每步 500×/episode 的 warning 刷屏；同时审计确认 `dit_cache.py` 已内置 `action_cos_sim` 守卫，在 1-frame 快速推理下安全无误跳。
3. **Track A / Track B / Stage 0–4 / Paper 端到端闭环彻底齐备**：
   - **模型与启动器**：`gemo_group.py` 同时支持 E3.3 伪 3D Scene Flow 与 P06 多关键帧 3D 几何（均严格满足 `R1` 默认零开销）；新增 [scripts/run_vjepa_group.sh](../scripts/run_vjepa_group.sh) 补齐 6 路训练启动器闭环。
   - **评测与效率**：新增 [scripts/run_stage0_eval_sweep.sh](../scripts/run_stage0_eval_sweep.sh)、[scripts/run_stage4_libero_plus_eval.sh](../scripts/run_stage4_libero_plus_eval.sh)、[scripts/analyze_libero_plus_repr.py](../scripts/analyze_libero_plus_repr.py)（LIBERO-Plus 7 扰动轴 + Paper Table 3 LaTeX + 精确 McNemar）、[scripts/benchmark_inference_latency.py](../scripts/benchmark_inference_latency.py)（理论验证 **3.10× MoT 注意力加速**）、以及统一进度看板 [scripts/build_experiment_dashboard.py](../scripts/build_experiment_dashboard.py) → [research/reports/DASHBOARD.md](reports/DASHBOARD.md)。
   - **论文骨架**：补全 [research/PAPER_DRAFT_SECTIONS.md](PAPER_DRAFT_SECTIONS.md)（§1–§5 + 复现性清单）并产出可编译 LaTeX 主稿 [research/paper/main.tex](paper/main.tex)。
4. **本地门禁与上游 PR 清洁度全绿**：`verify_local.py` **62 个 Python 文件编译 + 53 项本地/E2E 测试 + 30/30 文档** 全部通过，`check_upstream_pr_hygiene.py` **0 秘钥泄露 / 0 硬编码路径**。

---

### Previous Summary (WU-1, 2026-12-03 10:08)

本轮工作单位（`W7-1`～`W9-3` + `G1-2-cpu`）已完成**全代码主干集成、深度部署审计、云端真 PyTorch 复验、上游 PR 清洁度审计与论文初稿**：

1. **云端真 PyTorch 复验全绿（`G1-2-cpu DONE`，VM 已停机）**：
   - `myge-wam-gate1-cpu` 实测 26 个核心测试文件 **`174 passed, 0 failed`（6.60 秒）**，覆盖全部 5 路辅助流（`depth/flow/dino/gemo/vjepa`）、`repr_gate` 零初始化与梯度流、`set_dtype_device` 与全链路论文图表管道；跑完立刻停机（本轮花费 < \$0.001）。
2. **深度审计抓并修复 4 个真实运行时/多卡 Bug（`W7-3` & `W8-1`）**：
   - 修复 `base.py:639` `set_dtype_device` 遗漏 `gemo_group_stream` / `vjepa_group_stream`（根除多卡 DeepSpeed 第 0 步 NCCL 非法访存崩溃）；
   - 修复 `probe_aux_reliance.py` & `eval_best_of_k.py` 的调度器导入为官方 `openwam.deploy.denoise_schedule.make_schedule`；
   - 补全 `openwam_trainer.py` 的 `gemo_*`/`vjepa_*` 日志上报与 5 路统一启动自检 `aux_selfcheck.py`；
   - 逐像素核实 `multiview.py`（`top_h=256`, `half_w=160`）与 `multiview_canvas.py` 100% 像素级对齐。
3. **新增立即可用的科研与工程资产**：
   - Google Colab 一键 GPU Notebook：[research/notebooks/myge_wam_gate1_colab.ipynb](notebooks/myge_wam_gate1_colab.ipynb)；
   - E0.2 零重训推理噪声覆写/回滚工具：[scripts/patch_ckpt_inference_noise.py](../scripts/patch_ckpt_inference_noise.py)；
   - E3.3 伪 3D Scene Flow（`use_pseudo_3d_flow`）已接入 `GeMoGroupSpec`；
   - Gate-3 上游 PR 切片与秘钥零泄露审计：[scripts/check_upstream_pr_hygiene.py](../scripts/check_upstream_pr_hygiene.py)（`0 secrets, 0 hardcoded paths`）；
   - 论文核心资产：[research/references.bib](references.bib)、升级版 [research/LITERATURE.md](LITERATURE.md) v2、以及论文 Abstract / §1 Intro / §3 Method 与数学公式初稿 [research/PAPER_DRAFT_SECTIONS.md](PAPER_DRAFT_SECTIONS.md)。
4. **45 分钟工作单位定时任务已生效**：每日 `01:30` & `06:30` 常驻 cron 已更新为 45 分钟工作单位协议。下一步只差两件事即可进入真正 GPU 实验闭环：**本机装 Git 推送 `VoDophin/MyGe-WAM`** + **GCP `GPUS_ALL_REGIONS` 提额（或先用 Colab GPU Notebook 试跑）**！
