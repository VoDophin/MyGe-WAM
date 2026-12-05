# 10. 异步去噪调度、P07 KV 预填等价性与单卡 32GB 闭环部署工程

> 对应实现：[denoise_schedule.py](file:///d:/vla-repr-main/openwam/deploy/denoise_schedule.py)、[engine.py](file:///d:/vla-repr-main/openwam/deploy/engine.py)、[server.py](file:///d:/vla-repr-main/openwam/deploy/server.py)、[encode.py](file:///d:/vla-repr-main/openwam/model/video_backbone/wan/encode.py)、[run_lyouyou_stage0_shadow_eval.sh](file:///d:/vla-repr-main/scripts/run_lyouyou_stage0_shadow_eval.sh)
> 实证记录：[EXP-015 / EXP-016 / GPU-EXP-001..003](file:///d:/vla-repr-main/research/EXPERIMENT_LOG.md)、[rtx5090_gpu_verified.json](file:///d:/vla-repr-main/research/reports/rtx5090_gpu_verified.json)

---

## 1. 核心问题：为什么双模态（视频+动作）不一定同步去噪？

在联合 Flow-Matching 世界动作模型（WAM）中，视频与动作在 10 步去噪循环里默认使用**同步时间表（`denoise_mode=sync`）**：
$$t_{\text{vid}}(k) = t_{\text{act}}(k), \quad k = 0, \dots, N-1$$

但在机械臂操作场景里，物理因果常常是非对称的：
1. **Video-Lead（视频先清噪，动作后细化）**：让视频先快速形成清晰的未来接触目标与物体位姿（$t_{\text{vid}}$ 更快趋近 $0$），动作流在后半段读取几乎无噪的视觉未来表征；
2. **Action-Lead（动作先锁定粗轨迹，视频跟随细化）**：动作先给出粗略运动意图，视频再渲染细节。

`openwam/deploy/denoise_schedule.py` 通过三个参数精确刻画异步曲线：
- `lead_modality`: `"video"` 或 `"action"`；
- `variance_shift_alpha` ($\alpha \ge 1$)：通过 Esser 方差平移 $\tilde{t} = \frac{\alpha t}{1 + (\alpha - 1)t}$ 让领先模态在高噪声区更快收敛；
- `linear_offset` ($\delta \in [0, 1)$)：滞后模态延迟 $\delta$ 比例后再启动去噪。

---

## 2. P07 1-Pass Aux-KV Prefill 为何在**所有异步调度**下严格精确？

直觉上有人会担心：“如果 `denoise_mode=async` 下视频时间步 $t_{\text{vid}}(k)$ 与动作时间步 $t_{\text{act}}(k)$ 不同步，P07 的 1-Pass `[V_0 | Aux]` KV 缓存还能精确复现吗？”

**数学证明：严格等价（`max_abs_diff = 0.0`）！**
原因在于：
1. 在 `fast_inference_first_frame_only=True`（或仅缓存当前帧 $V_0$）+ `aux_sees_action=False` 下：
   - 第 0 帧条件视频 $V_0$ 始终处于**固定无噪时间步 $t_{V_0} = 0$**，不受去噪步数 $k$ 的 $t_{\text{vid}}(k)$ 调度影响；
   - 辅助表征流 `Aux` 的时间步由 `timestep_mode="zero"` 固定为 $0$，且注意力掩码严格禁止 `Aux` 和 $V_0$ 关注 `Action`；
2. 因此，无论动作流采用 `sync`、`async_video_lead` 还是 `async_action_lead`，也无论 `t_act(k)` 取任何值，每层 MoT 中 `[V_0 | Aux]` 的 $(K_l, V_l)$ 投影都**完全不依赖去噪步 $k$**！
3. 在 `EXP-016`（真实 `lyouyou` 环境，[rtx5090_gpu_verified.json](file:///d:/vla-repr-main/research/reports/rtx5090_gpu_verified.json)）实测验证：
   - `sync`：`90.63 ms → 63.32 ms`（`1.43×`，**`max_abs_diff = 0.0`**）；
   - `async_video_lead (α=2.0, offset=0.2)`：`92.16 ms → 52.37 ms`（**`1.76×`**，**`max_abs_diff = 0.0`**）；
   - `async_action_lead (α=2.0, offset=0.2)`：`91.00 ms → 64.06 ms`（`1.42×`，**`max_abs_diff = 0.0`**）。

---

## 3. RTX 5090 (32 GB) 真实 `bf16` 性能与显存画像

在 `lyouyou` 真实 NVIDIA GeForce RTX 5090（32 GB, SM 12.0, `torch 2.8.0+cu128`, `bfloat16`）实测（`GPU-EXP-001`）：
- `B0`（9 帧视频联合 10 步去噪）：`66.12 ms`（`15.12 Hz`）
- `LV1`（9 帧 + 480 aux 10 步）：`84.27 ms`（`11.87 Hz`，反而比 `B0` 慢 `27%`）
- `GeMo_FastInfer`（1 帧 + 480 aux 10 步）：`59.10 ms`（`16.92 Hz`，`1.12×` vs `B0`）
- **`GeMo_P07_KVPrefill`（1-Pass KV 预填 + 10 步轻量 ActionDiT）**：**`28.57 ms`（`35.00 Hz`！`2.31×` 快于 `B0`、`2.07×` 快于 `GeMo_FastInfer`，`max_abs_diff = 0.0`）**！

---

## 4. 单张 32 GB RTX 5090 同卡部署突破：`--offload-text-encoder`

### 4.1 痛点分析
在 `lyouyou` 的 32 GB RTX 5090 上，原版 OpenWAM `deploy.py` 占显存 **`24.4 GB`**，而 RoboTwin 2.0 SAPIEN 仿真器占 **`~7.0 GB`**，同卡相加 `31.4 GB + CUDA 上下文开销 > 32.6 GB` 直接 OOM，迫使原版评测脚本必须占满 2 张卡才能跑 1 个 worker。

但拆解这 `24.4 GB` 发现：
- Wan2.2-TI2V-5B DiT (`bf16`) ≈ `10.0 GB`
- ActionDiT + VAE + Aux Stream (`bf16`) ≈ `3.4 GB`
- **UMT5-XXL `text_encoder` (`bf16`) ≈ `11.0 GB`!!**

而在 RoboTwin 2.0 闭环评测中，**每个任务指令文本在 100 集、上万次动作 chunk 推理期间都是重复的**，且 `JointInferenceEngine` 已经自带 LRU `prompt_embed_cache`！

### 4.2 零精度损失解决方案
新增可选部署开关 `--offload-text-encoder true`（配置项 `optimization.offload_text_encoder`，默认 `false` 保持 `R1` 零回退）：
1. `JointInferenceEngine._init_optimizations()` 在模型加载完成后将 `video_backbone.text_encoder` 迁移到 CPU 内存（`lyouyou` 拥有 `503 GiB` DDR5 内存）并执行 `torch.cuda.empty_cache()`；
2. `openwam/model/video_backbone/wan/encode.py:encode_text()` 自动检测 `text_encoder` 所在设备：仅在 `prompt_embed_cache` 未命中（每个唯一 prompt 的第 1 次）时于 CPU 上编码文本并将 `(context, seq_lens)` 搬回 GPU 缓存；
3. 后续数千次闭环控制步 100% 命中 GPU 侧 `prompt_embed_cache`（**0.0 ms 延迟、0.0 数值误差**），而服务端常驻显存从 **`24.4 GB` 直降至 `~13.5 GB`**！
4. **工程收益**：
   - 仅需 **1 张空闲 32 GB RTX 5090** 即可稳定同卡运行 `Server (~13.5 GB) + RoboTwin SAPIEN (~7 GB) ≈ 20.5 GB < 32.6 GB`；
   - 在 4 卡空闲上限内，闭环评测并发度从 `2 workers` 直接翻倍至 **`4 workers`**！

---

## 5. 4×RTX 5090 (32 GB) 5B 训练显存预算设计

对应配置：[robotwin_gemo_from_b0_5090.yaml](file:///d:/vla-repr-main/configs/experiment/robotwin_gemo_from_b0_5090.yaml)
- **基础权重**：直接从 `B0`（`checkpoint_step_14000.safetensors`, `88.9%` `demo_clean`）热启动，搭配 `allow_missing_aux_stream: true` 与 Flamingo 残差零门控（Step-0 精确保持 `88.9%`）；
- **显存控制**：`zero_stage: 2` + `offload_optimizer_device: cpu`（把 `fp32` Adam 状态放到 441 GiB 主机内存）+ `use_gradient_checkpointing: true` + `bs=1/GPU × grad_accum=4 × 4 GPUs = effective bs 16`，单卡峰值显存压在 **`~18–20 GB / 32.6 GB`**，安全适配 4×RTX 5090。
