# 知识精讲 08：端到端单步训练 & 单步推理全链路 Tensor 形状追踪与实战 FAQ

> 读完这一篇，你可以闭着眼睛在脑子里走完 `MyGe-WAM` 从「原始 3 相机图片」到「32 步动作轨迹输出」的每一个函数调用与每一个张量维度！

---

## 1. 一条训练样本（Step）的全链路张量流追踪（GeMo-WAM `lv1` + P02 + P07/P08）

假设 `batch_size = B`，RoboTwin 3 相机窗口为 `9` 帧（经 `video_stride` 后），动作块长度 `T_a = 32`（`action_dim = 20` 或统一动作空间 `80`）：

### 阶段 A：数据预处理与冻结教师目标提取（`BaseWAMArchitecture.prepare_inputs` → `compute_loss`）
1. **多视角拼接画布**：[multiview.py](file:///d:/vla-repr-main/openwam/dataloader/transforms/multiview.py) 将 3 路相机拼成 `384 × 320` 的 L-Canvas：
   - `all_frames`: `B` 个 9 帧 RGB 序列 `(H=384, W=320)`；
   - Wan VAE 编码视频潜变量：`input_latents` 形状 `(B, 48, T_lat=9, 24, 20)`，首帧条件 `first_frame_latents` 形状 `(B, 48, 1, 24, 20)`；
   - 文本编码器 UMT5：`context` 形状 `(B, L_text, 4096)`；本体状态 `proprio` 形状 `(B, D_state)`。
2. **提取冻结教师输入**（[base.py:1187-1189](file:///d:/vla-repr-main/openwam/model/architectures/base.py#L1187-L1189)）：
   - `depth_group_pixels`: 末帧 `(B, 1, 3, 384, 320)`；
   - `flow_group_frames`: 全窗口 `(B, 9, 3, 384, 320)`。
3. **冻结教师前向（先于学生计算，Fail-Fast）**（[joint_self_attn.py:614-670](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/joint_self_attn.py#L614-L670)）：
   - 开启 `per_view_canvas=True` 后，[multiview_canvas.py](file:///d:/vla-repr-main/openwam/model/video_backbone/multiview_canvas.py) 把 `384×320` 拆成 `head (256×320)` + `left (128×160)` + `right (128×160)`（LIBERO-Plus 自动跳过 `right` 黑块，省 33.3% 算力）；
   - **DA3** 输出 4 层 `[(B, 480, 2048) × 4]`（若开 P06 `temporal_keyframe_indices=(4,8)`，额外提取 $t=4$ 关键帧）；
   - **CoTracker3** 输出 `tracks (B, 9, 480, 2)` + `visibility (B, 9, 480)` → 转为 `FlowTargets`（`2K=8` 通道；若开 E3.3 `use_pseudo_3d_flow=True`，结合深度图升维为 `3K=12` 通道 `(dx, dy, dlog_z)`）。

### 阶段 B：加噪与 30 层 MoT 联合前向（`DualSystemSelfAttnArchitecture.forward`）
4. **Flow Matching 线性加噪**（[base.py:1373-1406](file:///d:/vla-repr-main/openwam/model/architectures/base.py#L1373-L1406)）：
   - 视频潜变量加噪（并把第 0 帧覆盖回干净 `first_frame_latents`）；
   - 动作块加噪得到 `noisy_actions (B, 32, D_a)` 及目标速度场 `action_target = eps - actions`。
5. **Video Patchify 与 480 辅助查询注入**（[depth_group.py:678-757](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/depth_group.py#L678-L757)）：
   - Wan2.2 2×2 patchify：`24×20` 潜变量 → `12×10 = 120` token/帧；
   - `lv1` 训练态：`vstate.hidden_states` 形状 `(B, 9×120 = 1080, 3072)`；
   - 拼入 480 个辅助查询 token → `vstate.hidden_states` 变为 **`(B, 1080 + 480 = 1560, 3072)`**；
   - [spatial_query_rope.py](file:///d:/vla-repr-main/openwam/model/video_backbone/wan/spatial_query_rope.py) 为 480 槽位生成连续 3D 复数 RoPE `(f=1.0, h_k, w_k)` 拼到 `vstate.rope_freqs`；`time_mod` 同步扩展至 `1560`。
6. **30 层 MoT 联合自注意力循环**（[mot_driver.py:410-515](file:///d:/vla-repr-main/openwam/model/architectures/dual_system/mot_driver.py#L410-L515)）：
   - 每层 `l = 0..29`：视频/辅助侧 `pre_attn` → `(Q_v, K_v, V_v)`，动作侧 `pre_attn` → `(Q_a, K_a, V_a)`；
   - 按 `build_depth_group_attention_mask`（含 P07 `aux_sees_action`、P08 `aux_injection_start_layer`、Flamingo-MoT `action_aux_residual_gate`）执行联合 SDPA；
   - 在 `l ∈ {14, 19, 24, 29}` 收集 `depth_group_collector[l] = vstate.hidden_states[:, 1080:, :]`（形状 `(B, 480, 3072)`）。
7. **读出与总损失反传**：
   - `GeMoGroupStream.predict` 将 4 层 `(B, 480, 3072)` 分别投影到 DA3 (`2048`) 和 Flow (`8` 或 `12`)；
   - `extract_depth_group_tokens` 剥离 480 槽位，恢复纯视频 `1080` tokens 进 `vb.finalize`；
   - 总损失：$\mathcal{L} = \lambda_{\text{vid}}(t)\mathcal{L}_{\text{vid}} + \lambda_{\text{act}}\mathcal{L}_{\text{act}} + \lambda_{\text{gemo}}\mathcal{L}_{\text{gemo}}^{\text{EMA}}$；
   - 反向传播经 [optimizer_groups.py](file:///d:/vla-repr-main/openwam/train/utils/optimizer_groups.py) 差分学习率（`video_lr`, `action_lr`, `aux_lr`）更新，1D 门控标量豁免权重衰减（`wd=0.0`），同时 `collect_aux_gate_telemetry` 实时记录浅/深层与三视角门控开度。

---

## 2. 一次实时机器人推理（10 步去噪）的极致快路径追踪（1-Frame FastInfer + P07 KV-Prefill）

当部署服务端 [server.py](file:///d:/vla-repr-main/openwam/deploy/server.py) 收到一帧多相机 PNG 观测：
1. `ObsPreprocessor` 拼出 `384×320` L-Canvas → Wan VAE 编码干净首帧 `first_frame_latents (1, 48, 1, 24, 20)`；
2. 进入 `BaseWAMArchitecture.generate(..., decode_video=False, use_aux_kv_prefill=True)`：
   - **进入循环前（仅执行 1 次！）**：`prefill_aux_kv` 把视频收缩到 1 帧（`120` tokens，timestep 钉死 `0`）+ `480` 辅助槽位（`inference_noise_mode="fixed"`）= **`600` tokens**，跑 1 遍 30 层 Wan2.2-5B 骨干，缓存 30 层 `(K_l, V_l)` 到 `AuxKVCache`；
   - **10 步欧拉去噪循环内（0 次 Wan2.2-5B 骨干前向！）**：每步仅对 `32` 个动作 token 跑轻量 ActionDiT（`forward_action_with_kv_cache`），按 `P08`（浅层跳 aux）与 Flamingo 门控查询缓存 KV；
3. 反归一化 + 二值夹爪投影 → 返回 `(32, D_a)` 物理动作块（单 chunk 5B 骨干计算量比 B0 降低 **18.0×**，总注意力降低 **22.0×**，数值误差 **`0.0`**！）。

---

## 3. 实战高频 FAQ（实训/评测排障速查）

1. **Q：为什么 `finetune_ckpt_path` 从 `B0` 热启动新辅助流不会报错，而部署漏权重会报错？**
   - A：我们在 [ckpt_model_loader.py](file:///d:/vla-repr-main/openwam/train/utils/ckpt_model_loader.py) 仅在 finetune 传了 `override_cfg` 时开启 `allow_missing_aux_stream=True`（且仍严格禁止遗漏任何主干/动作键）；部署加载器 [model_loader.py](file:///d:/vla-repr-main/openwam/deploy/model_loader.py) 永远保持 `strict=True`。
2. **Q：为什么 `flow_group.yaml` 里 `inference_noise_mode: "off"` 必须加双引号？**
   - A：YAML 1.1 规范会把无引号的 `off` 解析成 Python 布尔 `False`！我们在 `DepthGroupQueryStream` 里做了容错，同时在 `verify_local.py` 与 `patch_ckpt_inference_noise.py` 强制加引号。
3. **Q：怎样在不重训的前提下快速验证一个已有 checkpoint 的 `step / fixed / off` 推理噪声敏感度？**
   - A：直接用 [patch_ckpt_inference_noise.py](file:///d:/vla-repr-main/scripts/patch_ckpt_inference_noise.py)（自带 `.bak` 备份、`--dry-run` 与 `--restore`）或一键跑 [run_stage0_eval_sweep.sh](file:///d:/vla-repr-main/scripts/run_stage0_eval_sweep.sh)。
4. **Q：训练跑了 2,000 步怎么判断有没有悄悄坍缩或光流头没接通？**
   - A：运行 `python scripts/stage1_watchdog.py --log <jsonl>`——自动检查 `NaN/Inf`、`pred_std_min < 0.05`、`ln_collapse_ratio < 0.15`、`flow_epe >= 0.98 * zero_baseline` 与动作损失恶化，触发熔断返回退出码 `2`。
5. **Q：什么时候开 `action_aux_residual_gate=true` vs `aux_injection_start_layer=14`？**
   - A：从零/Wan2.2 训 30k 步两者可独立做消融；**从已收敛 `B0` 热启动 5k–10k 步时强烈推荐开启 `action_aux_residual_gate=true` + `aux_lr=1e-4` + `aux_gate_zero_wd=true`**（实测 EXP-005 第 0 步扰动严格 `0.0000000` 且首步梯度强劲）。
