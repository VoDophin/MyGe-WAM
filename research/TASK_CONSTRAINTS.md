# MyGe-WAM 长线任务约束与治理规范 (TASK_CONSTRAINTS.md)

> 定位：配合 [CHARTER.md](CHARTER.md)（顶层安全原则），定义长达数周/数月的跨波次研发中，**每一类任务的具体边界、准入门禁、止损条件（Kill Criteria）、代码分级权限与版本追溯规范**。
> 原则：**宁可慢一点、每一步可复现、可归因，绝不盲目堆代码或盲目烧卡。**
> **L0 存储铁律（严禁越界！）**：
> 1. **任何远程 GPU 主机（含 `lyouyou` / `172.30.1.244`）**：可使用 GPU，但**绝对禁止写入 `/`、`/tmp`、`$HOME`（`/home/<user>`）**；一切代码、缓存（`TMPDIR/HF_HOME/TORCH_HOME/PIP_CACHE_DIR/XDG_CACHE_HOME/TRITON_CACHE_DIR/TORCHINDUCTOR_CACHE_DIR/WANDB_DIR/PYTHONPYCACHEPREFIX`）、日志、权重、输出全部严格放在 `/data/<user>/...`（如 `/data/liujiarui/myge_wam/`）！严禁修改他人目录（如 `/data/ganzhiwen` 仅只读复用共享资产）。
> 2. **绝对禁止 kill 别人起的进程（严禁越界！）**：严禁对任何非本任务记录 PID 的进程执行 `kill` / `pkill` / `killall`；严禁抢占他人正在使用的 GPU（启动前必须核对 `nvidia-smi` 空闲卡与进程数 = 0）。
> 3. **Windows 本机**：所有大数据集统一放在外置硬盘 `E:\Data` 目录下。

---

## 一、四级阶段门禁（Stage-Gate 准入与退出约束）

任何新想法、新模块、新训练臂都必须按顺序通过以下四级门禁，**严禁跳级**：

| 门禁 | 名称 | 运行环境 | 必须满足的退出条件（Exit Criteria） | 谁来签收 |
|---|---|---|---|---|
| **Gate 0** | 本地架构与契约验证 | Windows 本机（CPU） | 1. 符合 `R1` 关闭路径位一致原则（`enable=false` 时 0 新增参数/计算）；<br>2. 新增 CPU 单元测试覆盖前向、反向梯度路由、边界报错；<br>3. `scripts/verify_local.py` 100% 通过；<br>4. 在 `PROPOSALS/` 有对应假设与消融定义。 | Agent 自主签收并提交至 `agent/autonomous` |
| **Gate 1** | 云端/单卡冒烟与梯度标定 | Google Cloud / Colab 或单卡 GPU | 1. `pytest tests/ -q` 全量 0 失败；<br>2. 跑通 50–200 步真实数据冒烟，无 NaN/OOM；<br>3. 跑完 `calibrate_aux_loss_scale.py`，固定 `loss_scale`；<br>4. 教师 preflight 通过（确定性、输出分布合理、教师耗时 ≤ 单步总耗时 50%）。 | Agent 提交报告 → 人类白天确认 |
| **Gate 2** | 受控全量训练与配对评测 | 授权 GPU 集群（云端或后续授权的实验室节点） | 1. 在 5k 步通过**早停健康检查**（见第三节）；<br>2. 严格同预算跑满（统一 30k 步、`both`、`bs=16`、`seed=42`）；<br>3. 完成 ID（`demo_clean`）+ OOD（`demo_randomized`）配对评测，用 `analyze_robotwin_repr.py` 输出 McNemar `p-value` 与能力拆解报告。 | 人类审核结果并录入 `LEDGER.md` |
| **Gate 3** | 上游回馈准入（PR to `KarasuAk1/vla-repr`） | 干净分支 `pr/<topic>` | 1. 仅包含通用 Bugfix 或经 Gate 2 实证有效的新模块（不含 `research/` 内部草稿与个人笔记）；<br>2. 最小 diff、无硬编码个人路径、全量测试通过；<br>3. 经人类实机复测确认无回退。 | **必须人类手动测试并批准后提交** |

---

## 二、代码与文件分级修改约束（Code Zone Governance）

为了避免长线迭代中把稳定的 OpenWAM 基座改坏，将仓库划为三个权限区：

### Zone A — 自由迭代区（Agent 夜间可自主新建/修改，Gate 0 过即提交）
- `research/**`（路线图、账本、文献综述、提案、实验报告、波次日志）
- `scripts/analyze_*.py`, `scripts/calibrate_*.py`, `scripts/probe_*.py`, `scripts/verify_local.py`
- `openwam/model/architectures/dual_system/{gemo,multiview,rope}_*.py`（新增独立实验模块，默认关闭）
- `openwam/model/video_backbone/multiview_canvas.py` 等独立插件
- `tests/test_*.py`（新增测试，禁止删除或弱化已有测试断言）

### Zone B — 受控修改区（Agent 可修 Bug 或加 opt-in 开关，必须保 `R1` 且在 `HANDOFF.md` 标红说明）
- `openwam/model/architectures/dual_system/{depth_group,flow_group,dino_group,joint_self_attn,mot_driver}.py`
- `openwam/model/architectures/base.py`
- `openwam/model/video_backbone/{da3,flow,dinov3}_teacher_port.py`
- `configs/model/{depth,flow,dino}_group.yaml` 及 `scripts/run_*_group.sh`
- **硬性约束**：不得破坏已有默认参数兼容性，不得改变已有测试契约；所有新行为优先通过显式配置开关（如 `normalize_targets`, `rope_mode`, `per_view_canvas`）启用。

### Zone C — 冻结/红线区（未经人类在 `HANDOFF.md` 明确授权，夜间禁止修改）
- `openwam/dataloader/**` 核心数据读取逻辑与归一化统计契约（避免污染 B0/LV0/Flow/DINO 的历史可比性）
- `openwam/deploy/**` 生产部署协议与 `benchmarks/**` 评测评分逻辑（严禁改评测标准！）
- `openwam/train/openwam_trainer.py` 核心优化器/DeepSpeed 调度逻辑（除非修明确崩溃 Bug）
- `main` 分支历史、个人文件 `结论.md`、任何凭据/秘钥文件

---

## 三、算力、额度与早停止损约束（Budget & Kill Criteria）

### 3.1 Agent 夜间波次约束（45 分钟工作单位 + 满额利用 + 零丢失容错）
- **45 分钟标准工作单位（不提前收尾）**：每次定时唤醒（锚点 **01:30** / **06:30**）先读取本机实时时钟记下 `T_start`，持续按优先级从 `LEDGER.md` 拉取或按 `ROADMAP.md` / `EXPERIMENT_PLAN.md` 拆解高价值任务滚动执行，**在累计耗时未满 45 分钟前不得主动结束波次**；做满一个 45 分钟单位后，若仍处于夜间窗口（`01:30–07:30`）且仍有高价值工作，直接滚入下一个 45 分钟工作单位，直到自然触及额度上限或达到 07:30 晨间交接点。
- **单步强制原子落盘（防断电丢失）**：每完成 **1 个** 原子子任务（例如 1 个模块 + 对应单测），必须**立刻**读取当前时钟、跑 `scripts/verify_local.py` → 更新 `LEDGER.md` / `CONTEXT.md` / `HANDOFF.md` / `logs/` → `git commit`（并 `push`），然后再开下一个任务。这样即使在第 N 个任务中途额度耗尽，前 N-1 个任务已 100% 落盘验证，下一波定时唤醒可直接无痛续跑。
- **禁止空转或水代码**：严禁为了凑满 45 分钟而写低价值重复代码；优先顺序为：**云端真实实验/测试验证 > 主干集成与回归修复 > 代码库深度 Bug 审计 > 文献精读与新提案 > 自动化评测/论文图表工具**。

### 3.2 GPU 训练早停止损规则（Kill Criteria — 省下无效卡时）
所有进入 Gate 2 的训练实验，必须在 **Step 2,000** 与 **Step 5,000** 强制检查健康度，触发任意一条即**立刻止损排查，禁止硬跑满 30k/60k**：
1. **DINO / 几何蒸馏坍缩**：Step 2k 后 `pred_std_min < 0.05` 或 `ln_collapse_ratio < 0.20` 或 `cos < 0.15` 停滞不涨；
2. **光流头未学到信号**：Step 2k 后 `flow_epe >= 0.95 * flow_zero_baseline`（连预测全零都打不过）；
3. **动作流明显退化**：Step 5k 时 `loss_action` 比同阶段 `A0` / `B0` 高出 **> 20%** 且无收敛趋势（说明辅助损失梯度过大或特征干扰了主干）；
4. **数值与速度异常**：出现持续 NaN/Inf、`grad_norm` 连续 100 步触顶裁剪、或单步耗时超过 B0 的 **1.6×**（除非显式标记为探索性重型架构）。

---

## 四、实验可复现与命名追踪约束

1. **统一 Run ID 命名格式**：
   ```
   <stage>-<arm>-<tag>-<variant>-s<steps>-seed<seed>-<short_sha>
   示例：S1-LV1Depth-fixedNoise-both-s30k-seed42-a1b2c3d
   ```
2. **每次正式实验必须归档 5 要素**（写入 `research/reports/experiment_registry.csv`）：
   - `run_id`、`git_sha`、完整 hydra overrides 命令；
   - 训练数据 `variant`、总步数、全局 batch size、实际 `loss_scale`；
   - `ckpt_sha256` 校验值与存放机器/云端路径；
   - ID (`demo_clean`) 与 OOD (`demo_randomized`) 评测 tag、成功率、95% CI、推理延迟（ms/chunk）；
   - 与 `B0` 和 `A0` 的配对 McNemar `p-value`。
3. **反偏倚原则**：
   - 任何时候不得只挑赢的任务汇报；必须同时汇报 50 任务全量均值、能力分组均值、以及最差 5 个任务（worst-5 failure analysis）。
   - 任何超参调优只能在 10 任务验证子集（见实验方案）上进行，50 任务全量只在冻结方案后跑最终报告。

---

## 五、人机协作仲裁规则（Daytime ↔ Nighttime Protocol）

- **白天人类优先权**：每晚唤醒第一步读 `HANDOFF.md`。只要你在 `## Human Notes` 写了指令、否定某个方向或改了代码，Agent 必须无条件先对齐你的变更，再调整 `LEDGER.md`。
- **需要人类拍板的 4 类事项**（Agent 只能写提案并在 `HANDOFF.md` 标明选项，不得擅自执行）：
  1. 接入/操作实验室 GPU 服务器；
  2. 修改 Zone C 文件或向 `KarasuAk1/vla-repr` 提交 PR；
  3. 启动单次超过 **10 GPU-hours** 的正式训练；
  4. 改变论文主线叙事或废弃已规划的实验 Stage。
