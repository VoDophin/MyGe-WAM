# vla-repr：四服务器代码合并说明

> 合并日期：2026-11-17
> 目标仓库：https://github.com/KarasuAk1/vla-repr

## 1. 合并基线

**pro6000 `/data/ganzhiwen/OpenWAM-dino`（526 个代码文件）**，理由：它是唯一同时包含四条辅助臂（base / depth / flow / dino）的版本，是其他三台机器的超集。

## 2. 模块划分（合并后保留的目录结构）

```
vla-repr/
├── openwam/
│   ├── model/
│   │   ├── architectures/
│   │   │   ├── base.py                     # 骨架：prepare_inputs / compute_loss / set_dtype_device
│   │   │   └── dual_system/
│   │   │       ├── joint_self_attn.py      # MoT 主干 + aux 分派（含 inference_noise_mode）
│   │   │       ├── mot_driver.py
│   │   │       ├── depth_group.py          # 深度组 spec/stream/readout
│   │   │       ├── depth_group_loss.py     # DA3 教师 + cos/LN-MSE
│   │   │       ├── flow_group.py           # 光流组 spec/stream/EPE 损失
│   │   │       └── dino_group.py           # DINOv3 语义组（含 VICReg 防塌缩）
│   │   ├── video_backbone/
│   │   │   ├── da3_teacher_port.py         # 来自 WSA（a800/5090 参考实现）
│   │   │   ├── flow_teacher_port.py        # CoTracker3 教师
│   │   │   └── dinov3_teacher_port.py      # DINOv3 教师（timm 非 gated 权重）
│   │   └── ...
│   ├── train/
│   │   ├── openwam_trainer.py              # 训练循环（lambda_flow / lambda_dino 透传）
│   │   └── utils/training_utils.py         # 指标聚合（flow_ / dino_ 前缀）
│   ├── dataloader/
│   └── utils/
├── configs/
│   ├── train.yaml                          # 含 lambda_3d / lambda_flow / lambda_dino
│   ├── model/
│   │   ├── depth_group.yaml
│   │   ├── flow_group.yaml
│   │   └── dino_group.yaml
│   └── dataloader/
├── benchmarks/                             # 评测桥接（ebench / libero 等，来自 pro6000 base）
├── docker/                                 # 离线镜像工具（来自 pro6000 base）
├── assets/                                 # 文档与使用说明资源（来自 pro6000 base）
├── scripts/
│   ├── train.py                            # hydra 入口
│   ├── run_depth_group.sh / run_flow_group.sh / run_dino_group.sh
│   └── flow_smoke_gate.py
└── tests/
    ├── test_depth_group_runtime.py
    ├── test_flow_group.py / test_flow_group_integration.py
    └── test_dino_group.py
```

四个模块通过**同一套 aux_stream 骨架**共存：480 个 query token（24×20 网格），注入 DiT 第 14/19/24/29 层读出，四臂互斥（`enable` 开关 + 互斥校验），由 `training.lambda_{3d,flow,dino}` 选择激活哪一路。

## 3. 各服务器差异如何处理

| 来源 | 状态 | 处理 |
|---|---|---|
| **pro6000 / `OpenWAM-dino`** | 四臂齐全的基线（526 文件），含 flow/dino 全部模块与 21 个新增测试 | **直接作为基线**；另从 pro6000 `OpenWAM` 补齐 `benchmarks/`、`docker/`、`assets/` 及根目录支撑文件（`Makefile` 等），使全量测试可收集 |
| **5880 / `OpenWAM-dg`** | 部署/评测版，比基线**多** `inference_noise_mode`（固定噪声/逐步噪声/关闭三种推理模式） | 把 4 个文件的该补丁**合入基线**：`depth_group.py`、`dino_group.py`、`flow_group.py`、`joint_self_attn.py`。已验证是纯超集合入，未丢失基线代码 |
| **a800 集群 / `OpenWAM-depthgroup`** | 较早的快照（10-23），缺 flow/dino 模块；其"差异"只是旧版本的注释与较少的配置项 | **无独有代码**，不覆盖基线；其作为 WSA 深度组原始实现的历史地位在 `README` 中记录 |
| **5090** | 无 OpenWAM 代码；只有 WSA 参考实现、flow ckpt 副本与结果汇总脚本 | 不作为代码来源；`da3_teacher_port.py` 中保留了 "ported from WSA" 的出处说明 |

冲突处理原则：**以功能更完整者为先**；仅在 5880 补丁确实新增能力（推理噪声可控）时合入；换行统一为 LF。

## 4. 可运行性验证

- `python -m pytest tests/ -q`：**2260 passed, 41 skipped, 0 failed**（2026-11-17 实测，用时 187 s）
- `inference_noise_mode` 三种模式（`step` / `fixed` / `off`）均有测试覆盖
- 依赖：`torch`, `transformers>=5`, `accelerate`, `deepspeed`, `omegaconf`, `huggingface_hub`；DINO 臂额外需要 `timm`（可通过 `DINO_GROUP_TIMM_PATH` 指向隔离安装目录）
