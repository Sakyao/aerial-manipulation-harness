# VLA 训练、服务与评测

## 官方发布的训练工作流

| 基准 | VLA 训练入口 |
| --- | --- |
| AIR-VLA | 公共仓库提供遥操作、数据转换、HDF5 数据和评测。论文附录 C 描述基于各模型的开源实现进行全参微调。公共仓库里没有找到论文训练配置和启动脚本。见 [官方仓库](https://github.com/SpencerSon2001/AIR-VLA) 和 [论文附录 C](https://arxiv.org/html/2601.21602v1)。 |
| AM-Bench | 官方文档通过固定的 `ext/openpi` 子模块提供归一化与 PyTorch 训练工作流。全参训练入口是 `scripts.train_pytorch`，支持 π₀ 和 π₀.₅ 的 EE-local-relative 配置。论文报告先做多任务全参微调，再在单任务上继续全参微调。见 [官方 OpenPI 训练指南](https://ambench.github.io/docs/policies/openpi/#train) 和 [论文 B.2.4](https://arxiv.org/html/2609.00641v1)。 |

仓库提供 AM-Bench 官方训练命令的启动入口。它调用固定 OpenPI checkout 内的
PyTorch 实现，采用官方指南的 batch 32、10,000 步以及多任务数据 ID。
先把基座处理为含 `model.safetensors` 的 PyTorch 检查点，并准备匹配的统计量。

```bash
./scripts/vla-openpi.sh --openpi-root "$AMBENCH_OPENPI_REPO" --gpu 0 train-official \
  --benchmark ambench --checkpoint "$PI05_PYTORCH_BASE" \
  --dataset-root "$LEROBOT_DATA_ROOT" --norm-stats "$AMBENCH_NORM_STATS" \
  --work-dir "$TRAIN_RUN" --dry-run
```

单任务继续训练时，传入多任务检查点与单任务数据 ID。

## 本仓库的 LoRA 配置

[统一启动器](../scripts/vla-openpi.sh) 使用对应 OpenPI checkout 的 Python，
[训练实现](../training/vla/openpi_workflow.py) 保存两项单任务实验的配置。
两组均从 π₀.₅ JAX 基座开始，仅更新 LoRA 参数，使用 batch 1、3,000 步、
100 步预热，固定随机种子 62102。训练数据、统计量和权重位置由命令传入。

| 基准 | 默认训练数据集 ID | OpenPI 基础配置 |
| --- | --- | --- |
| AIR-VLA 肉罐 | `local/airvla_meat_train` | `pi05_airvla_meat` |
| AM-Bench 柠檬 | `am_bench/lemon_openpi_20hz_ee_local_relative` | `pi05_am_bench_multitask_openpi_original_20hz_h50_ee_local_relative` |

AIR-VLA 的 OpenPI checkout 需要包含四相机、8 维状态和 12 维动作的配置。
现有服务器的肉罐实现位于 `/home/ljf/openpi-airvla`，数据通过其
`examples/airvla/convert_airvla_to_lerobot.py` 转为 LeRobot。
AM-Bench 沿用官方的 [数据导出](https://ambench.github.io/docs/policies/openpi/#export-the-validated-dataset)
和 [统计计算](https://ambench.github.io/docs/policies/openpi/#compute-normalization-statistics)。
AIR-VLA 肉罐可以用本目录的
[统计脚本](../training/vla/compute_airvla_norm_stats.py) 从已完成的训练 split 计算统计量。

用准备好的 LeRobot 数据根目录和归一化文件检查训练计划。删除 `--dry-run` 才会训练。

```bash
./scripts/vla-openpi.sh --openpi-root "$OPENPI_REPO" --gpu 0 train \
  --benchmark air-vla \
  --checkpoint "$PI05_BASE" \
  --dataset-root "$LEROBOT_DATA_ROOT" \
  --norm-stats "$AIRVLA_NORM_STATS" \
  --work-dir "$TRAIN_RUN" --dry-run
```

柠檬使用 `--benchmark ambench`，传入包含 AM-Bench 配置的 OpenPI checkout、
柠檬数据根目录和 8 维末端统计量。切换 OpenPI Python 环境时可传 `--python`。

## 以相同动作协议比较权重

启动两个服务，分别使用基础权重和微调权重。两个服务应读取同一套动作统计量，
并用同一仿真配置评测。基础权重加载基准的动作协议和归一化统计，权重保持原样。
出报告时记录统计量来源，尤其是面向目标领域校准后的零样本设置。

```bash
# Serve base weights using the AIR-VLA action protocol.
./scripts/vla-openpi.sh --openpi-root "$OPENPI_REPO" --gpu 0 serve \
  --benchmark air-vla --weights base --checkpoint "$PI05_BASE" \
  --norm-stats "$AIRVLA_NORM_STATS" --port 8121

# Run in a separate shell for LoRA weights.
./scripts/vla-openpi.sh --openpi-root "$OPENPI_REPO" --gpu 1 serve \
  --benchmark air-vla --weights lora --checkpoint "$AIRVLA_LORA" \
  --checkpoint-id pi05_meat_lora/base-ft-v1/2999 \
  --norm-stats "$AIRVLA_NORM_STATS" --port 8122
```

全参数微调权重用 `--weights full`。柠檬的两组服务同理，改用
`--benchmark ambench` 和同一份 AM-Bench 末端统计量。
评测按 checkpoint ID 和微调标志检查所连接的权重。

```bash
# AIR-VLA meat can, scene reset and policy execution from step zero.
./scripts/evaluate-grasps.sh \
  --methods pi05_zero_shot_airvla pi05_airvla_meat \
  --policy-url ws://127.0.0.1:8121 --finetuned-policy-url ws://127.0.0.1:8122 \
  --finetuned-checkpoint-id pi05_meat_lora/base-ft-v1/2999 \
  --case-limit 1 --dry-run

# AM-Bench LemonHarvesting, identical pre-grasp state for both weights.
./scripts/evaluate-grasps.sh --config configs/ambench-lemon-grasp.json \
  --methods pi05_zero_shot_ambench_ee pi05_ambench_lemon \
  --policy-url ws://127.0.0.1:8123 --finetuned-policy-url ws://127.0.0.1:8124 \
  --finetuned-checkpoint-id "$LEMON_CHECKPOINT_ID" --case-limit 1 --dry-run
```

真实测评时移除 `--dry-run`，指定 `--output-dir`。录像可加 `--video`。
