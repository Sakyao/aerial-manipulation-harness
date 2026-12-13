# AIR-VLA 空中操作基准

本目录接入 [AIR-VLA](https://github.com/SpencerSon2001/AIR-VLA) 的三个场景和 30 条指令。使用仓库统一的 Isaac Sim 6.1 和 Isaac Lab 3.0 环境。以下命令从 Harness 根目录执行。

## 资产与评测

准备好场景后，运行 `./scripts/link-air-vla-assets.sh /home/datasets/AIR-VLA` 链接 `environments/`、`isaac_assets/` 和 `amg_generated/`。资产在仓库外保存。用以下命令预览计划，确认依赖后再去掉 `--dry-run`。

```bash
./scripts/evaluate.sh --benchmark air-vla --platform quad_panda \
  --controller mpc --high-level harness --repeats 1 --dry-run
```

| 执行路线 | 入口和判分 |
| --- | --- |
| 原版策略 | `--platform quad_panda --high-level airvla_vla`，传入策略服务地址，省略 `--controller`。[原版评测器](scripts/vla_evaluator.py)使用 12 维动作和原判分。关抽屉任务没有原版关闭判据，默认计划列出 29 项可计分任务。 |
| 共享 MPC | `--platform quad_panda` 或 `--platform amg`，使用 `--controller mpc`。[运行器](scripts/amg_airvla/runtime.py)接收末端位置、四元数和夹爪指令，共 8 维，使用本地物理判分。[适配版评测器](scripts/vla_evaluator_final.py)还提供相机与原评分接口。 |

整任务与指定目标抓取采用不同判据。见[参数和入口](../../docs/REPOSITORY_STRUCTURE.md)、[抓取评测协议](../../docs/POLICY_EVALUATION.md#抓姿后端与依赖)和[最终抓取记录](../../docs/GRASP_FINAL.md)。

## 专家与数据工具

[任务配置](scripts/amg_expert_tasks_30.json)和[专家入口](scripts/experts_30/)用于固定布局下的真值控制。批量运行、收集轨迹、核验和导出视频分别见 [run_experts_30.py](scripts/run_experts_30.py)、[collect_experts_30.py](scripts/collect_experts_30.py)、[verify_expert_trajectories.py](scripts/verify_expert_trajectories.py) 和 [collect_expert_videos_30.py](scripts/collect_expert_videos_30.py)。专家轨迹与录像需另行生成。专家通过率不代表视觉策略表现。
