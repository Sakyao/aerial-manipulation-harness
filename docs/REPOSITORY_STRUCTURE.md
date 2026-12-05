# 空中操作 Harness 仓库说明

这个仓库用一套 VLM、Skills、Tools 和评测入口运行两套空中操作基准。AM-Bench 提供 12 项操作任务，AIR-VLA 提供 30 条指令。两套基准共用 Isaac Sim 6.1 和 Isaac Lab 3.0，同一个 Python 解释器启动仿真进程。各基准读取自己的场景、任务和判分逻辑。

## 一次评测怎么走

```text
scripts/evaluate.sh
  → 选择 benchmark、本体、任务、种子、VLM 和方法
  → 为每个回合启动对应的仿真进程
  → 语言指令 → VLM 选 Skill
  → Skill 按工作流调用 Tools，读取相机和机器人观测
  → 执行工具生成的末端目标 → 对应本体的 MPC
  → 基准判分 → 汇总成功率、阶段日志、耗时和视频
```

定位工具读取图像，当前配置用 Grounding DINO 生成检测框、用 SAM2 获得目标掩码，再结合深度计算三维位置。抓取工具可以按配置调用 GPD 生成抓姿。抓取、按压、放置等操作更新末端目标。VLM 选择 Skill 并给出目标物、目的地等语言参数。工作流规定工具调用顺序，实验配置选定工具后端。

## 代码放在哪里

| 位置 | 作用 |
| --- | --- |
| [scripts/evaluate.sh](../scripts/evaluate.sh) | 一键评测入口。负责选 GPU、检查仿真环境、连接或启动 VLM 服务。 |
| [configs/](../configs/) | 实验预设。记录任务、种子、模型、工具实现、相机和诊断选项。 |
| [src/ambench_harness/cli.py](../src/ambench_harness/cli.py) | 生成任务计划，启动每个仿真进程，汇总结果。 |
| [src/ambench_harness/policy.py](../src/ambench_harness/policy.py) | 共享策略。给 VLM 提供 Skill 描述，校验其选择，并推进工作流。 |
| [src/ambench_harness/skills/](../src/ambench_harness/skills/) | 每个 Skill 有 `SKILL.md` 描述和 `workflow.yaml` 工具流程。目前包括抓取放置、接触操作。 |
| [src/ambench_harness/tools/](../src/ambench_harness/tools/) | 工具接口、注册和通用动作实现。 |
| [src/ambench_harness/backends/](../src/ambench_harness/backends/) | Grounding DINO、SAM2、GPD 等方法适配。配置选定的后端可用于固定方法的对照实验。 |
| [src/ambench_harness/worker.py](../src/ambench_harness/worker.py) | AM-Bench 回合适配，负责场景初始化、传感器读取、末端命令和任务判分。 |
| [src/ambench_harness/airvla_worker.py](../src/ambench_harness/airvla_worker.py) 与 [airvla_policy.py](../src/ambench_harness/airvla_policy.py) | 把 AIR-VLA 的观测、动作和结果接到共享策略及报表。 |
| [benchmarks/ambench/](../benchmarks/ambench/) | 一份 AM-Bench 任务、环境、原版机器人与控制器源码。 |
| [benchmarks/air_vla/](../benchmarks/air_vla/) | AIR-VLA 任务列表、仿真入口、控制适配和物理判分。 |
| [platforms/amg/](../platforms/amg/) | AMG 本体资产、控制源代码及 AM-Bench 注册适配。同名且内容相同的 AMG 模块共用一份。 |
| [src/ambench_harness/stage_report.py](../src/ambench_harness/stage_report.py) | 按工具事件生成阶段报表。 |
| [integrations/gpd/](../integrations/gpd/) 与 [tests/](../tests/) | GPD 导出器构建代码，以及 Harness 的回归测试。 |

## 基准和本体怎么选

| `--benchmark` | `--robot` | 当前用途 |
| --- | --- | --- |
| `ambench` | `fa_hexa` | 用 AM-Bench 原版全驱动六旋翼和全身 MPC。 |
| `ambench` | `amg` | 用 AMG 六旋翼和 AMG MPC，使用 AM-Bench 任务判分。 |
| `air-vla` | `quad_panda` | 用 AIR-VLA 四旋翼与 Panda 机械臂，使用本地全身 MPC 适配和物理判分。 |
| `air-vla` | `amg` | 用 AMG 本体跑 AIR-VLA 的场景、指令和物理判分。 |

在服务器上先生成任务计划，再按需要启动录像和评测。

```bash
cd /home/sjs/records/pkg/aerial-manipulation-harness
./scripts/evaluate.sh --benchmark ambench --robot amg --all-tasks --seeds 101 --dry-run
./scripts/evaluate.sh --benchmark air-vla --robot quad_panda --all-tasks --dry-run
./scripts/evaluate.sh --benchmark ambench --robot amg --video --model Qwen3-VL-8B-Instruct
```

`--dry-run` 生成任务计划，不启动仿真。AM-Bench 的 `--seeds` 用于任务随机化。AIR-VLA 当前原生场景布局固定，`--seeds` 记录重复运行的编号。模型权重、GPD 运行依赖和 AIR-VLA 的外部场景资产见 [README](../README.md#runtime-and-assets)。

`--policy` 可在作者的评测路线与 Harness 之间切换。模型依赖、两种动作协议和对照命令见 [策略对照评测](POLICY_EVALUATION.md)。

## 到哪里看结果

每次运行会创建一个 `runs/` 子目录，也可以用 `--output-dir` 指定路径。

| 文件 | 用途 |
| --- | --- |
| `manifest.json` | 仿真版本、模型、工具配置、种子、任务计划和源码指纹。 |
| `eval_summary.json`、`episodes.csv` | 总体统计和逐回合结果。 |
| `stage_dashboard.md`、`stage_results.json` | 检测、分割、三维定位、抓姿生成与选取、动作执行等阶段的指标。有些阶段只在对应 Skill 里出现。 |
| `episodes.jsonl`、`tool_events.jsonl` | 回合结果与每次工具调用的时间、状态和诊断。 |
| `episodes/<task>/<seed>/worker.log`、该回合的 `native/` | 仿真日志、原始结果，以及开启录制后的视频和感知可视化。 |

## 当前兼容状态

四种组合都通过了任务计划预检。AM-Bench 的 12 项任务在两种本体上共 24 个配置均通过加载与绝对末端动作接口检查。

FAHexa 的 6.1 迁移使用统一的输入转换处理惯量、质量矩阵和重力补偿力。Isaac Lab 的代理张量和 PhysX 的 Warp 数组转换为 Torch 张量后，再用于原有控制计算。按按钮、框架装配和取柠檬三个场景均完成了复位和 120 步物理冒烟测试。柠檬场景复测使用服务器的本地 USD 资产缓存。

FAHexa 用 Qwen3-VL-8B-Instruct 完成了 PressButton 的完整回合（种子 101，官方通过，仿真用时 4.98 秒），同时保存前视和腕视录像。14 项回归测试通过。任务完成率以各基准的完整回合判分为准。
