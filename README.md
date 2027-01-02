# X650 空中操作基准

用一架 X650 倾转无人机机械臂，在 Isaac Lab 的厨房、果园、车间执行九项任务。统一入口把实验编排、智能体和物理裁判分开。可以只比较一个工具，也可以让 VLM 根据腕部观测选择技能和工具，直到整单完成或停止。

| 环境 | 第一项 | 第二项 | 连续或带前置动作 |
| --- | --- | --- | --- |
| 厨房 | K1 岛台搬肉罐 | K2 开架取肉罐 | K3 推门后取肉罐 |
| 农业 | A1 分拣台搬果 | A2 果墙采一颗 | A3 连采三颗 |
| 工业 | I1 高位拆旧灯回收 | I2 从备件车取新灯安装 | I3 拆旧、回收、换新 |

## 从一个入口开始

[统一入口](scripts/x650_eval.py)管理评测计划、启动、进度、复核与报告。查看计划不需要模型、GPU 或 Isaac Lab。

~~~bash
python scripts/x650_eval.py list
python scripts/x650_eval.py plan --suite stage --stages search perception navigation operation recovery --seed 41
python scripts/x650_eval.py plan --suite autonomy --seed 41 42
~~~

[评测手册](docs/X650_EVALUATION.md) · [安装和资产](docs/X650_INSTALL.md) · [指标与分母](docs/X650_BENCHMARK_METRICS.md) · [验收边界](docs/X650_READINESS.md)

| 想测什么 | 选项 | 输入和结果 |
|---|---|---|
| [独立阶段及依赖](docs/X650_EVALUATION.md) | `--suite stage --stages …` | 固定上游输入，按目标配对指点、分割和抓取。恢复使用正常与中断对照 |
| [辅助整单](docs/X650_BENCHMARK.md) | `--suite full` | 专家抵近与交付，几何法或掩码中点选抓姿。记录抓取、运输、放置或装配、撤离及最终成败 |
| [自主整单](docs/X650_VISUAL_HARNESS.md) | `--suite autonomy` | 公开指令与机载观测，模型选择技能，拒绝和提前停止均保留 |
| [受扰配对](docs/X650_TABLETOP.md) | `--suite recovery` | K1、A1 抵近中断。比较单次与反馈决策，单列救回和干预致败 |

## 谁负责做决定

[Harness](src/ambench_harness/agent/harness.py)根据技能、可用观测和剩余预算筛选工具。模型可以选工具或停止。几何法 Geometry Search 是 `grasp_pose` 的一种实现，同一个工具能用于独立抓取、辅助整单和自主整单。输入条件随协议变化，各自计分。

~~~text
工单和公开观测 → VLM 选技能 → Harness 给出合法工具 → 模型选择 → 工具生成动作
      ↑                                                    ↓
      └─ 新观测与执行反馈 ← Isaac Lab GPU ← ROS 2 与 X650 非线性 MPC ← 轨迹检查

Benchmark 负责创建起点、施加预登记扰动和保存证据，独立裁判在动作结束后判分。
~~~

## 一个任务里的五类能力

[五阶段目录](src/ambench_harness/x650/stages)定义每个阶段拿到什么、交出什么、能调用哪些工具。[技能编排](src/ambench_harness/x650/agent_tools.py)连接这些阶段，[评测目录](src/ambench_harness/x650/evaluation)单独负责测试和计分。详见[结构与分工](docs/X650_ARCHITECTURE.md)。

1. **建图与搜索**，从偏置起点换视，测可用近景覆盖率、首次合格用时与表面地图增量。
2. **识别、分割与三维定位**，判断物体是什么、在哪里。单测近景指点、分割和可见表面中心的三维误差。
3. **导航、抵近与对齐**，给定正常或偏移航点，独立测抵近、路径安全检查和稳定交接。
4. **抓取或接触操作**，包含推门、采摘、搬运与装配等。九任务已接入[独立抓取](docs/X650_GRASP_STAGE.md)，其他动作依任务在全程中判分。
5. **核验与恢复**，由被测策略观察偏差并决定是否调整。已有桌面配对，另有 [K3 推门](docs/X650_RECOVERY_DECISION.md)和 [A3 连续采收](docs/X650_SEQUENCE_DECISION.md)专项。

五类能力可重复调用。模型决策、控制执行与独立裁判分开。普通评测不注入失败，不自动重试。辅助与自主结果采用不同输入条件，分表报告。

## 去哪里看代码

- [五阶段接口与配对统计](src/ambench_harness/x650/evaluation) · [运行器与调度](docs/X650_PARALLEL.md) · [专项诊断](scripts/diagnostics)
- [场景、决策、技能和控制](docs/X650_ARCHITECTURE.md) · [ARC 求解器](docs/X650_ARC_PORT.md) · [ROS 2 控制与 ARC 规划](docs/X650_ROS.md)
- [仓库结构](docs/REPOSITORY_STRUCTURE.md) · [其他基准](docs/NATIVE_BENCHMARKS.md) · [研究计划](docs/BENCHMARK_ROADMAP.md) · [公开实现对照](docs/X650_REFERENCE_IMPLEMENTATIONS.md)

统一入口的物理步骤默认用 ROS 2 Humble，独立的 X650 求解进程在 CPU 上计算控制量，PhysX 默认用 GPU。用 `--transport direct` 可显式选择进程内控制作对照。ARC 本地规划另需编译 [C++ 节点](integrations/arc_x650_planning)。物理轨迹、大型资产、模型和视频存放在外部目录。[源码打包工具](scripts/package_review.py)用于独立检查源码与清单。
