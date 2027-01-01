# X650 空中操作基准

同一架 X650 倾转无人机机械臂，使用原生 ARC 非线性 MPC，在 Isaac Lab / PhysX 的厨房、果园、车间执行九项任务。所有入口共用同一组场景。每次运行记录源码、种子、任务、方法和观测条件。使用 Git 提交定位代码。

| 环境 | 第一项 | 第二项 | 连续或带前置动作 |
| --- | --- | --- | --- |
| 厨房 | K1 岛台搬肉罐 | K2 开架取肉罐 | K3 推门后取肉罐 |
| 农业 | A1 分拣台搬果 | A2 果墙采一颗 | A3 连采三颗 |
| 工业 | I1 高位拆旧灯回收 | I2 从备件车取新灯安装 | I3 拆旧、回收、换新 |

## 先选择评测问题

- [完整任务](docs/X650_BENCHMARK.md)从起飞起点连续执行，统计整单交付、目标覆盖、失败阶段和未进入的机会。`geometry` 和 `mask` 是同一环境下的两种抓姿算法。
- [独立抓取](docs/X650_GRASP_STAGE.md)固定合格的专家输入，把前序失败与抓取失败分开。每种子有 12 个目标。
- [决策恢复](docs/X650_RECOVERY_DECISION.md)让被测策略从有偏差的状态做决定，单列触发、动作和恢复结果。
- [统一自主入口](docs/X650_VISUAL_HARNESS.md)用公开工单和腕图选技能，按测得的工具朝向执行，保留选错和拒绝，单独核对模型侧的每次调用。
- [侧向自主工单](docs/X650_HORIZONTAL.md)和[远景装配](docs/X650_VISUAL_ASSEMBLY.md)提供独立的视觉开发试验。检查模型动作与输入、观测站位、转腕、拒绝和事后判分。它们的权限和计分不同于九任务几何对照。另见[夹持与随动](docs/X650_RETENTION.md)。
- [桌面自主搬运](docs/X650_TABLETOP.md)只向策略提供机载 RGB-D、标定、指令和本体反馈。K1、A1 可以在不使用实例掩码和专家动作的条件下对照几何定位、VLM 指点及抵近重规划。
- [连续采收决策](docs/X650_SEQUENCE_DECISION.md)单独测量失去第一个目标后是否继续。首个目标未完成时，后续交付只能减少损失。
- [代码与权限边界](docs/X650_ARCHITECTURE.md)区分场景、裁判、专家、控制和被测策略。另见[仓库结构](docs/REPOSITORY_STRUCTURE.md)和[原生基准](docs/NATIVE_BENCHMARKS.md)。

前两组使用专家观测与目标实例掩码。完整任务中的抵近、开门和交付由专家提供。它们能测从抓取到最终交付的影响，不能代表仅凭自然语言和机载视觉执行整单的智能体。评测器本身无需调用大模型。

[公开实现对照](docs/X650_REFERENCE_IMPLEMENTATIONS.md)说明其他实验如何划分抓取、交付、插接和恢复。[验收边界](docs/X650_READINESS.md)记录哪些结论需要额外证据。

## 运行

先读[环境与资产](docs/X650_INSTALL.md)。在项目根目录执行。去掉 `--dry-run` 才会进入仿真，输出目录必须是新目录。

~~~bash
./scripts/experts/x650/I1.sh --seed 1701 --arc-solver "$X650_ARC_BUILD" \
  --kit-root "$KIT_ROOT" --output "$OUT/I1-1701" --dry-run
~~~

[批量运行与复核](docs/X650_PARALLEL.md) · [指标和分母](docs/X650_BENCHMARK_METRICS.md) · [控制实现](docs/X650_ARC_PORT.md) · [研究计划](docs/BENCHMARK_ROADMAP.md)

机器人的物理状态、裁判证据和依赖较大的视频放在独立输出目录。源码包可用 `python scripts/package_review.py --output "$OUT/source.zip"` 生成，用 `python scripts/package_review.py --verify "$OUT/source.zip"` 验证。压缩包不包含模型权重、外部模拟器、全部场景资产或实验归档。
