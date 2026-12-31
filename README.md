# X650 空中操作基准

当前九任务实验使用 **X650 倾转机体、ARC 原生非线性 MPC 和 V6 高位工业工位**。统一以 120 Hz 仿真，腕部 RGB-D 和目标实例掩码提供抓取输入。Geometry Search 选取抓姿，其余动作由专家技能执行。每个目标只给一次抓取机会，连续任务保留上一动作结束后的物理状态。

[安装与自检](docs/X650_INSTALL.md) · [V6 九任务与实测](docs/X650_LAMP_V6.md) · [独立抓取与专家观测验收](docs/X650_GRASP_STAGE.md) · [评分口径](docs/X650_BENCHMARK_METRICS.md) · [项目结构](docs/REPOSITORY_STRUCTURE.md)

### 九个历史演示入口（默认 v4）

| 场景 | L1 | L2 | L3 |
|---|---|---|---|
| 厨房 | [K1 搬罐](scripts/experts/x650/K1.sh) | [K2 开架取罐](scripts/experts/x650/K2.sh) | [K3 开柜取罐](scripts/experts/x650/K3.sh) |
| 农业 | [A1 搬果](scripts/experts/x650/A1.sh) | [A2 采一果](scripts/experts/x650/A2.sh) | [A3 连采三果](scripts/experts/x650/A3.sh) |
| 工业 | [I1 搬灯入盘](scripts/experts/x650/I1.sh) | [I2 高位装灯](scripts/experts/x650/I2.sh) | [I3 回收旧灯再装新灯](scripts/experts/x650/I3.sh) |

先按 [安装与自检](docs/X650_INSTALL.md) 准备环境。在激活的环境里，`BUILD` 指向 X650 求解器构建目录，`D` 是独立工作目录。每个入口只跑一条带连续录像的回合，默认使用开发种子 1101。可用 `--seed` 改为其他种子，或加 `--dry-run` 检查命令。

```bash
D=$(mktemp -d)
./scripts/experts/x650/A3.sh --arc-solver "$BUILD" --kit-root "$D/kit" --output "$D/a3"
```

每条原片位于输出目录的 `任务-种子/overview.mp4`。演示入口返回 0 代表任务成功，3 代表记录通过核验但任务失败，2 代表参数错误。仿真中断及证据异常需查看 `audit.json`。未开始动作即拒抓时可能没有原片。演示选例不用于估计成功率。

### 三组实验独立报告

1. [V6 连续任务](docs/X650_LAMP_V6.md)统计抓取、进入抓取阶段的比例和完整任务交付。并行批跑使用 [多卡入口](docs/X650_PARALLEL.md)。
2. [独立抓取](docs/X650_GRASP_STAGE.md)先由专家准备和验收每个目标的观测，再对各方法复用同一输入。另见 [v4 多步任务中的阶段对照](docs/X650_HANDOFF_V4.md)。
3. [K3 失败恢复](docs/X650_RECOVERY_DECISION.md)在同一回合中让决策层观察、判断偏差并选择动作。正常和中断回合都以固定频率提问，基准无需安装大模型。

### 辅助分析与历史研究

| 研究目标 | 入口 |
|---|---|
| 复核轨迹 | [连续视频](docs/X650_VIDEO_RELEASE.md) · [逐对象相邻位移](docs/X650_CONTINUITY.md) · [提前停止的证据](docs/X650_RECOVERY_PREFIX.md) |
| 比较方法和难度 | [配对抓姿](docs/X650_PAIRED_COMPARISON.md) · [单批难度](docs/X650_DIFFICULTY.md) · [样本规划](docs/X650_CALIBRATION_POWER.md) · [多批汇总](docs/X650_POOL_DIFFICULTY.md) |
| 分阶段比较 | [抓取与运输交叉](docs/X650_CROSS_STUDY.md) · [相同对象的 L2/L3 对照](docs/X650_PAIRED_TARGETS.md) · [多目标接管](docs/X650_SIDE_HANDOFF.md) |
| 测试在场决策 | [偏离后选技](docs/X650_RECOVERY_VLM.md) · [同图消融](docs/X650_RECOVERY_ABLATION.md) · [定时盲测](docs/X650_CLOCKED_RECOVERY.md) · [配对严格度](docs/X650_RECOVERY_ROBUSTNESS.md) |
| 让模型接管 | [腕图指点](docs/X650_POINTING.md) · [定位后抓取](docs/X650_POINT_TRIAL.md) · [识别、抓取、判断与交付](docs/X650_AGENT_TRIAL.md) |
| 定位物理与视觉问题 | [抓前取景](docs/X650_VIEW_STUDY.md) · [轮廓补看](docs/X650_FRUIT_REOBSERVE.md) · [放置高度](docs/X650_RELEASE_HEIGHT.md) · [灯座高度](docs/X650_LAMP_HEIGHT.md) |
| 测试计算性能 | [控制器闭环](docs/X650_COMPACT_TRIAL.md) · [凝聚规模回放](docs/X650_CONDENSING.md) · [飞行对照](docs/X650_CONDENSED_TRIAL.md) · [ROS 2 同步](docs/X650_ROS_TIMING.md) |

## 版本选择

- **当前高位工位**使用 `scripts.x650_parallel --edition robust --methods geometry` 做整程回归，使用 `scripts.x650_grasp_stage` 做独立抓取。九个历史演示脚本及仿真命令行自检默认使用 [v4](docs/X650_V4.md)。记录正式结果时显式注明场景、方法、评测范围和种子。
- 仅在复现实验时给同一入口加 `--edition v1`、`--edition v2` 或 `--edition v3`。早期版本的工件、红罐、旧维修台分别见[第一版](docs/X650_NINE.md)、[第二版](docs/X650_V2.md)、[第三版](docs/X650_V3.md)。新版仍复用早期版本的物理、判分与证据复核代码。版本之间分开计分。
- [FA-Hexa 历史实验](docs/WORK_ORDERS.md)保留统一命令和[原始判分说明](docs/V5_RESULTS.md)。[原生 AM-Bench 与 AIR-VLA](docs/NATIVE_BENCHMARKS.md)、[ROS 2](docs/X650_ROS.md)及 [ARC 求解器](docs/X650_ARC_PORT.md)各有独立入口。
