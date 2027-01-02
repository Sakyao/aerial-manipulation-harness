# 如何选择诊断工具

专项脚本集中在 [scripts/diagnostics](../scripts/diagnostics)。日常评测与批次进度请用[统一入口](X650_EVALUATION.md)。

所有命令从[环境自检](X650_INSTALL.md)开始。单独报告的消融、控制器试验和离线回放不能给[九任务主表](X650_BENCHMARK.md)补分。使用精确的提交和证据清单重现一次实验。

| 想回答的问题 | 入口与条件 |
| --- | --- |
| 控制器是否改变轨迹 | [原生 ARC](X650_ARC_PORT.md)、[快速路径](X650_FAST.md)、[控制边界](X650_CONTROL_BOUNDARY.md)、[ROS 2](X650_ROS.md)。台架的竖直搬运校准是独立控制试验。 |
| 是否存在瞬移或明显几何干涉 | [相邻步连续性](X650_CONTINUITY.md)、[离线间隙](X650_SIDE_CLEARANCE.md)。几何筛查不等同于接触传感器。 |
| 侧向动作从哪一步丢失 | [分阶段记录](../src/ambench_harness/x650/side_stages.py)、[同种子交接](../scripts/diagnostics/x650_handoff_matrix.py)。入场观测对齐后比较原策略重复和中点替换。 |
| 同一种子如何配对 | [双组复核](X650_PARALLEL.md)、[目标分析](../scripts/diagnostics/x650_paired_targets.py)、[难度诊断](../scripts/diagnostics/x650_paired_difficulty.py)、[功效估计](X650_CALIBRATION_POWER.md)。未进入的目标不能只从某一组删去。 |
| RGB 能否指到目标 | [指点](../scripts/x650_pointing.py)、[中心点等对照](../scripts/diagnostics/x650_pointing_controls.py)、[深度分区](../src/ambench_harness/x650/point_region.py)。掩码只可用于事后计算命中和分割质量。 |
| 指点后能否完成抓取 | [顶抓试验](../scripts/x650_point_trial.py)和[局部决策](../scripts/x650_agent_trial.py)仅覆盖顶抓工单，须分别披露初始视点、参考运动和运输目标来源。 |
| 中断后能否自行重规划 | [K3 推门](X650_RECOVERY_DECISION.md)比较正常和中断。另有[运输恢复前缀](X650_RECOVERY_PREFIX.md)与[独立模型进程](X650_RECOVERY_VLM.md)，任务与计时条件不同。 |
| 如何筛选原始演示片 | [成功视频归档](X650_VIDEO_RELEASE.md)需全量核验且各任务至少有一个完整成功回合。 |

模型可选。静态 USD、合成测试、离线重放、真实模型推理与服务器物理运行分别标注。禁用自动重试是对评测器的要求，决策层在恢复试验中可以显式提出新的动作并支付预算。
