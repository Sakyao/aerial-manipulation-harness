# X650 第四版多步任务的抓取对照

要回答的问题是，在已经完成同样的前序操作后，只替换下一次抓取的候选生成方法，会不会改变这次抓取和最后交付的结果。

| 任务 | 允许切换的位置 | 进入条件 |
| --- | --- | --- |
| A3 | 第 2 颗或第 3 颗果实首次拍腕部图像后 | 之前的果实已交付，当前果实仍在有效位置 |
| I3 | 第 2 盏灯首次拍腕部图像后 | 已取下旧灯，放回托盘并完成撤手 |

每个位置都独立从头飞两次。两次都先用 Geometry Search 执行前面的步骤，自行采集视角和深度。到切换点后，`repeat` 继续运行原方法，`mask` 只在当前目标上改用较简单的候选生成方法。下一目标恢复原方法。A3 第 3 颗对照的前两颗都由原方法执行，不能沿用第 2 颗对照分支的结果。

两次飞行都从环境初始状态开始。没有读取主线轨迹来设置机器人或物体的位置，也没有在同一回合失败后重抓。分支进程拿不到参考目录。主线和两次分支均使用腕部深度、目标实例掩膜及已知操作类别，不能据此评价开放词汇识别。

## 在服务器运行

先用 `ambench_harness.x650.benchmark_v4 geometry run` 生成主线。保留主线目录的 `manifest.json`、`logs` 内的退出记录和完整回合。使用同一份源码、相同资源路径、原 ARC 求解器目录和独占 Kit 缓存。新版工业场景的 USD 文件包含贴图绝对路径，变更路径可能导致场景摘要不一致。下面假设已设置工作目录、Python 环境及相应路径变量。

```bash
python -m ambench_harness.x650.handoff_v4 run \
  --reference "$I3_MAIN/I3-1101" --target 2 --strategy mask repeat \
  --arc-solver "$ARC_BUILD" --kit-root "$KIT" --output "$NEW_I3"

python -m ambench_harness.x650.handoff_v4 run \
  --reference "$A3_MAIN/A3-1101" --target 2 3 --strategy mask repeat \
  --arc-solver "$ARC_BUILD" --kit-root "$KIT" --output "$NEW_A3"

python -m ambench_harness.x650.handoff_v4 verify \
  --reference "$I3_MAIN/I3-1101" --input "$NEW_I3"
python -m ambench_harness.x650.handoff_v4 verify \
  --reference "$A3_MAIN/A3-1101" --input "$NEW_A3"
```

输出目录必须新建。一个种子在三个位置均可进入时，共启动 6 次分支飞行，另需两次主线。主线录制视频时，分支也录制整段 `target-序号-方法/overview.mp4`。例子使用开发种子 1101，不应混入正式种子统计。

## 怎么解读结果

每次运行在 `schedule.json` 固定参考摘要、方法、位置及代码和求解器记录。`verify` 使用现有文件重新检查，它不启动仿真。查看 `handoff_summary.json` 时先判断证据是否完整，再查看可比样本数。

1. `verified` 表示证据复核是否通过。即使前一步失败使后续抓取全部无法进入，也可能通过复核。
2. `records` 逐个说明分支能否与主线配对。检查切换前的控制、推力分配、稳定后初态、截至切换时的物理状态和先前及当次首帧的深度、掩膜与相机参数。RGB 单独记录差异。随机种子一致不足以证明两次进入时状态一致。
3. `joint.matched / joint.requested` 给出两种方法均与主线严格对齐的位置占比。只有共同对齐的位置才能直接比较。没有共同对齐的位置时，成功率无定义。单独报告未进入、入口不一致和证据无效的数量。
4. 分别将 `joint.mask.grasps` 和 `joint.repeat.grasps` 除以 `joint.matched` 计算抓取成功率。只考察截至开始运输之前的表现。有效入口后拒抓计为失败。另看两组的 `full_successes`，判断本次变化是否传递到了最终交付。相同种子的多个位置具有相关性，汇总不确定性时应按种子成组处理。

本实验评估给定有效入口后的抓取及其后续影响。整项任务从头到尾的成功率仍由主线独立统计。失败检测与恢复决策另行评测。
