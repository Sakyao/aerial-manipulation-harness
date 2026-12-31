# 三目标连续作业与损失后的决策

## 怎样判分

常规连续对照到首个失败即止。独立抓取阶段另建每个目标的观察起点。这个实验单独问一个问题，首项已经失手时，被测决策能否继续做其余可独立完成的工作。

[扰动和调度入口](../src/ambench_harness/x650/benchmark_sequence.py)使用 A3 的专家站位、目标顺序、实例掩码、稳定几何法和运输工序。只有是否继续的选择交给[反馈策略](../src/ambench_harness/recovery/sequence.py)。策略得不到工单、种子、果实位置、成功标记和偏离标签。裁判在全部行动结束后才读轨迹。工业换件的步骤具有物理依赖，因此不纳入独立目标试验。

- `nominal` 完整执行参考。`release` 在第一个运输段走完四分之一后，让夹爪用半秒张开并保持到该目标流程结束。只扰动首个目标一次。未移动果实或飞行器，未重置场景。
- 两组策略均根据运输期间的实测指间开度，检查是否持续 0.1 秒触及开或关的端点范围，再检查撤离结束时双指是否张开。`stop` 在怀疑丢失时停止。`continue` 可申请做下一个目标。反馈不完整、夹爪没准备好或前端明确拒绝都会停止。
- 执行器只接受 `next` 或 `stop`，不能重抓同一目标。恢复能力只体现为减少后续损失。任何一颗没有完成，整单仍判失败。报告可疑丢失的检出、误报、是否申请下一项、实际进入数、后续交付数、最终留在箱内的数量及整单成功。

四组使用相同种子，评分文件分开保存，不纳入九项首试主表。复核要求每个决策和实际进入的下一次操作相符，不允许中途有裁判成绩文件。误差来自运输阶段的控制指令，不能解释为真实硬件故障统计。

~~~bash
python -B -m scripts.x650_parallel --track sequence --jobs A3 \
  --methods stop-nominal continue-nominal stop-release continue-release \
  --seed 1702 1703 1801 --gpu 0 1 2 3 --per-gpu 1 --kit-roots "${kits[@]:0:4}" \
  --min-disk-gib 8 --arc-solver "$X650_ARC_BUILD" --output "$OUT/results"
~~~

查看每个子目录的 `audit.json`、`dispatch.json`、`observations.json`、`states.npz` 和 `overview.mp4`。`dispatch.json` 在目标之间记录决策。最后一个目标没有后继动作，故不产生额外请求。
