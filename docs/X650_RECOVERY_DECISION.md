# K3 推门中断恢复

本实验只替换推门时的决策。抓取和交付仍使用专家辅助的连续流程，保持 28 秒开门预算。正常组和中断组从相同种子起飞，在相同时刻得到决策机会。中断由实验环境单次截短推进指令，不能直接改门的位姿或给策略提供故障标签。

[运行器](../src/ambench_harness/x650/recovery_decision.py)每 0.5 秒提供一次决策机会，最多 26 次。输入包含腕部观测、末端及夹指历史、向公开推门指令的剩余位移、历史动作、技能列表与剩余预算。公开指令由上游提供。真实门位置和终态成功属于裁判。策略可选择继续、观察、重规划或停止。[反馈策略](../src/ambench_harness/recovery/progress.py)根据实测推进量决定是否进一步观察。始终继续组用于区分自然恢复和主动恢复。

~~~bash
python -m ambench_harness.x650.recovery_decision run --seed 1801 1802 \
  --arc-solver "$X650_ARC_BUILD" --kit-root "$KIT_ROOT" --output "$OUT"
python -m ambench_harness.x650.recovery_decision verify --input "$OUT"
~~~

可选 `--policy` 指定外部决策程序。每个种子每种策略均包含正常与中断两种条件。报告发现、误报、观察、重规划、是否恢复通过以及最终交付。观察次数、预算耗尽和安全停止都要记入。恢复后未交付仍计整单失败。多次决策共享物理状态。不得把裁判结果传给下一步策略。
