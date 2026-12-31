# K3 推门中断恢复

本实验只替换推门时的决策。抓取和交付仍使用专家辅助的连续流程，保持 28 秒开门预算。正常组和中断组从相同种子起飞，在相同时刻得到决策机会。中断由实验环境单次截短推进指令，不能直接改门的位姿或给策略提供故障标签。

[运行器](../src/ambench_harness/x650/recovery_decision.py)每 0.5 秒提供一次决策机会，最多 26 次。输入包含腕部观测、末端及夹指历史、向公开推门指令的剩余位移、历史动作、技能列表与剩余预算。公开指令由上游提供。真实门位置和终态成功属于裁判。策略可选择继续、观察、重规划或停止。[反馈策略](../src/ambench_harness/recovery/progress.py)根据实测推进量决定是否进一步观察。始终继续组用于区分自然恢复和主动恢复。

~~~bash
python -m ambench_harness.x650.recovery_decision run --seed 1801 1802 \
  --arc-solver "$X650_ARC_BUILD" --kit-root "$KIT_ROOT" --output "$OUT"
python -m ambench_harness.x650.recovery_decision verify --input "$OUT"
~~~

可选 `--policy` 指定外部决策程序。每个种子每种策略均包含正常与中断两种条件。报告发现、误报、观察、重规划、是否恢复通过以及最终交付。观察次数、预算耗尽和安全停止都要记入。恢复后未交付仍计整单失败。多次决策共享物理状态。不得把裁判结果传给下一步策略。

## 同一决策接口的模型实验

[可选模型运行器](../scripts/x650_motion_model.py)使用单独的本地模型进程。四组共用同样的观测时机和预算，分别为固定继续、确定性进度规则、直接视觉决策、视觉决策加测量工具。信号中不含故障时间、门的真实位姿、种子和裁判分数。两种模型组共享腕部 RGB、公开指令、最近五个动作和至多六次末端到指令终点的向量。工具组额外得到剩余距离、最近三次进展量以及既往继续动作正向进展的 75 分位数。此统计量可用更早的公开历史，两组提示词的有效历史长度并不完全相同。[工具](../src/ambench_harness/recovery/motion_language.py)不能替模型选择动作。模型每次重新开始对话，回答一个字母，无效应答单列，不能用规则补答。

~~~bash
python -B -m scripts.x650_motion_model run --seed 1811 1812 1813 \
  --arc-solver "$X650_ARC_BUILD" --kit-roots "$KIT_A" "$KIT_B" "$KIT_C" --gpu 0 1 2 \
  --model "$MODEL" --model-gpu 3 --output "$OUT"
python -B -m scripts.x650_motion_model verify --input "$OUT"
~~~

首次先加 `--dry-run` 检查计划。模型卡须独立于仿真卡。使用本地权重，保留原始答复及推理时间。复核重建输入、动作与轨迹，并按提示词、RGB 摘要和回答逐次匹配，包含相同请求的重复次数。复核不再次运行模型。仿真时间内决策次数有上限，真实模型推理开销另计。场景只在推门阶段开放自主决策，恢复正常运动和完整交付须分别报告。
