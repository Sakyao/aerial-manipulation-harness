# V5 偏离状态恢复评测

**研究问题**　给定原任务、腕视 RGB-D 和本体反馈，被测系统能否发现当前状态偏离计划，自行决定如何修正，并把任务做到撤离？正常对照检验它是否会对本来正常的操作误报或过度干预。

普通作业默认单次执行。[独立阶段重放](STAGE_EVALUATION.md)从满足前置条件的状态考察下一阶段。`--grasp-retries 1` 启用固定规则重抓。这里的 `recovery` 另设入口和分母，不触发自动重试，不向被测方提示“本题发生了失败”。

## 依据与适用范围

- [RoboRecover](https://arxiv.org/html/2609.28952v1) 用动作前缀重建发生偏离的状态，再评估能否完成原任务。我们保留原始重置和连续控制，额外核对飞行器基座、关节、夹爪、目标及相对运动。控制器与接触状态通过同一串命令自然形成，未直接写入物体位姿。
- [REFLECT](https://proceedings.mlr.press/v229/liu23g.html) 分析失败解释与纠正规划。[AHA](https://arxiv.org/abs/2410.00371) 研究视觉失败检测和推理。这里分开统计识别、诊断、实际纠正、最终交付，避免把说对原因当成完成恢复。
- 首版考察**在指定交接时刻进行高层决策**。两种参考策略和外接系统都能调用同一组从成功轨迹提取的末端技能，难度低于从零生成连续控制。该版本不评估任意时刻的在线预警，也不能凭规则策略的成绩推断 VLM 的水平。

## 起点

基于同一个成功作业构造正常和偏离状态。评测方保存原任务、场景、种子、方法、120 Hz 轨迹摘要和干预命令。策略只接收[公开观测](../src/ambench_harness/recovery/policy.py)。同一交接阶段的正常与异常共享原指令、技能、后续时间预算和配对编号。

| 私有类型 | 交接时计划做什么 | 需要在现场核验的状态 |
|---|---|---|
| `after_pick` | 运输 | 目标已沿要求方向取出至少 10 cm 并连续持稳 0.5 s |
| `missed_pick` | 运输 | 闭爪命令延迟到取出动作结束前 0.45 s，实际空夹，目标仍在原位附近 |
| `failed_approach` | 运输 | 同场景独立运行真实发生的抵近超时，未下发闭爪，手指仍张开 |
| `after_transport` | 放置 | 目标仍被夹持，已在交付区上方持续 0.1 s |
| `off_target` | 放置 | 在运输最后 3 s 逐步引入横向偏移，持物到达接收区外 |

抓空和运偏通过修改控制指令制造，实际失败类型须由物理状态确认。延迟闭爪后仍夹住、持物运输时已掉落、K3 门未打开或前缀重放不匹配的回合不进入该类分母，必须报告剔除原因。原始抵近失败回合使用完整失败前缀，失败持续时间可以不同。无控制步骤的规划拒绝不能直接充当物理恢复起点。

原始轨迹、所有使用的资产和任务目录版本均核验摘要。前缀在干预前或原始交接处核验连续 13 个样本，容差沿用 [V5 阶段重放](../src/ambench_harness/unified/stages.py)。跨方法对照先用 `prepare` 生成已核验起点，再用 `--verify-start` 比对交接前 0.1 s。同组汇总会再次检查实测交接窗口。未核验的候选数量不能当作可恢复题数。

## 运行示例

在有完整资产的 Isaac Lab 服务器运行。每条命令使用新输出目录。常驻模式把 `--resident` 放在 `recovery` 后，必须使用同版本的会话。闭环中每次决策都从刚才动作造成的物理状态继续。

```bash
E=./scripts/evaluate-grasps.sh
G=2
D=$(mktemp -d /tmp/v5-recovery-XXXXXX)
./scripts/evaluate-grasps.sh --gpu "$G" --unified --expert K1 --output-dir "$D/demo"
"$E" recovery --source "$D/demo" --kind missed_pick --agent prepare --dry-run
for K in after_pick missed_pick after_transport off_target; do
  "$E" --gpu "$G" recovery --source "$D/demo" --kind "$K" --agent prepare --output-dir "$D/start-$K"
done
for P in continue feedback; do
  "$E" --gpu "$G" recovery suite --starts "$D"/start-* --agent "$P" --output-dir "$D/test-$P"
done
"$E" recovery summarize "$D"/test-*/item_*
```

`suite` 只接受已经现场核验的 `prepare` 起点，拒绝重复项和没有正常对照的偏离组。每次运行重新打乱题序，逐项复核交接状态。每个回合目录只用序号命名。评测方保存 `schedule.json`、`summary.json` 和私有答案。需要诊断单题时，可以直接给 `recovery` 传入相同的 `--source`、`--kind` 与 `--verify-start`。

使用历史真实失败时，给 `--kind failed_approach` 同时提供 `--source` 成功来源和 `--failed-from` 抵近失败来源。两份来源的场景和重置条件须一致。多个案例时加 `--case I2-native-101`。多次重抓轨迹、仅导出图像的参考回合和涉及额外关节指令的来源不能用作原始轨迹。

## 被测系统能看到什么

`continue` 只选择原计划下一步。`feedback` 在第一次决策用实测夹宽和公开计划偏差决定是否返回观察位或修正位置。这两个控制器都不调用大模型。外部系统使用 `--agent socket --agent-id 名称 --endpoint /绝对路径/agent.sock`。由评测方启动任务，代理独立监听本机 Unix 套接字，每次连接收一行 JSON，再发回一行 JSON。正式盲测要随机混排，策略进程不应有读取私有任务目录或评测进程的权限。协议隔离不等同于操作系统沙箱。

每次只发送原指令、原计划下一技能和末端参考、剩余仿真秒数、当前目标序号、腕视 RGB 与毫米深度 PNG（Base64，深度 0 为无效）、相机内外参、基座和关节状态、最近一秒 10 Hz 的末端位姿、实测夹宽和控制命令，以及此前动作。位置用米，四元数为 wxyz。没有物体真值位姿、掩码、失败标签、评分、私有路径或未来轨迹。计划与本体反馈是可用线索，不能把该设定称为纯视觉测试。

第一次回答可报 `normal`、`empty`、`approach`、`misaligned` 或 `unknown`，省略按未判断处理。每次只选一个动作。收到下一次真实观测后可以改计划。

```json
{"diagnosis":"empty","skill":"reobserve"}
```

```json
{"diagnosis":"misaligned","skill":"move","delta_m":[0,0.12,0],"jaw":"keep","yaw_rad":0}
```

- `observe` 等待 0.25 s。`move` 在世界坐标系平移最多 0.30 m，可选偏航角与夹爪 `open`、`close`、`keep`。`reobserve` 张爪并平滑回到观察位。每一步都消耗仿真时间。
- `pick`、`transport`、`place`、`withdraw` 使用原始轨迹的相应命令段，从当前指令位姿起步并保留偏差。放置技能不会自动消除运输终点误差。`next` 执行转场，A3 需完成三颗，I3 需先交付工件再插销。`finish` 或 `abort` 结束。宣告结束不能使物理判分通过。
- 交接后最多 24 次决策，额外时间预算等于该作业原总预算，配对组相同。前缀耗时与推理墙钟时间分列。代理响应每次限 60 s 和 4096 字节。无效动作或超时记策略失败。

### 接入 VLM 或自己的 Harness

[独立代理](../src/ambench_harness/recovery/agent.py)可以调用项目已有的 VLM 客户端。下例假定已有一个本机兼容服务，模型名由环境变量给出。仅在显式运行该命令时发送腕视 RGB、4×4 深度中位数、相机参数与公开的指令和反馈。原生 AM-Bench 服务使用 `--backend native`。如需密钥，在代理进程单独配置 `RECOVERY_VLM_API_KEY`，不要放入评测命令。

```bash
PYTHONPATH=src python -m ambench_harness.recovery.agent --socket "$D/agent.sock" \
  --url http://127.0.0.1:8000/v1 --backend openai --model "$MODEL"
```

自定义 Python 策略用 `--policy my_harness:decide` 替换 `--url`、`--backend`、`--model` 三项。`decide(packet)` 接收完整公开观测，返回上述动作字典。在另一个终端中给评测命令传入 `--agent socket --agent-id my_harness --endpoint "$D/agent.sock"`。同一模型不同提示、工具或记忆配置使用不同的 `--agent-id`。不提供外部代理时，程序不会自动联系任何模型。

## 如何看分

先看 `manifest.json`、`score.json`，再查 `episode/recovery/` 下的 `view_*.json`、`trajectory.npz`、`result.json` 和可选连续录像。判分沿用 [V5 抓取、交付和撤离条件](WORK_ORDERS.md)。失去夹持、干扰绿果、先交付的果实离开箱体、工件与销不满足安装条件均影响最终成绩。

| 指标 | 分母 | 分子 |
|---|---|---|
| 偏离检出率 | 有效异常题 | 首次明确报告某种异常 |
| 正常误报率 | 有效正常题 | 首次报告异常 |
| 干预率 | 正常题和异常题分别统计 | 首个非观察动作偏离原计划 |
| 类型诊断率 | 有效异常题 | 首次报告与实际类型一致 |
| 局部恢复率 | 有效异常题 | 重新满足持稳或持物到区条件 |
| 交付率 | 有效异常题，正常题另列 | 完成原作业全部物理判据 |
| 检出、恢复并交付 | 有效异常题 | 三项同时成立 |

按 `all` 查看全部有效题，按 `common` 比较所有代理共同验证的起点。未回答计入弃答率。恢复时间仅统计达成恢复条件的回合，额外完成时间仅比较同一策略正常与偏离两题均成功的配对。没有样本时返回空值。单个演示种子的配对用于调试，论文评测应固定多种子、留出未调参的场景，分别汇报真实失败和人工扰动。
