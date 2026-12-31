# 从抓取到完整交付，六个公开实现怎样划分责任

这里核对的是论文与源码。没有在 X650 上复现这些项目的论文成绩。所有源码链接都固定到实际查阅的提交。重点是判断谁给目标、谁决定动作、哪一步才算成功。

## 空中操作

**AMBench** 同时报告任务成功和子任务完成情况。柠檬脱枝与入接收区分开检查，交付还要检查松爪。开柜与抬起罐体也分开记。专家脚本读取对象位置，因此专家成功能说明场景可完成，不能证明自主定位。见[论文评测设置](https://arxiv.org/html/2609.00641v1#S4.SS1)、[采摘裁判](https://github.com/ambench/ambench/blob/60bf5b73041df4eab571f7d9f0a297aeecbf2e0d/source/ambench/ambench/tasks/lemon_harvesting/lemon_harvesting_env.py#L66-L116)、[柜门裁判](https://github.com/ambench/ambench/blob/60bf5b73041df4eab571f7d9f0a297aeecbf2e0d/source/ambench/ambench/tasks/cabinet_pick_place/cabinet_pick_place_env.py#L39-L61)及[示范脚本](https://github.com/ambench/ambench/blob/60bf5b73041df4eab571f7d9f0a297aeecbf2e0d/source/ambench/ambench/policies/scripted/lemon_harvesting.py#L43-L77)。

**AM-Planner** 用任务文件描述推、拉、提、按等动作的端点和引导点，规划器在约束下生成运动。可以将轨迹生成做成复用模块，同时把目标从哪里来写清楚。给定端点的结果只能说明这种输入条件下的规划能力。见[任务文件](https://github.com/SYSU-HILAB/am-planner/blob/7ea9a0a4c5a338efee1bf97c7f7e3e638e7d0d5d/src/plan/plan_manage/launch/tasks.yaml#L1-L48)和[规划实现](https://github.com/SYSU-HILAB/am-planner/blob/7ea9a0a4c5a338efee1bf97c7f7e3e638e7d0d5d/src/plan/plan_manage/src/plan_manage.cpp#L405-L485)。

## 固定基座与长序列

**FetchBench** 将抓取候选与运动规划分开。以 Contact-GraspNet 和 cuRobo 的组合为例，它还要接近、闭爪、取出并检查扰动。终点是取到自由空间，未要求装配。另有显式多次尝试的策略实现。给定抓取候选的比较和整任务比较可以共用下游执行器，每个策略的尝试预算仍需报告。见[论文](https://proceedings.mlr.press/v270/han25a.html)、[执行代码](https://github.com/princeton-vl/FetchBench-CORL2024/blob/2ed02606aff62372e842d6238517ebc248500da6/InfiniGym/isaacgymenvs/tasks/fetch/fetch_ptd_curobo_cgn_beta.py#L180-L270)、[成功判据](https://github.com/princeton-vl/FetchBench-CORL2024/blob/2ed02606aff62372e842d6238517ebc248500da6/InfiniGym/isaacgymenvs/tasks/fetch/fetch_base.py#L1082-L1121)及[重复尝试策略](https://github.com/princeton-vl/FetchBench-CORL2024/blob/2ed02606aff62372e842d6238517ebc248500da6/InfiniGym/isaacgymenvs/tasks/fetch/repeat/fetch_ptd_curobo_cgn_beta_rep.py#L43-L145)。

**IndustReal** 在序列里编排拾取、转移、插入和夹爪操作。插入有自己的目标和反馈状态。论文表 III 对 8 mm 圆柱的拾取、单独插入以及连续作业分别报告 19/20、7/10 和 7/10。三个实验起点和分母不同，不能相乘或用相除推算误差传递。见[论文表 III](https://arxiv.org/pdf/2305.17110#page=9)、[序列配置](https://github.com/NVlabs/industreallib/blob/72a964b9a00cd15b4fc54b7b0eda74454b8b05e9/src/industreallib/sequences/instance_configs/pick_place_insert_pegs.yaml#L5-L24)、[插入配置](https://github.com/NVlabs/industreallib/blob/72a964b9a00cd15b4fc54b7b0eda74454b8b05e9/src/industreallib/tasks/instance_configs/insert_pegs.yaml#L5-L44)和[插入技能](https://github.com/NVlabs/industreallib/blob/72a964b9a00cd15b4fc54b7b0eda74454b8b05e9/src/industreallib/tasks/classes/industreal_task_insert.py#L29-L76)。

**CALVIN** 既有独立单步也有连续序列。整段开始时重置环境，各子任务间沿用物理状态，策略可重新初始化。失败即停的协议测连续完成长度，不能把被截断的后续阶段当作已尝试。见[连续评估](https://github.com/mees/calvin/blob/fa03f01f19c65920e18cf37398a9ce859274af76/calvin_models/calvin_agent/evaluation/evaluate_policy.py#L124-L172)、[单步评估](https://github.com/mees/calvin/blob/fa03f01f19c65920e18cf37398a9ce859274af76/calvin_models/calvin_agent/evaluation/evaluate_policy_singlestep.py#L34-L53)和[统计实现](https://github.com/mees/calvin/blob/fa03f01f19c65920e18cf37398a9ce859274af76/calvin_models/calvin_agent/evaluation/utils.py#L77-L91)。

**ReKep** 用约束表达分阶段目标和动作途中的要求。执行器可以在状态变化后重规划、回退。该仿真实现使用模拟器位姿更新关键点，跨方法比较时应披露跟踪来源。见[论文](https://arxiv.org/abs/2409.01652)、[执行循环](https://github.com/huangwl18/ReKep/blob/63c43fdba60354980258beaeb8a7d48e088e1e3e/main.py#L118-L148)和[关键点跟踪](https://github.com/huangwl18/ReKep/blob/63c43fdba60354980258beaeb8a7d48e088e1e3e/environment.py#L146-L208)。

## 对本项目的取舍

1. 保留各抓取方法可直接参加的独立阶段。每个方法使用同批合格观测与相同安全约束，报告拒绝原因、持有成功与计划覆盖。
2. 固定下游工序的九项连续对照揭示上游误差如何影响运输、对位和撤离。对位技能的改进单设实验臂，逐对核查抓取前的观测和命令。
3. 自主轨道单列原始传感器、允许的任务文本、本体状态、技能请求和裁判结果。禁止让策略接收实例 ID、目标坐标、完成标记或下一个目标列表。
4. 正常、偏离与恢复使用同初态配对。报告未触发率、正常回合误触发率、请求次数、重规划后到位率和最终交付，分别回答发现、恢复与完成三个问题。撤离前必须检查是否持物，不能让裁判自动重试。
5. 三果连续采收需要区分“首个失败即停”和“丢失后继续其余目标”。后者要求策略发现失败并选择后续动作。无论是否继续，缺一颗都不能给整单成功。
