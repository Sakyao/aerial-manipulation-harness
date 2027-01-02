# X650 统一评测与五阶段

在仓库根目录使用 [x650_eval.py](../scripts/x650_eval.py)。同一条命令管理计划、执行、查询、复核与汇总。基础 Benchmark 可以脱离大模型运行。视觉模型只在所选方法需要时加载。

## 一个任务如何完成

以取新灯安装为例，操作者给出任务指令。智能体先理解工单、选择技能，再找灯和工位，估计位置，飞近备件车并夹取，运输后再次对准，插入、释放并撤离。智能体可以在途中核验和调整。终止之后，独立裁判读取物理轨迹和终态。首次失败保留，裁判不会替策略选择新动作或重试。

[原 Harness](../src/ambench_harness/stage_report.py)按五类能力组织工具证据。[X650 阶段定义](../src/ambench_harness/x650/evaluation/phases.py)沿用这五类。每单可反复调用同一类能力。以 A3 为例，第二颗果实要重新观察、定位和抵近。恢复也可以发生在抵近途中。任务规划在这些技能之前，最终裁判在执行之后。

| 阶段 | 输入与输出 | 当前能单独测什么 | 仍缺什么 |
|---|---|---|---|
| 1 · `search` 建图与搜索 | 指令和观测历史 → 选视角或提交候选视图 | 偏置起点、两次相邻视野扫描、表面地图增量、合格近景覆盖和首次合格时间 | 未知地图的全局探索和语义目标确认 |
| 2 · `perception` 识别、分割与三维定位 | 近景 RGB、公开目标描述 → 像素位置、掩码 | 九任务同一批合格近景，指点命中、SAM 分割 IoU、可见表面三维中心误差 | 完整物体位姿及多物体远景识别的统一单测 |
| 3 · `navigation` 导航、抵近与对齐 | 上游估计、机载深度与本体反馈 → 轨迹和近场交接 | 给定正常或偏移航点，测腕部扫掠、到位及近景是否合格 | 全机避障、任意距离规划、装配前精对齐的独立测试 |
| 4 · `operation` 抓取或接触操作 | 近场观测、允许方向和本体反馈 → 接触动作 | 九任务逐目标独立抓取。全程另记推门、运输、释放、放稳或插入、撤离 | 运输、装配、放置和撤离还缺跨任务统一的独立物理复位 |
| 5 · `recovery` 核验与恢复 | 动作历史、误差反馈与预算 → 继续、重规划或停止 | K1、A1 抵近中断，按同种子配对单次和反馈决策 | 九任务通用故障起点。当前配对自正常起点运行，抵近时施加偏离，不等同任意故障复位 |

各阶段的独立测试覆盖范围不同。没有证据的阶段显示“未测”。当前自主整单起于预设工位附近，机器人姿态按无噪测量提供。不能据此主张未知地图探索、全部三维识别或全程避碰已解决。

## 先看计划

只需要 Python 3.10 或更新版本。`list` 和 `plan` 不加载 Isaac、模型、驱动或求解器。种子逐个列出。下面的种子是命令示例。

~~~bash
python scripts/x650_eval.py list
python scripts/x650_eval.py plan --suite stage --stages operation --seed 41
python scripts/x650_eval.py plan --suite stage --stages perception operation recovery --seed 41
python scripts/x650_eval.py plan --suite autonomy --seed 41 42 43 44 45
~~~

| 实验 | 目的与边界 |
|---|---|
| `stage` | 显式选 `--stages`，分别测已接入的子问题。九任务每种子有 12 个抓取目标。A3 三个、I3 两个，其他各一个。专家准备飞行数与目标数分开 |
| `full` | 辅助整单，默认 `geometry`，可同时指定 `--full-methods geometry mask`。使用共同对位技能和提供的装配轴。专家提供抵近、前置与交付，目标使用实例掩码 |
| `autonomy` | 自主整单，公开工单、近远景视觉、本体反馈和技能组合。默认 `--policy dynamic`，加 `joint roles` 可在同一批种子上运行固定工具对照。高位工业工位默认 `seeded`，可显式选择固定布局 |
| `recovery` | `stage --stages recovery` 的简写。默认 `depth`，可用 `--recovery-modes depth vlm dynamic`。仅 K1、A1 |
| `all` | 辅助整单、五个独立阶段和三组自主整单，分组顺序执行。显式传 `--stages` 可选阶段子集。辅助与自主的输入权限和工业布局不同，禁止合并成功率 |

## 搜索和抵近怎么测

- [视点运行器](../src/ambench_harness/x650/evaluation/inspection.py)单独初始化每一个目标。实例标记和标称视点只用于起点构造与事后判分。搜索只收到指令、腕部 RGB-D、标定、本体和剩余预算。导航另收到一个指定航点。后者测已给估计条件下的抵近，不能据此推断智能体自己找到了目标。
- 搜索沿相机左右轴偏离 43–49 厘米，`@mirror` 在同一场景反转起点方向。策略决定两次横移的顺序。每次换视后采集近景，直到提交或停止。裁判要求起始缺少合格视图、移动后至少一张合格、表面地图有新增、目标未被显著推移。首次合格耗时按仿真步计算，不包括模型等待。两张图均按预先选定的扫描方案采集，裁判不会中途提示是否拍到。
- 抵近从光轴方向退开 25–32 厘米并施加横向偏移。可选 `@30`、`@60` 给目标航点加入 30 或 60 毫米的横向误差。到位后检查图像、稳定性和目标位移，另记相对标称位的误差。路径被安全检查拒绝会记为失败。
- `dynamic` 在独立搜索或抵近开始时选择一次算法。每次决策独立保存首帧摘要、提示词、候选工具、回复与所选实现。固定策略不需要模型。搜索的主指标是可用视野覆盖。第一次换视的命中率更容易区分视角顺序。
- 统一入口物理步骤默认 `--transport ros2`。[配置 ROS 2](X650_ROS.md) 后运行。显式选 `--transport direct` 可做进程内控制对照。选择 `arc_frontier`、`arc_astar` 或 `arc_spline` 必须使用 ROS 2 并给出 `X650_ARC_PLANNER`。动态菜单仅在已配置可执行文件时提供 ARC 本地规划。指定了无效配置会报错。

## 在服务器运行

先完成[环境准备](X650_INSTALL.md)。设置 `X650_ARC_BUILD` 指向原生 ARC 求解器。使用视觉模型时，`QWEN` 指向本地检查点，`SAM` 指向已有分割模型。为每个批次准备新的输出路径。可用 `--kit-roots` 给出预热且专用的多个 Kit 缓存。

~~~bash
# 固定策略测局部视点和抵近
python -uB scripts/x650_eval.py run --suite stage --stages search navigation \
  --search-methods sweep sweep@mirror frontier frontier@mirror arc_frontier arc_frontier@mirror \
  --navigation-methods nominal nominal@30 nominal@60 cautious arc_astar arc_spline \
  --seed 41 --gpu 1 2 --output "$OUT/views"

# 在相同场景用模型选工具
python -uB scripts/x650_eval.py run --suite stage --stages search navigation \
  --search-methods dynamic dynamic@mirror --navigation-methods dynamic \
  --seed 41 --gpu 1 2 --model-gpu 0 --model "$QWEN" --output "$OUT/choices"

# 无需模型，先跑辅助整单和独立抓取
python -uB scripts/x650_eval.py run --suite full --seed 41 --gpu 0 1 --output "$OUT/full"
python -uB scripts/x650_eval.py run --suite stage --stages operation --seed 41 --gpu 0 1 --output "$OUT/op"

# 固定同一批观测，测指点、分割及三种物理抓取，再另做反馈决策配对
python -uB scripts/x650_eval.py run --suite stage --stages perception operation recovery \
  --perception pointing segmentation --stage-methods stable surface segmented \
  --seed 42 --gpu 1 2 3 --model-gpu 0 --model "$QWEN" --sam "$SAM" \
  --share-idle-model-gpu --resource-wait-s 900 --output "$OUT/stages"

# 模型看图选技能，九项任务从公开初始工位运行
python -uB scripts/x650_eval.py run --suite autonomy --policy dynamic joint roles --seed 41 42 \
  --gpu 1 2 3 --model-gpu 0 --model "$QWEN" --allow-model-swap --per-gpu 4 \
  --video --output "$OUT/autonomy"
~~~

- 复用已经飞过的整批专家观测可加 `--prepared-inputs "$OUT/op/inputs"`。需要原始物理文件、计划和每个进程的退出凭证。入口要求任务、种子、设备、控制链路、求解器和标定相符，复核全部观测后在新目录复制证据并记录出处。缺项会停止。它不重飞准备阶段，不复用已有抓取成绩。
- 同一批观测若已完整执行指点、分割，可同时加 `--prepared-perception "$OUT/op"`。传入包含 `points/`、`masks/` 的父目录。保存四份预测和评分文件的摘要，复核指令、图像、像素、区域和分数。只选指点时只取指点文件。复用阶段无需加载模型，其他需要模型的步骤仍须提供模型资源。输入或预测不匹配时停止，原目录不变。
- USD 场景会写入贴图绝对路径。跨部署复用时，将 `AMBENCH_TEXTURES` 设为采集时的 `src/ambench_harness/unified/textures` 绝对路径。启动前检查已存引用，每张外部贴图须与当前包逐字节相符。场景和工单的完整摘要仍需匹配。
- 只选 `perception` 时仅做合格输入准备和冻结图像测量。默认指点，加 `--perception segmentation` 时同时执行其依赖的指点。SAM 用模型卡依次加载。准确实例掩码只供专家验收和离线评分。
- 单选 `operation` 默认 `stable`，给定准确掩码和深度。合选 `perception operation` 默认增加 `surface`，从 RGB 指点和深度估计目标区域。指定分割后还增加 `segmented`。可手动选 `--stage-methods`。直接选择依赖视觉的方法仍会先生成对应输入。独立阶段的图像准备、离线推理和物理抓取分别登记。
- 合选 `recovery` 时只对所选任务中的 K1、A1 建立恢复对照。只运行恢复时显式选择其他任务会报错。正常、中断、单次、反馈组合全部保留。策略没有请求就不增加动作。另有 [K3 推门决策](X650_RECOVERY_DECISION.md)和 [A3 连续采收](X650_SEQUENCE_DECISION.md)专项。
- `--physics-device` 默认 `cuda:0`，每个进程只看到按 UUID 分给它的卡。ARC 求解、场景建立、渲染、推理的耗时分别计算。`--per-gpu` 是上限，实际并发取决于可用显存、主机内存、内存压力、缓存数和磁盘。使用同一用户的资源锁协调多队列。
- `--model-gpu` 与 `--gpu` 必须分开。`--allow-model-swap` 只在自主组装载模型前允许交换一张候选卡，保留请求和实际分配。`--share-idle-model-gpu` 允许不加载模型的步骤使用已释放的模型卡。`--resource-wait-s` 只约束装载模型前的资源等待。没有任何因低分而自动重跑的逻辑。
- 模型每批最多预留 512 次调用。联合定位每单预留 6 次，分步定位 10 次，动态选择 28 次。同一个自主对照按最大预算共享种子边界。三组一起测九任务各 10 个种子时，每组每批 2 个种子，共 5 批。模型调用预算不等于实际调用次数。

## 查进度、复核和比较

~~~bash
python scripts/x650_eval.py status --input "$OUT/stages"
python scripts/x650_eval.py verify --input "$OUT/stages"
python scripts/x650_eval.py report --input "$OUT/stages" --output "$OUT/stages-report"
python scripts/x650_eval.py report --input "$OUT/op" --pair "$OUT/full" --output "$OUT/paired"
~~~

- `evaluation.json` 保存事前矩阵和运行选项，`state.json` 记录外层进度，`logs/` 每步一个日志。子目录保留原始计划、观测、回执和裁判结果。`status` 只读最后落盘的检查与进程记录，检查数包括判分失败的任务。异常退出单列。比如独立抓取“进度 3/24 已检查”表示计划 24 项中已有 3 项经过检查。每种方法的抓稳分母只包括有明确判分的样本，不能把进度读成成功率。
- `verify` 调用原裁判复查物理记录和模型回执。需要匹配运行时的代码和依赖。旧实验应用原始源码快照复核。`report` 依据已有判分离线出表，不会重新飞行。未完成的批次禁止作为完整样本发布。旧自主批次可直接传入单组计划目录，或包含 `joint/results` 和 `roles/results` 的父目录。
- `report.md` 供人阅读，`summary.json` 包含各任务、各目标、各条件及阶段配对明细。三个分母分别是计划目标、实际进入抓取的机会和完整工单。未进入保留在计划目标中。分母为零时不给百分比。自主和恢复试验还会并列显示物理终态、停止记录、是否进入抓取和抓稳进度。终态显示没有拿到物品时，先查决策和执行迹线，避免把未到达当成夹爪失误。
- [三维误差](../src/ambench_harness/x650/evaluation/localization.py)只在评分时计算。用轴向深度和内参把可用像素反投影至相机系，对预测区域及实例标注各自求可见点均值，报告两点距离的毫米值。区域为空或没有有效深度时不给误差值，并报告可估计目标数和原始分母。遮挡和透视会改变可见中心，不能按物体质心或完整六自由度位姿解读。按抓稳与未抓稳分组时，必须是同一输入且抓取使用的区域摘要一致。
- 感知到操作按工单、种子、目标序号、同一份观测摘要核对。只有实际使用视觉结果的抓取方法才计算依赖。分别统计指点命中与未命中、掩码 IoU 达标与未达标时抓稳多少。`stable` 独立于指点质量。
- 辅助整单和独立抓取用相同的任务、种子、物理设备、控制链路、求解器路径、目标次序与对应算法配对。记录两边都成功、仅一边成功、两边都失败、连续未进入。起点偏差、可见性和前序动作同时变化时，差值只能描述关联。
- 自主整单中，换视、定位后发出运动、进入近场、至少一次抓稳、最终交付按工单记录。独立抓取和多目标覆盖按目标另算。进入近场不等于通过独立抵近验证。受扰救回要求两组均实际执行抵近、同条件单次策略失败、反馈策略实际执行重规划且完成整单。抵近前停止的试次仍计入整单分母。
