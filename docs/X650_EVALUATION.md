# X650 统一评测与五阶段

在仓库根目录使用 [x650_eval.py](../scripts/x650_eval.py)。同一条命令管理计划、执行、查询、复核与汇总。基础 Benchmark 可以脱离大模型运行。视觉模型只在所选方法需要时加载。

## 一个任务如何完成

以取新灯安装为例，操作者给出任务指令。智能体先理解工单、选择技能，再找灯和工位，估计位置，飞近备件车并夹取，运输后再次对准，插入、释放并撤离。智能体可以在途中核验和调整。终止之后，独立裁判读取物理轨迹和终态。首次失败保留，裁判不会替策略选择新动作或重试。

[原 Harness](../src/ambench_harness/stage_report.py)按五类能力组织工具证据。[X650 阶段定义](../src/ambench_harness/x650/evaluation/phases.py)沿用这五类。每单可反复调用同一类能力。以 A3 为例，第二颗果实要重新观察、定位和抵近。恢复也可以发生在抵近途中。任务规划在这些技能之前，最终裁判在执行之后。

| 阶段 | 输入与输出 | 当前能单独测什么 | 仍缺什么 |
|---|---|---|---|
| 1 · `search` 建图与搜索 | 指令和观测历史 → 选视角或提交候选视图 | 保留 `evaluate_search` 接口 | 独立搜索起点、地图、找对目标和视角覆盖裁判。远景拍摄不计搜索成绩 |
| 2 · `perception` 识别、分割与三维定位 | 近景 RGB、公开目标描述 → 像素位置、掩码 | 九任务同一批合格近景，指点命中、SAM 分割 IoU | 独立三维位置误差，及多物体远景识别的统一单测 |
| 3 · `navigation` 导航、抵近与对齐 | 上游估计、机载深度与本体反馈 → 轨迹和近场交接 | 保留 `evaluate_navigation` 接口，全程可看是否进入近场 | 独立抵近和对齐起点、稳定与安全交接裁判 |
| 4 · `operation` 抓取或接触操作 | 近场观测、允许方向和本体反馈 → 接触动作 | 九任务逐目标独立抓取。全程另记推门、运输、释放、放稳或插入、撤离 | 运输、装配、放置和撤离还缺跨任务统一的独立物理复位 |
| 5 · `recovery` 核验与恢复 | 动作历史、误差反馈与预算 → 继续、重规划或停止 | K1、A1 抵近中断，按同种子配对单次和反馈决策 | 九任务通用故障起点。当前配对自正常起点运行，抵近时施加偏离，不等同任意故障复位 |

选到没有独立运行器的阶段时，入口在创建输出目录前退出并给出缺项。没有证据的阶段显示“未测”。当前自主整单起于预设工位附近，机器人姿态按无噪测量提供。不能据此主张未知地图探索、全部三维识别或全程避碰已解决。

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
| `autonomy` | 自主整单，公开工单、近远景视觉、本体反馈和技能组合。默认 `joint` 和 `roles`，可用 `--grounding` 指定其一。高位工业工位默认 `seeded`，可显式选择固定布局 |
| `recovery` | `stage --stages recovery` 的简写。默认 `depth`，可用 `--recovery-modes depth vlm`。仅 K1、A1 |
| `all` | 辅助整单、已接入的感知和操作、两组自主整单、受扰配对，分组顺序执行。显式传 `--stages` 可选阶段子集。辅助与自主的输入权限和工业布局不同，禁止合并成功率 |

## 在服务器运行

先完成[环境准备](X650_INSTALL.md)。设置 `X650_ARC_BUILD` 指向原生 ARC 求解器。使用视觉模型时，`QWEN` 指向本地检查点，`SAM` 指向已有分割模型。为每个批次准备新的输出路径。可用 `--kit-roots` 给出预热且专用的多个 Kit 缓存。

~~~bash
# 无需模型，先跑几何辅助整单和独立抓取
python -uB scripts/x650_eval.py run --suite full --seed 41 --gpu 0 1 --output "$OUT/full"
python -uB scripts/x650_eval.py run --suite stage --stages operation --seed 41 --gpu 0 1 --output "$OUT/op"

# 固定同一批观测，测指点、分割及三种物理抓取，再另做反馈决策配对
python -uB scripts/x650_eval.py run --suite stage --stages perception operation recovery \
  --perception pointing segmentation --stage-methods stable surface segmented \
  --seed 42 --gpu 1 2 3 --model-gpu 0 --model "$QWEN" --sam "$SAM" \
  --share-idle-model-gpu --resource-wait-s 900 --output "$OUT/stages"

# 模型看图选技能，九项任务从公开初始工位运行
python -uB scripts/x650_eval.py run --suite autonomy --seed 41 42 \
  --gpu 1 2 3 --model-gpu 0 --model "$QWEN" --allow-model-swap --per-gpu 4 \
  --video --output "$OUT/autonomy"
~~~

- 只选 `perception` 时仅做合格输入准备和冻结图像测量。默认指点，加 `--perception segmentation` 时同时执行其依赖的指点。SAM 用模型卡依次加载。准确实例掩码只供专家验收和离线评分。
- 单选 `operation` 默认 `stable`，给定准确掩码和深度。合选 `perception operation` 默认增加 `surface`，从 RGB 指点和深度估计目标区域。指定分割后还增加 `segmented`。可手动选 `--stage-methods`。直接选择依赖视觉的方法仍会先生成对应输入。独立阶段的图像准备、离线推理和物理抓取分别登记。
- 合选 `recovery` 时只对所选任务中的 K1、A1 建立恢复对照。只运行恢复时显式选择其他任务会报错。正常、中断、单次、反馈组合全部保留。策略没有请求就不增加动作。另有 [K3 推门决策](X650_RECOVERY_DECISION.md)和 [A3 连续采收](X650_SEQUENCE_DECISION.md)专项。
- `--physics-device` 默认 `cuda:0`，每个进程只看到按 UUID 分给它的卡。ARC 求解、场景建立、渲染、推理的耗时分别计算。`--per-gpu` 是上限，实际并发取决于可用显存、主机内存、内存压力、缓存数和磁盘。使用同一用户的资源锁协调多队列。
- `--model-gpu` 与 `--gpu` 必须分开。`--allow-model-swap` 只在自主组装载模型前允许交换一张候选卡，保留请求和实际分配。`--share-idle-model-gpu` 允许不加载模型的步骤使用已释放的模型卡。`--resource-wait-s` 只约束装载模型前的资源等待。没有任何因低分而自动重跑的逻辑。
- 模型每批最多预留 512 次调用。联合定位每单最多 6 次，分步定位每单最多 10 次。两组同时选用时共享同一组种子边界。九任务各 10 个种子会按 5 个种子一组展开，每种方法两个批次。模型调用预算不等于实际调用次数。

## 查进度、复核和比较

~~~bash
python scripts/x650_eval.py status --input "$OUT/stages"
python scripts/x650_eval.py verify --input "$OUT/stages"
python scripts/x650_eval.py report --input "$OUT/stages" --output "$OUT/stages-report"
python scripts/x650_eval.py report --input "$OUT/op" --pair "$OUT/full" --output "$OUT/paired"
~~~

- `evaluation.json` 保存事前矩阵和运行选项，`state.json` 记录外层进度，`logs/` 每步一个日志。子目录保留原始计划、观测、回执和裁判结果。`status` 只读最后落盘的检查与进程记录，检查数包括判分失败的任务。异常退出单列。
- `verify` 调用原裁判复查物理记录和模型回执。需要匹配运行时的代码和依赖。旧实验应用原始源码快照复核。`report` 依据已有判分离线出表，不会重新飞行。未完成的批次禁止作为完整样本发布。旧自主批次可直接传入单组计划目录，或包含 `joint/results` 和 `roles/results` 的父目录。
- `report.md` 供人阅读，`summary.json` 包含各任务、各目标、各条件及阶段配对明细。三个分母分别是计划目标、实际进入抓取的机会和完整工单。未进入保留在计划目标中。分母为零时不给百分比。
- 感知到操作按工单、种子、目标序号、同一份观测摘要核对。只有实际使用视觉结果的抓取方法才计算依赖。分别统计指点命中与未命中、掩码 IoU 达标与未达标时抓稳多少。`stable` 独立于指点质量。
- 辅助整单和独立抓取用相同的任务、种子、物理设备、求解器路径、目标次序与对应算法配对。记录两边都成功、仅一边成功、两边都失败、连续未进入。起点偏差、可见性和前序动作同时变化时，差值只能描述关联。
- 自主整单中，首个运动请求、进入近场、至少一次抓稳、最终交付按工单记录。独立抓取和多目标覆盖按目标另算。进入近场不等于通过独立抵近验证。受扰救回要求同条件单次策略失败，反馈策略实际执行重规划且完成整单。
