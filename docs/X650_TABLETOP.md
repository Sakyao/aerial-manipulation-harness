# 只看机载观测的桌面搬运

当前覆盖 K1 和 A1。两者都有一个可夹物和一个较大的浅盘。任务类型预先限定为俯视拾取与放置。九任务专家流程不参与这两条自主路线。此试验不能证明已解决任意空间中的搜索、开门、采摘或装配。

## 信息如何流动

1. 环境只在开局建立场景。两项任务从同一个载机站位出发，初始世界位置为 `[-0.70, 0, 2.735]` 米。起点不随任务、物体或种子移动。悬停一秒后采集第一帧。场景初始化、建模和记录器持有物体状态。
2. [执行器](../src/ambench_harness/x650/tabletop_trial.py)关闭腕部实例分割。将 RGB、轴向深度、相机内参、由机械臂正运动学得到的相机位姿及机体位置复制给[独立策略进程](../src/ambench_harness/x650/tabletop_wire.py)。仿真本体状态被当作无噪声本体测量，尚无视觉里程计漂移。第三人称录像只供回看。
3. [定位与操作](../src/ambench_harness/x650/tabletop_policy.py)从深度构造水平面候选。结合夹爪开度、凸起、底面和边沿区分小件与接收区。地面像素更多时也保留桌面。若两个工作面都满足要求则拒绝。`depth` 要求每一类几何候选唯一。`vlm` 请求本地 Qwen3-VL-8B-Instruct 在腕部 RGB 中指出要拿的物体和要放的位置。只传图像及自然语言指令，保存原始答复和模型配置摘要。错误格式、拒答、指点未匹配和歧义均停机。禁止用几何结果偷偷补答。
4. 策略根据实测位置生成抵近轨迹，检查抵近后的目标误差。到达观察位置后取第二帧，用前帧估计的位置关联可见物，再从局部深度生成预测掩码。公开抓取接口复用 Geometry Search 和夹爪扫掠检查。运输和释放只用观测估计的桌面、物体和接收盘，没有专家取放路点。测到的走廊障碍可以阻止执行。没有验证遮挡后方及整机碰撞，无实机安全保证。
5. ARC 非线性 MPC 在 120 Hz 下跟踪参考。动作结束后，裁判用封存的物体轨迹判断抓取、转移、松手、稳定和撤离。首帧、近景、决策、参考、完整本体状态、求解器逐步记录、视频时标与退出凭据可复核。复核重建观测决策并重放原模型答复，不重新采样模型，也不能证明外部进程无法主动访问宿主机文件。

视觉模型在这里负责指点。Harness 负责预算、动作调度和反馈，通用技能负责感知和轨迹生成。没有把完整故障诊断委托给语言模型。

## 同种子对照

- 正常条件 `nominal` 保留完整的第一次抵近指令。偏离条件 `interrupted` 将第一次抵近指令的目标截短至路程的 48%，随后由控制器实际飞行。禁止改写机器人状态。
- `single` 到第一次实际抵近的位置观察并尝试后续动作。`feedback` 在误差超过 6 厘米且预算允许时可明确请求第二次抵近。控制器不会擅自补飞。两者共用 28 秒抵近预算和 42 秒操作预算。只允许一次实际抓放，不允许重抓。
- 对比时同时报告每个条件的任务数、模型调用数、识别失败、抵近误差、重规划次数、实际抓放次数和整单成功。正常组的重规划属于需要复核的误触发，没进入抵近的失败仍在整单分母内。以实测轨迹的仿真时钟计预算，模型加载与推理的真实耗时另记。独立控制器及固定开始姿态意味着这两项只能说明桌面场景内的能力。

## 运行与复核

在 Linux 项目根目录按[安装说明](X650_INSTALL.md)准备求解器、独立 Kit 缓存和本地模型。以下例子使用三张仿真卡，一张模型卡。只测试深度组时去掉模型参数并传 `--modes depth`。先加 `--dry-run` 查看完整试验矩阵。每次实际试验使用新的输出目录。

~~~bash
python -B -m scripts.x650_tabletop run --jobs K1 A1 --seed 1901 1902 1903 \
  --modes depth vlm --responses single feedback --conditions nominal interrupted \
  --gpu 0 1 2 --per-gpu 2 --kit-roots "${kits[@]:0:6}" --min-disk-gib 8 \
  --arc-solver "$X650_ARC_BUILD" --model "$MODEL" --model-gpu 3 --video \
  --output "$OUT/results"
python -B -m scripts.x650_tabletop verify --input "$OUT/results"
~~~

`plan.json` 是运行前的组合与源码记录。`progress.json` 里面的基础设施异常不得计为策略失败。`summary.json` 仅在全部完成和复算通过后生成。`events.json`、`survey.npz`、`close.npz`、`predicted_region.npy` 和 `grounding.json` 随实际进入的步骤产生。策略首帧拒绝时没有后续影像属于正常停止。

## 语言选择的成对干扰试验

这是单独的开发试验。对一个布局保持房间、物理物品、位置、盘子和起点不变，只替换语言工单和裁判追踪的目标。同一张厨房岛台上同时放一个罐和一个柠檬，奇偶种子交换两类物体的相对位置并加扰动。命令行中 K1 和 A1 在此只表示要罐或要柠檬的工单。不能将这个房间记入农业单果任务或原九任务成绩。

- 使用已经固定的桌面几何策略与模型指点策略。存在多个可搬候选时，原深度组应按既有规则报告歧义，不会静默选一个。模型只看第一张 RGB 和自然语言，点出物体及容器，后续仍使用相同的几何关联、近景采集、技能、限时和抓取检查。
- [场景与独立裁判](../src/ambench_harness/x650/tabletop_choice.py)记录两件物品从起飞前悬停结束至最后一个动作结束的轨迹。原交付裁判独立判定目标。若非目标的可见中心相对悬停后移动曾超过 10 毫米，整单也失败。最近平面中心关联小于 80 毫米是选取诊断，单靠选中不能给交付分。
- 每对独立运行都报告场景图层、初始物品位姿、相机内外参、深度与 RGB 的实际差异。另用[同图换指令](../scripts/diagnostics/x650_tabletop_language.py)消除渲染差异。每个种子固定取纯深度、罐头指令、名义条件、位置反馈组的第一张图。包括被拒绝的回合。让同一模型在单独上下文分别回答两条指令，结果冻结后才和场景对照。额外的最近图心候选不使用语言。该对照只评价感知与关联，绝不作为物理成功。
- 以布局为配对单位，列出拒绝、选对件、两条指令都正确的布局、保护物移动及最后交付。模型权重在相邻推理请求间可以复用，不复用历史回答。有效任务失败不重放。

~~~bash
python -B -m scripts.x650_tabletop run --paired-language --jobs K1 A1 \
  --seed 2301 2302 2303 2304 2305 2306 --modes depth vlm --responses feedback \
  --conditions nominal --gpu 0 1 2 --per-gpu 2 --kit-roots "${kits[@]:0:6}" \
  --arc-solver "$X650_ARC_BUILD" --model "$MODEL" --model-gpu 3 --video \
  --output "$OUT/results"
python -B -m scripts.x650_tabletop verify --input "$OUT/results"
python -B -m scripts.diagnostics.x650_tabletop_language run --model-gpu 3 \
  --input "$OUT/results" --output "$OUT/frozen"
python -B -m scripts.diagnostics.x650_tabletop_language verify --input "$OUT/results" --output "$OUT/frozen"
~~~
