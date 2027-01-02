# X650 独立抓取评测

这里测的是**给定合格的专家观测后，方法能否抓稳指定目标**。先固定工单和种子，再独立准备所有输入，最后让各方法从相同物理起点执行。九项任务共用 [高位工位套件](X650_BENCHMARK.md)、X650 倾转机体、原生 ARC 非线性 MPC 和原有物理裁判。无需大模型。

## 和完整任务的区别

| 范围 | 观察位和前序动作 | 统计方式 |
|---|---|---|
| 独立抓取 | 果墙支持按专家关键帧单独初始化。真实前序入口仍可用。单次曝光后验收，方法只接管指定抓取 | 按预登记目标统计抓稳率，先单独报告输入是否齐全 |
| 完整任务 | 从起点连续执行，保留站位、抓取与交付误差 | 按实际进入机会、全部计划目标和整回合分别统计 |
| 失败恢复 | 保留偏离状态，由被测决策层发现和处理失败 | 另报恢复行为与结果，基准不补拍、不代替决策层重试 |
每种子有 9 个回合、12 个目标。果墙默认使用随代码发布的标定库，每个目标在未扰动果墙上独立开始。I3 第二抓依赖先拆下旧灯并回收。不能为改善成绩而补拍、替换或丢弃进入失败的种子。

## 按专家关键帧初始化果墙

[标定与站位代码](../src/ambench_harness/x650/entry_bank.py)使用固定果墙坐标系，X 轴朝墙内，Y 轴沿墙，Z 轴朝上。样本是夹爪中心相对果实参考点的三个有符号位移，三项一起抽取。果实随机转动不改变墙的朝向。

1. 标定时复核已存档的专家准备工单、原始观测、控制器日志和实际轨迹。在观察动作结束、首次对准动作开始的交界处，按当时机身位姿和关节角计算实测夹爪中心。若轨迹正好结束于曝光，直接使用同一物理时刻的完整观测包。未到达、图像缺陷和机身未稳的样本单列原因。是否选用与曝光之后的抓取成绩无关。
2. 按测试种子、目标身份和预先指定的重复编号从库中确定一个样本。排除相同场景种子，同一颗果实换访问顺序或方法仍取相同偏移。旧种子参与调试时在计划的 `development_overlap` 中列明。未引入额外独立的三轴扰动。
3. 新果心加上这个位移，得到期望的夹爪位置。按 X650 正运动学推回机身复位点。库中同时保留实测朝向、臂姿和速度供分析。当前执行使用水平观察臂姿、零偏航、空爪悬停，避免把先前航程的残余角速度注入独立起点。
4. 在创建飞行器前，用标定和支撑顶点检查目标投影、相邻果实投影框，以及整机碰撞体与场景碰撞体的初始包围盒间距。计划投影边距至少 24 像素，初始间距大于站位误差上限。此项几何检查只覆盖起始姿态。之后仍须验收实拍观测并通过原有的运动安全检查。
5. 用 ARC 悬停 120 个物理步并曝光一次。在记录中，预热结束为第 0 步。检查整面墙是否仍处于初始位置，任何失败均记录，不补拍、不换点。测试时对齐冻结数据，调用同一几何抓姿与运动检查，只执行当前目标的对准、进爪、闭合和取出。仍按原始的取出与持续夹持规则评分。每个指定目标仅有一次机会，独立回合没有交付成绩。

标定库和起点分配只供准备与复核。被测算法拿不到专家位移、目标真值、任务编号、种子或历史抓点。随代码提供的标定库由固定摘要校验。另做标定时需要原始专家记录。标定过程不重飞轨迹。

## 本次验收规则

| 检查项 | 要求 |
|---|---|
| 图像 | 384 × 384，RGB 为有变化的三通道 uint8 图，标定与腕相机一致，光学外参与正运动学一致 |
| 实例与掩码 | 完全一致，至少 64 像素，四边最小留白 8 像素，最大八连通域占比至少 98% |
| 深度与遮挡 | 实例内每一点深度均在有效范围内，实测目标参考点投影位于目标实例内 |
| 运动状态 | 机体中心距指令站位不超过 15 毫米，线速度不超过 0.05 米/秒，角速度不超过 0.1 弧度/秒 |
| 姿态和夹指 | 机身姿态和各机械臂关节偏差不超过 2 度，每个手指距 31 毫米张开位置不超过 1 毫米 |

这些是本次独立评测的输入要求。规划余量用于容纳落稳、滚动和跟踪误差，实际以实拍检查为准。中心可见、轮廓连通仍不能排除所有局部遮挡，合格图像也不保证存在安全抓姿。缺少实例和状态的记录只能做图像诊断。


## 运行

先完成[环境自检](X650_INSTALL.md)。以下示例使用独立输出目录。标定库位于 [wall_keyframes.json](../src/ambench_harness/x650/wall_keyframes.json)，每次准备时验证摘要和样本字段。已有库可复用，不必为每个种子重新飞一趟专家完整轨迹。

~~~bash
args=(--gpu 0 1 --per-gpu 1 --kit-roots "$KIT_A" "$KIT_B" --arc-solver "$X650_ARC_BUILD" --min-disk-gib 8)
python -m scripts.x650_grasp_stage prepare "${args[@]}" --seed {1701..1710} --output "$ROOT/entries"
python -m scripts.x650_grasp_stage verify --input "$ROOT/entries"
python -m scripts.x650_grasp_stage run "${args[@]}" --input "$ROOT/entries" --methods stable midpoint --output "$ROOT/grasp"
python -m scripts.x650_grasp_stage verify --input "$ROOT/grasp"
~~~

准备阶段只验证进入状态及图像质量，不计为被测方法抓稳。stable 对应连续任务中的 geometry，midpoint 对应 mask。十个种子的准备计划含 110 条物理航次、120 个目标。单独报告每种方法的目标成功数与失败类型。进入和复飞过程中的故障、未覆盖目标及拒绝须保留。输入质量筛选本身可能影响分布，因此不能据此推算连续任务成绩。

## 不给方法实例掩码时

`pointed` 是另一条独立抓取条件。它使用相同的专家站位与观测准入。模型进程每次只收一张腕部 RGB 和一个公开目标短语，使用[近景指令](../scripts/x650_stage_pointing.py)中的统一模板。准备端只按被测物类别填入食品罐、成熟黄柠檬或灯泡。相同类别的物品共用同一个短语，包括 I3 的新旧两件。没有实例标识、种子、任务号、深度、参考点或前次回答。相同输入也各算一次推理。进程在本机同一用户下运行，未建立面对恶意代码的安全沙箱。

模型按 RGB 字节摘要排序接收请求。Qwen3-VL 以 bfloat16、贪心解码、最多 56 个新词元回答一个归一化点或不可见。全部原答先写盘，随后才按实例掩码在裁判端计算命中和掩码交并比。固定中心 `[500,500]` 使用同一个分割算法，是检验专家站位是否已把目标放在中心的对照。每条输入都保留，非法回答和拒绝不会请求第二次模型调用。

1. [指点工具](../src/ambench_harness/x650/point_object.py)优先提取点下方相对局部平面凸起的部分，没有合适支撑面时查找紧凑的连续深度表面。候选须含指点，大小以标定的夹爪行程限制。禁止根据实例掩码裁切、补全或吸附到最近的目标。深度缺失和不合格预测保留空掩码。
2. [物理执行](../src/ambench_harness/x650/grasp_stage.py)按已冻结图像的摘要和原答重新分割，只把预测掩码送给和 `stable` 相同的几何搜索和夹爪安全检查。不得退回实例掩码。各组在相同入口复飞，物理裁判将拒绝计为本目标未抓稳。
3. [独立复核](../src/ambench_harness/x650/grasp_stage_audit.py)按源输入重建候选与拒绝，侧向任务还逐段核对指令。离线复核只用已记录的回答，不重复模型推理。外部保存源码、输入计划、回答与输出的摘要以防混批。

~~~bash
src="$ROOT/entries"
dst="$ROOT/grounding"
python -B -m scripts.x650_stage_pointing run --input "$src" --output "$dst" --model "$MODEL" --model-gpu 3
python -B -m scripts.x650_stage_pointing verify --input "$src" --output "$dst"
python -B -m scripts.x650_grasp_stage run "${args[@]}" --input "$src" --methods pointed \
  --pointing "$dst/responses.json" --output "$ROOT/predicted"
python -B -m scripts.x650_grasp_stage verify --input "$ROOT/predicted"
~~~

指点解析接受带方括号或裸写的一对整数，坐标均在 0 到 1000 内，拒绝多点、浮点、截断与额外文字。若仅重查解析和报告，可用已登记的回答文件摘要在新目录执行以下命令。保留原始答复、原始评分与输入。复核会核对文件摘要、原提示、原图、模型来源与原始行对应关系。没有模型调用的回放应与新推理分列。

~~~bash
python -B -m scripts.x650_stage_pointing replay --input "$src" --original "$dst" \
  --response-sha256 "$ORIGINAL_RESPONSES_SHA256" --output "$ROOT/replay"
python -B -m scripts.x650_stage_pointing verify --input "$src" --output "$ROOT/replay"
~~~

离线指点与交并比见 `grounding/pointing.json`。实际抓稳率见 `predicted/report.json`。两者均以给定合格观测为前提。模型即便始终点中目标，也可能因遮挡、几何拒绝、接触滑动而抓取失败。自主寻找、抵近与交付见[桌面完整任务](X650_TABLETOP.md)。

## 原生相机进程异常后的证据接续

[接续工具](../scripts/x650_stage_resume.py)只用于整个批次退出之后。它不参与被测决策，调度器也不会自动调用。先保留原目录，再明确列出全部没有判分的基础设施异常。只支持两类证据。其一为进程退出码 −11 且日志明确记录相机渲染段错误，没有轨迹判分或决策文件。其二为 GPU 初始重置时 PhysX 分配失败，退出码为 1，日志与调用栈均确认无法创建场景，且没有开始任务、产生操作证据或运行评分。所有已完成记录必须通过原有复核，包括输入不合格和方法拒绝。它们的文件和退出凭据复制到独立新目录，按原摘要逐个核对。原批次必须全部调度完成，没有仍在运行的进程，所列异常必须恰好覆盖全部问题单元。

~~~bash
python -B -m scripts.x650_stage_resume resume --input "$ORIGINAL" --output "$NEW" \
  --plan-sha256 "$REGISTERED_PLAN_SHA256" --crashed expert I3 1702 \
  --gpu 0 --kit-roots "$KIT_A" --min-disk-gib 8 --dry-run
python -B -m scripts.x650_stage_resume verify --input "$NEW"
~~~

先由操作者核对干运行给出的接续清单，再按同一条命令去掉 `--dry-run` 实际执行，最后运行 `verify`。两步都使用原求解器和评测源码。`continuation.json` 单列原计划、判定摘要、故障日志摘要与继承的退出凭据。禁止用接续工具重跑合法失败、替换已完成航次或调整案例。

## 离线决策与物理抓取分开记录

[离线命令核对](../scripts/diagnostics/x650_stage_gate.py)读取已验收的准备批次、原始回答和离线指点评分。比较精确掩码下的几何搜索与中点，以及模型指点与固定图像中心各自经过同一深度区域提取和几何搜索的结果。每个计划目标均保留。即使产生了位姿，只要生成动作之前因拒绝或超时结束，就不能计为发出命令。模型与中心对照组另记点错仍发令的次数。精确掩码可以在这两个组事后评分，不得给生成动作的模块。

~~~bash
python -B -m scripts.diagnostics.x650_stage_gate --input "$src" --grounding "$dst" --output "$ROOT/decisions"
~~~

保存 `decisions.tsv` 与 `decisions.json`，并核对输入、标定、原答及输出区域的摘要。离线过程不调用仿真、夹持裁判或模型。不得将可发令数当作安全飞行数或抓稳数。

## 相同点提示下的分割工具

[单点分割](../src/ambench_harness/x650/click_segment.py)是独立的候选工具。使用配置齐全的本地 SAM ViT-H 权重。运行命令可设置 `--wait-seconds` 在推理前等待显存和内存。模型进程每次只接收一张原始腕部 RGB 和一个正点，按模型自身的质量分选取三候选中的最高者。分数相同就取最先返回的一个。指点不可见或格式错误时保持空掩码，禁止把图像中心当成后备答案。中心实验是单列的离线基线。按预测掩码的原始边界做与其他方法相同的几何选择和路径检查。

~~~bash
python -B -m scripts.x650_stage_masks run --input "$src" --pointing "$dst/responses.json" \
  --model "$LOCAL_SAM" --model-gpu 3 --output "$ROOT/regions"
python -B -m scripts.x650_stage_masks verify --input "$src" --pointing "$dst/responses.json" \
  --output "$ROOT/regions"
python -B -m scripts.diagnostics.x650_stage_gate --input "$src" --grounding "$dst" \
  --segmentation "$ROOT/regions" --output "$ROOT/region-commands"
python -B -m scripts.x650_grasp_stage run "${args[@]}" --input "$src" --methods segmented \
  --pointing "$dst/responses.json" --segmentation "$ROOT/regions/predictions.json" --output "$ROOT/segmented"
python -B -m scripts.x650_grasp_stage verify --input "$ROOT/segmented"
~~~

原始点提示先冻结。推理进程无深度、实例掩码、物体状态或场景标识。记录中有输入哈希、评分次序、选中的二值区域、权重文件摘要和调用时间。离线复核会比对图像、点提示与区域，并重新计算定位指标，不再次推理。物理入口会另行复查准备批次并重新执行运动，只允许读取该模型答复产生的分割。不同方法均按全体指定目标计算，不能在得知哪个方法成功后择优拼接。

## 同一指点下的深度边界对照

[深度边界工具与比较协议](X650_DEPTH_EDGES.md)使用 `--methods surface` 和同一份 `--pointing` 原始回答。使用新输出目录。`x650_stage_gate --surface` 的图像中心对照单独列出，用来检查站位是否泄露了目标的近似位置。
