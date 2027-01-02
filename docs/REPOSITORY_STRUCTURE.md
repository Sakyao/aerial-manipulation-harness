# 空中操作 Harness 仓库说明

## X650 统一空中操作

日常从 [scripts/x650_eval.py](../scripts/x650_eval.py) 运行。先看[五阶段评测手册](X650_EVALUATION.md)，再看[系统与权限](X650_ARCHITECTURE.md)。原生 AM-Bench、AIR-VLA 和 FA-Hexa 使用各自的任务与裁判，成绩分开。

| 位置 | 职责 |
|---|---|
| [scripts/x650_eval.py](../scripts/x650_eval.py) | 用户入口。列出能力、预览、执行、查询、复核、报告和跨目录配对 |
| [x650/evaluation](../src/ambench_harness/x650/evaluation) | `phases.py` 对齐原 Harness 五阶段，`plan.py` 编排矩阵，`results.py` 校验和出表，`dependencies.py` 配对阶段交接和救回结果 |
| [scripts/x650_parallel.py](../scripts/x650_parallel.py) | Linux 资源检查、并行进程、Kit 缓存和模型卡预约。各协议运行器保留原始判分入口 |
| [scripts/diagnostics](../scripts/diagnostics) | 源码审计、离线轨迹、专项物理探针、配对与统计分析。详见[诊断索引](X650_DIAGNOSTICS.md) |
| [src/ambench_harness/x650](../src/ambench_harness/x650) | 场景、传感器、腕部视觉、技能、运动、安全检查、ARC 控制和物理裁判 |
| [platforms/x650](../platforms/x650) | 倾转与普通构型的模型和几何资产 |
| [x650/stages](../src/ambench_harness/x650/stages) | 搜索、感知、导航、操作、恢复各一个模块。每个模块声明输入、输出及允许的工具，操作阶段复用已经实现的抓姿算法 |
| [agent](../src/ambench_harness/agent) 与 [agent_tools.py](../src/ambench_harness/x650/agent_tools.py) | 与场景无关的技能及工具注册、按观测筛选、预算、停止和决策记录 |
| [integrations/arc_x650](../integrations/arc_x650) | ROS 2 Humble 逐步控制与规划客户端。另保留早期状态桥供专项诊断 |
| [integrations/arc_x650_planning](../integrations/arc_x650_planning) | C++ 局部建图、前沿检测和轨迹规划，编译时引用外部 ARC 头文件 |
| [tests](../tests) | 五阶段边界、计分、调度、输入和证据复核等测试 |

## FA-Hexa 历史实验

[FA-Hexa 任务和专家参数](WORK_ORDERS.md)使用独立配置，不能与 X650 的指标混算。

## 原生 AM-Bench 和 AIR-VLA

这个仓库用一套 VLM、Skills、Tools 和评测入口运行两套空中操作基准。AM-Bench 提供 12 项操作任务，AIR-VLA 提供 30 条指令。两套基准共用 Isaac Sim 6.1 和 Isaac Lab 3.0，同一个 Python 解释器启动仿真进程。各基准读取自己的场景、任务和判分逻辑。

## 一次评测怎么走

```text
scripts/evaluate.sh
  → 选择基准、任务、轮次、本体、控制器、上层策略、观测
  → 为每个回合启动对应的 Python 运行器
  → Harness 路线调用 VLM、Skill 和 Tools；学习策略路线读取策略动作
  → 运行器把动作交给所选控制链执行，读取基准判分
  → 汇总成功率、阶段日志、耗时和视频
```

定位工具读取图像，当前配置用 Grounding DINO 生成检测框、用 SAM2 获得目标掩码，再结合深度计算三维位置。抓取工具可以按配置调用 GPD 生成抓姿。抓取、按压、放置等操作更新末端目标。VLM 选择 Skill 并给出目标物、目的地等语言参数。工作流规定工具调用顺序，实验配置选定工具后端。

## 原生 AM-Bench 与 AIR-VLA 的五个主阶段

五个主阶段按**每一步向下游交付什么**来划分。VLM 先选择 Skill 并填写目标等参数，Skill 再按 `workflow.yaml` 调度工具。一次回合可以回到某个阶段，也可以重复执行同一个工具。

| 主阶段 | 输入 | 输出与当前实现 |
| --- | --- | --- |
| 1. 建图与搜索 | 传感器观测、相机位姿，以及可选的已有地图和目标描述 | 目前支持定位失败后的局部换视角，向识别阶段提供新的观测。任务前建图与地图搜索尚未接入。 [搜索工具](../src/ambench_harness/tools/search.py) |
| 2. 识别、分割与三维定位 | 目标描述、选定相机的 RGB、深度和标定 | 输出可用于操作的三维目标候选。检测框、分割掩码和反投影是可单独记录的环节，可以在同一个 `locate` 步骤里完成。 [定位工具](../src/ambench_harness/tools/locate.py) |
| 3. 导航、抵近与对齐 | 三维目标或操作位姿、实测末端状态 | 输出接近或撤离路点的到位情况。当前评测证据覆盖抓取前的局部接近和放置后的撤离。 [执行流程](../src/ambench_harness/policy.py) |
| 4. 抓取或接触操作 | 目标几何、操作意图、选定抓姿或接触点 | 输出物理动作及其反馈。抓姿生成与选取、夹取、摘取、推动和放置都可单独记录。 [操作工具](../src/ambench_harness/tools/) |
| 5. 核验与恢复 | 动作反馈、实测夹宽、重新观测的结果 | 记录夹持是否得到初步确认，或换视角后是否重新得到三维候选。整任务成功由各基准单独判定。 [阶段报告](../src/ambench_harness/stage_report.py) |

目标已在视野中时，Skill 可直接从识别定位开始。

例如，取放 Skill 会先 `locate` 物体，抓取后再 `locate` 目的地。两次都属于阶段 2。开启搜索后，某次定位失败会执行 **② 定位 → ① 换视角 → ② 重新定位**，保留同一回合和当前夹爪指令。`grasp` 则可以同时提供阶段 3 的接近证据、阶段 4 的抓取证据和阶段 5 的夹宽证据。 [取放工作流](../src/ambench_harness/skills/acquire-and-place/workflow.yaml)

**当前代码边界。** 五阶段由 `stage_report.py` 的 `PHASES` 显式定义，用来归类 `stage_dashboard.md` 和 `stage_results.json` 的细粒度指标。Skill 的运行步骤由 `tool`、`args` 和可选恢复分支定义，执行层尚未给每一步设置独立的 `Phase` 字段。报告另外记录 VLM 的 Skill 选择和官方整任务判分。 [步骤定义](../src/ambench_harness/skills/contracts.py) · [指标口径与搜索对照](POLICY_EVALUATION.md#harness-五阶段与主动搜索)

## 代码放在哪里

| 位置 | 作用 |
| --- | --- |
| [scripts/evaluate.sh](../scripts/evaluate.sh) | 一键评测入口。负责选 GPU、检查仿真环境、连接或启动 VLM 服务。 |
| [configs/](../configs/) | 实验预设。记录任务、种子、模型、工具实现、相机和诊断选项。 |
| [src/ambench_harness/cli.py](../src/ambench_harness/cli.py) | 生成任务计划，启动每个仿真进程，汇总结果。 |
| [src/ambench_harness/policy.py](../src/ambench_harness/policy.py) | 共享策略。给 VLM 提供 Skill 描述，校验其选择，并推进工作流。 |
| [src/ambench_harness/skills/](../src/ambench_harness/skills/) | 每个 Skill 有 `SKILL.md` 描述和 `workflow.yaml` 工具流程。目前包括抓取放置、接触操作。 |
| [tools/](../src/ambench_harness/tools/) | 工具接口、注册和通用动作。抓姿与感知算法放在下一级 tools/backends/。 |
| [adapters/](../src/ambench_harness/adapters/) | 将基准观测接到 Harness，并将 OpenPI 输出整理成执行器所需的动作。 |
| [src/ambench_harness/tools/backends/](../src/ambench_harness/tools/backends/) | Grounding DINO、SAM2、GPD 等方法适配。配置选定的后端可用于固定方法的对照实验。 |
| [src/ambench_harness/worker.py](../src/ambench_harness/worker.py) | AM-Bench 回合适配，负责场景初始化、传感器读取、末端命令和任务判分。 |
| [src/ambench_harness/airvla_worker.py](../src/ambench_harness/airvla_worker.py) 与 [airvla_policy.py](../src/ambench_harness/adapters/airvla_policy.py) | 把 AIR-VLA 的观测、动作和结果接到共享策略及报表。 |
| [benchmarks/ambench/](../benchmarks/ambench/) | 一份 AM-Bench 任务、环境、原版机器人与控制器源码。 |
| [benchmarks/air_vla/](../benchmarks/air_vla/) | AIR-VLA 任务列表、仿真入口、控制适配和物理判分。 |
| [platforms/amg/](../platforms/amg/) | AMG 本体资产、控制源代码及 AM-Bench 注册适配。同名且内容相同的 AMG 模块共用一份。 |
| [grasp_eval.py](../src/ambench_harness/grasp_eval.py)、[table2.py](../src/ambench_harness/table2.py) | 运行抓取对照及论文表 II 的配对评测。 |
| [report.py](../src/ambench_harness/report.py)、[stage_report.py](../src/ambench_harness/stage_report.py) | 整理任务结果、耗时、失败原因及各阶段工具事件。 |
| [integrations/gpd/](../integrations/gpd/) 与 [tests/](../tests/) | GPD 导出器构建代码，以及 Harness 的回归测试。 |

## 单次抓取评测的文件分工

[单次抓取入口](../scripts/evaluate-grasps.sh)按案例文件选择场景与种子。参阅[七个后端的评测命令](POLICY_EVALUATION.md#七个后端的完整评测计划)、[方法与本体适配](GRASP_METHODS.md)和[统一实验报告](GRASP_FINAL.md)。

| 位置 | 职责 |
| --- | --- |
| `src/ambench_harness/grasp_eval.py` | 生成计划、采集或复用参考帧，默认每轮启动独立进程。单个平面方法可用 [批处理](POLICY_EVALUATION.md#平面抓取批量计时) 复用仿真器和场景 |
| [gpu_session.py](../src/ambench_harness/gpu_session.py) | FA-Hexa 可选[常驻进程](GPU_SESSION.md)。同卡串行执行，复用 Kit 和 CUDA 缓存，每轮新建物理世界 |
| `ambench_grasp.py`、`airvla_grasp.py` | 柠檬准备与摘取判分、桌面初态与抬升判分，复用抓取回合的数据记录和执行接口 |
| `video.py`、`benchmarks/air_vla/scripts/amg_airvla/recording.py`、`async_video.py` | 两个场景在仿真主线程渲染并读取图像。独立抓取评测将图像副本交给后台线程编码和写入视频 |
| `scripts/build-parallel-acados.sh` | 构建[独立的多线程求解器](POLICY_EVALUATION.md#quad-panda-求解器并行测试)，默认评测仍使用原有库 |
| `tools/backends/__init__.py` | 注册七个抓姿后端，其中 GPD 有论文版和 AMG 迁移版。Geometry 由 `grasp_geometry.py` 注册，`geometry_search.py` 搜索深入位置 |
| `tools/backends/planar_crop.py`、`depth_grasp.py`、`grasp.py` | 平面裁剪与证据、反投影、公共候选校验与末端路点 |
| `tools/gripper.py`、`execution.py`、`self_filter.py`、`backends/orientation.py`、`contact_guard.py` | 本体标定、参考点与闭爪判定、点云自滤、朝向检查与接触保护，具体开关由实验配置决定 |
| `scripts/calibrate-grasp-contact.py` | 独立接触传感器标定工具。常规评测不调用 |

## 共享框架里的入口和依赖

| 目录或模块 | 职责 |
| --- | --- |
| `scripts/evaluate.sh`、`scripts/compare-table2.sh` | 单组评测和双组对照 |
| `cli.py`、`experiment.py` | 实验选项、可用组合和调度 |
| `observations.py` | 解析策略相机、深度来源，生成依赖清单 |
| `worker.py`、`airvla_worker.py`、`*_baseline.py` | 每回合启动仿真、调用指定策略、执行动作并返回判分 |
| `skills/`、`tools/`、`tools/backends/` | 描述任务流程、装配可调用工具及算法后端 |
| `report.py`、`stage_report.py`、`table2.py` | 单组与双组评分、阶段和资源记录 |

AM-Bench 与 AIR-VLA 共用工具注册。基准内的原版 AIR-VLA 评测器
`vla_evaluator.py` 和本地物理评分用的 `vla_evaluator_final.py` 都有运行入口。
`runs/` 是生成产物，`external/` 包含实际运行依赖，应按实验清单分别检查。

## 实验选择与执行位置

- `--benchmark` 选任务目录、场景和判分。默认选择该目录全部任务，
  `--tasks` 可缩小范围，`--repeats` 或 `--seeds` 指定回合。
- `--platform`、`--controller`、`--high-level` 分别选择本体、控制和策略。
  `src/ambench_harness/experiment.py` 将选项解析到 AM-Bench 已注册的环境，
  AIR-VLA 保持 8 维 MPC 和原版 12 维两条入口。
- Harness 的 `--method detection=...`、`segmentation=...`、
  `grasp_pose=...` 选择现有后端。技能流程和工具注册仍由
  `skills/` 和 `tools/` 管理。短程 Skill 从当前视图做局部定位，
  全局地图留作探索和导航可按需消费的信息。
- AM-Bench 配置的 `environment` 可设置 `wind_force_world_n`、
  `aerodynamic_effects`、`actuator_saturation`。普通原版实验可继续使用
  默认值或旧的 `disturbance` 开关。
- `scripts/compare-table2.sh` 和 `configs/ambench-table2.json` 定义
  Harness 对 OpenPI VLA 的双组实验，详见 [策略评测](POLICY_EVALUATION.md)。

## 评测参数与可选组合

### 本体和控制器

`--platform` 选本体，`--controller` 选控制器。表中先列出每个本体的默认配置。

| `--benchmark` | `--platform` | 控制器与执行路线 |
| --- | --- | --- |
| `ambench` | `fa_hexa` | `mpc`、`ik_pid`、`ik_l1`、`base_joint_pid`、`base_joint_l1` |
| `ambench` | `ua_hexa`、`ua_quad`、`omni_hexa` | `ik_pid` |
| `ambench` | `ee_only` | `pose_pid`、`pose_l1` |
| `ambench` | `amg` | `mpc` |
| `air-vla` | `quad_panda` | 默认走 8 维末端目标加 `mpc`。选 `--high-level airvla_vla` 时走原版 12 维执行链，省略 `--controller`。 |
| `air-vla` | `amg` | 8 维末端目标加 `mpc`。 |

两条 AIR-VLA 路线都通过 `--platform quad_panda` 选择四旋翼与 Panda 机械臂。
MPC 路线接收末端位置 XYZ、朝向四元数和夹爪指令。原版路线接收机体 XYZ
位移和航向增量、Panda 的 7 个关节指令及夹爪指令，并使用 AIR-VLA 原版判分。
因此当前入口通过 `--high-level airvla_vla` 同时选定原版的策略接口、执行和判分。

普通启动默认是 AM-Bench 的 `fa_hexa + mpc`，或 AIR-VLA 的
`quad_panda + mpc`。论文表 II 对照脚本则固定 `fa_hexa + ik_pid`。
AM-Bench 的 `base_joint_pid` 和 `base_joint_l1` 当前只注册了
`PressButton`、`PushSlider` 和 `RotateValve`，用于兼容对应动作的学习策略。
Harness 使用绝对末端动作。

AM-Bench 的 `--env-profile` 保留精确的环境 ID 入口，可用值为
`FAHexa-Abs-MPC`、`FAHexa-Abs-PID`、`FAHexa-Abs-L1`、
`FAHexa-BaseJoint-Abs-PID`、`FAHexa-BaseJoint-Abs-L1`、
`UAHexa-Abs-PID`、`UAQuad-Abs-PID`、`OmniHexa-Abs-PID`、
`EE-Abs-PID`、`EE-Abs-L1`、`AMGHexa-Abs-MPC`。

### 上层策略和工具方法

| `--high-level` | 可用基准 | 输入与运行方式 |
| --- | --- | --- |
| `harness` | 两套基准 | 使用 VLM、Skill 和 Tools。用 `--model` 启动本地 Qwen，也可使用配置里的服务。 |
| `act`、`diffusion_policy` | AM-Bench | 运行 AM-Bench 自带评测器，使用 `--checkpoint`。 |
| `openpi` | 两套基准 | 使用 `--policy-url` 连接兼容的 π₀ 或 π₀.₅ 等服务。各基准按固定动作协议接入，AIR-VLA OpenPI 使用 Quad Panda。 |
| `airvla_vla` | AIR-VLA | 使用 `--policy-url` 接原版 12 维策略及评分路线。 |

Harness 内置方法如下。`--method` 可以重复传入，每次设置一个工具。

| 工具或处理环节 | 支持的设置 |
| --- | --- |
| 局部换视角 | `--method search=none`、`--method search=coverage` 或 `--method search=vlm_viewpoint` |
| 检测 | `--method detection=grounding_dino` |
| 分割 | `--method segmentation=sam2` 或 `segmentation=none` |
| 三维定位 | 使用深度反投影。用 `--depth-source sensor` 或 `estimated` 切换深度来源。 |
| 抓姿 | `--method grasp_pose=<方法>`，可选 `geometry`、`gpd`（论文选择）、`gpd_amg`（迁移选择）、`ggcnn`、`grconvnet_v2`、`graspgen`、`graspmolmo`。模型和运行依赖由预设提供。 |
| 接触、推、摘取、放置、撤离 | `contact=native`、`push_along=native`、`extract=native`、`place=native`、`retreat=native` |

JSON 的 `methods` 与命令行使用相同的工具设置键。Skill 的 `locate` 步骤会执行
检测、分割和深度反投影。`grasp` 步骤调用抓姿方法并执行夹取。

`segmentation=none` 是检测框加深度的消融。局部换视角通过
`--method search=...` 选择。AnyGrasp、全局建图及全局导航仍待接入这个
评测入口。

七个后端各自生成和选择抓姿，共用抵近与闭爪接口。VLA 策略通过各自基准的动作接口接入。
实现文件、输入和评测方法见 [抓姿后端与依赖](POLICY_EVALUATION.md#抓姿后端与依赖)。

VLA 的 LoRA 训练与服务入口见 [VLA 训练与服务](VLA_TRAINING.md)。

### `scripts/evaluate.sh` 的公开参数

| 参数 | 含义 |
| --- | --- |
| `--benchmark ambench\|air-vla` | 选择基准。省略时默认 AM-Bench。 |
| `--config FILE` | 读取 JSON 预设，由文件指定基准，可再传适用的 CLI 覆盖项。 |
| `--platform NAME`、`--controller NAME`、`--env-profile NAME` | 选本体和控制器，或直接指定 AM-Bench 已注册的组合。 |
| `--high-level NAME` | 上层策略，默认 `harness`。 |
| `--tasks TASK ...` / `--all-tasks` | 选任务，或使用基准完整任务目录。AM-Bench 有 12 项，AIR-VLA 有 30 条；AIR-VLA 原版评分会单列缺少判据的关抽屉任务。 |
| `--repeats N` / `--seeds SEED ...` | 每项 N 轮（编号从 0 起），或明确给定种子。默认 AM-Bench 3 轮，AIR-VLA 1 轮。当前 AIR-VLA 的种子字段用作固定场景的重跑编号。 |
| `--duration SEC` | AIR-VLA 的仿真时限，默认 60 秒。AM-Bench 沿用任务时限，可用 JSON 的 `episode_length_s` 覆盖。 |
| `--cameras CAMERA ...` | 选择 `wrist` 和／或 `front`。OpenPI 需要腕视，可加前视；ACT/DP 相机由检查点决定，原版 AIR-VLA 12D 保留原来的四路。 |
| `--depth-source none\|sensor\|estimated`、`--depth-model DIR` | 选择深度来源或米制深度模型。当前 Harness 需要 `sensor` 或 `estimated`；现有学习策略接口使用 RGB 和状态。 |
| `--method TOOL=BACKEND` | 设置 Harness 工具的方法，可重复传。 |
| `--model CHECKPOINT_NAME`、`--vlm-gpu INDEX` | 给 Harness 启动本地 Qwen，可给模型指定独立 GPU。 |
| `--checkpoint PATH`、`--policy-url WS_URL`、`--policy-id ID` | 指定学习策略的权重或服务，`policy-id` 用来记录服务身份。 |
| `--gpu INDEX` | 仿真使用的物理 GPU 编号。 |
| `--video` | AM-Bench 一键录像预设，默认 PressButton、seed 101、前视和腕视。AIR-VLA 默认预设使用总览录像。指定各录像相机时用 JSON 的 `video_cameras`。 |
| `--output-dir DIR` | 指定新输出目录。 |
| `--dry-run`、`-h` / `--help` | 生成计划，或显示帮助。 |

`--config` 和 `--benchmark`／`--video` 分别用于选择预设，不能同时传。
环境扰动、录像相机、VLM 服务、模型路径和插件等细节可写入 JSON。
AM-Bench 的 `environment` 支持 `wind_force_world_n`、
`aerodynamic_effects` 与 `actuator_saturation`。

### `scripts/compare-table2.sh` 的公开参数

- `--tasks`、`--repeats`、`--gpu`、`--output-dir`、`--dry-run`、`-h`／`--help`。
- `--vla-url`、`--vla-id` 配置 VLA；`--model` 或 `--use-vlm-service` 选 Harness 的 Qwen。
- `--cameras` 为两组选相机；`--harness-cameras`、`--vla-cameras` 可分别覆盖。
- `--harness-depth-source estimated|sensor` 选择 Harness 深度；`--depth-model` 指定估深度权重目录。

该入口固定 AM-Bench、`fa_hexa`、`ik_pid`，默认全 12 项、每项 30 轮。
正式运行依赖兼容模型服务。详见 [策略对照评测](POLICY_EVALUATION.md)。

## “运行入口”在评测里的作用

`cli.py` 把每个「任务 × 种子」写入一个 `request.json`，再启动表中的
对应程序。每个程序负责让这一回合实际运行并输出结果，统一调度器负责
把回合结果、判分、日志和录像汇总。

| 选择 | 每回合启动的代码 | 负责什么 |
| --- | --- | --- |
| AM-Bench + Harness | `worker.py` | 创建 AM-Bench 环境，调用我们的 VLM、Skill 和 Tools，把末端目标交给所选控制器，读取 AM-Bench 判分。 |
| AM-Bench + ACT、Diffusion Policy 或 OpenPI | `ambench_baseline.py` | 把同一份任务、种子、环境和模型设置传给 AM-Bench 自带的 Python 评测器，并收回原生结果。 |
| AIR-VLA + Harness 或 OpenPI EE8 | `airvla_worker.py` | 启动 AIR-VLA 场景，接 Harness 或 8 维 OpenPI 策略，用对应本体的 MPC 和物理判分。 |
| AIR-VLA + 原版 12 维 VLA | `airvla_baseline.py` | 调 AIR-VLA 的原版动作链和评分器，再把结果接回统一看板。 |

## 整任务评测输出

以下文件由整任务入口生成，默认位于 `runs/` 下，也可通过 `--output-dir` 指定目录。

| 文件 | 用途 |
| --- | --- |
| `manifest.json` | 仿真版本、模型、工具配置、种子、任务计划和源码指纹。 |
| `eval_summary.json`、`episodes.csv` | 总体统计和逐回合结果。 |
| `stage_dashboard.md`、`stage_results.json` | 检测、分割、三维定位、抓姿生成与选取、动作执行等阶段的指标。有些阶段只在对应 Skill 里出现。 |
| `episodes.jsonl`、`tool_events.jsonl` | 回合结果与每次工具调用的时间、状态和诊断。 |
| `episodes/<task>/<seed>/worker.log`、该回合的 `native/` | 仿真日志、原始结果，以及开启录制后的视频和感知可视化。 |

## 当前兼容状态

FA-Hexa 的 Isaac Sim 6.1 适配将 PhysX 的 Warp 数组转换为 Torch 张量，用于惯量、质量矩阵与重力补偿。控制器表列出可调度组合，仿真结果以具体任务的运行记录为准。
