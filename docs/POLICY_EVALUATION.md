# 在统一入口切换上层策略

两套基准都通过 `scripts/evaluate.sh --high-level ...` 选择策略。`harness`
是默认策略，使用 VLM、Skills、Tools 和所选环境的控制器。加入的策略入口均使用
当前仓库的 Isaac Sim 6.1 / Isaac Lab 3 运行环境。

| 基准 | 策略 | 模型来源 | 执行与判分 |
| --- | --- | --- | --- |
| AM-Bench | `harness` | Qwen 检查点或已运行的 VLM 服务 | 环境配置的机器人和控制器，AM-Bench 判分 |
| AM-Bench | `act` | `--checkpoint` 指向 LeRobot 的 `pretrained_model` 或包含它的 checkpoint 目录 | 作者的 ACT 评测器，使用同一环境与判分 |
| AM-Bench | `diffusion_policy` | `--checkpoint` 指向训练权重文件 | 作者的 Diffusion Policy 评测器，使用同一环境与判分 |
| AM-Bench | `openpi` | `--policy-url` 指向兼容的 π₀ / π₀.₅ 服务 | 作者的 OpenPI 评测器，使用同一环境与判分 |
| AIR-VLA | `harness` | Qwen 或已运行的 VLM 服务 | 8 维末端目标、所选本体的 MPC、`airvla_amg_physical_v1` |
| AIR-VLA | `openpi` | `--policy-url` 指向兼容末端协议的服务，或通过适配器接入微调 AIR-VLA π₀.₅ | 与上一行共用本体、MPC、场景和物理判分 |
| AIR-VLA | `airvla_vla` | `--policy-url` 指向原版 12 维动作服务 | 原版动作执行方式和评分器，通过 6.1 兼容层运行 |

## AM-Bench Table II paired evaluation

一键启动同一套 AM-Bench 任务设置下的 Harness 与 OpenPI VLA。每组默认
12 项任务，每项 30 轮。基准本体采用原版 FA-Hexa，控制链是 IK–PID，
策略动作频率 20 Hz，两组接收 384×384 腕部 RGB 和末端／夹爪状态。
保留任务自带的随机化、时限和原版判据，采用默认关闭的外加扰动设置。
[论文第 4.1 节及附录 B.2](https://arxiv.org/html/2609.00641v1#S4.SS1)

```bash
./scripts/compare-table2.sh --dry-run
./scripts/compare-table2.sh --vla-url ws://127.0.0.1:8000 \
  --vla-id pi05-my-checkpoint \
  --depth-model /home/datasets/models/Depth-Anything-V2-Metric-Indoor-Small-hf
```

OpenPI 服务加载与 AM-Bench 末端动作及状态字段兼容的 π₀ 或 π₀.₅ 检查点。
`--vla-id` 记录服务实际使用的检查点身份。Harness 默认通过现有启动器加载
Qwen3-VL-8B-Instruct，也可用 `--use-vlm-service` 配合已运行的 VLM 服务。
腕视 Harness 从 RGB 估计米制深度，使用本地的
[Depth Anything V2 室内米制模型](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)。
两组都屏蔽前视和 Isaac 深度。Harness 使用腕部标定及相机安装位姿进行反投影。
预设关闭录像和抓姿导出，普通评测入口仍可使用前视和仿真深度。

两组固定同一组种子、任务、指令和环境，使用同一套末端目标插值方法。
OpenPI 保留原版评估器默认每次执行 8 个动作再推理，依赖服务按兼容的
末端动作协议导出。当前仓库发布的原版语言指令表缺 NDT，因此两组共用
Harness 里的 NDT 指令，并在 `comparison.json` 标明来源。种子序列
是本地配对选择，论文未公开逐回合种子。运行基于仓库已移植到
Isaac Sim 6.1 / Isaac Lab 3.0 的基准。上述设置用于同协议对照，
使用自有检查点时，成绩应以本次实际运行结果为准。

`--tasks PressButton --repeats 1` 可先做冒烟。输出根目录下，
`harness/` 和 `vla/` 各自保留原始结果、阶段报告和运行配置。
`comparison.json` 记录约定和经过核对的结果，整任务成功率按任务宏平均，
子任务完成率仅对提供中间判据的任务宏平均。回合缺失、基础设施失败或
运行时环境不一致时，命令以失败退出。

## 选择相机与深度来源

普通评测可用 `--cameras wrist`、`--cameras wrist front`，或者 Harness 的
`--cameras front`。Harness 可用 `--depth-source sensor` 读取仿真深度，
也可用 `--depth-source estimated --depth-model DIR` 从选定的 RGB 图估深度。
当前几何 Harness 依赖米制深度。学习策略的现有 RGB 接口使用 `none`，
OpenPI 可以选择腕视或腕视加前视，模型服务需与所选输入兼容。
ACT 和 Diffusion Policy 由检查点声明所需相机，实际列表记录在逐回合结果中。AIR-VLA 原版 12D 保留四路输入。
录像相机单独配置，录像画面仅在同时选作策略输入时才进入策略。

```bash
./scripts/evaluate.sh --benchmark ambench --tasks PressButton --repeats 1 \
  --high-level harness --cameras wrist front --depth-source sensor --dry-run

./scripts/compare-table2.sh --harness-cameras wrist front --harness-depth-source sensor \
  --tasks PressButton --repeats 1 --dry-run
```

对照入口的 `--cameras` 同时设置两组，`--harness-cameras` 和 `--vla-cameras`
可以分别覆盖。上例只给 Harness 增加前视与传感器深度，报告会将它标为
观测配置不同的对照。保留两组默认腕视时，报告仍标出 Harness 额外使用的
米制深度模型。

每组的 `manifest.json` 中，`resources` 列出策略相机、深度来源、权重、
工具输入和外部程序。工具列表描述本轮配置可用的方法，实际调用见
`tool_events.jsonl`。插件方法可在 JSON 配置的 `method_resources` 下声明
所需输入与依赖，例如地图、轨迹规划服务或检查点。该字段用于记录来源，
方法实现负责连接并检查资源。

## AM-Bench 同环境对比

两组选择同一个环境配置、任务和种子。以下命令使用 FAHexa 和全身 MPC。
如果检查点训练时采用 `FAHexa-Abs-PID` 等其他配置，可以显式指定
`--env-profile`，并给对照组使用相同配置。

```bash
./scripts/evaluate.sh --benchmark ambench --env-profile FAHexa-Abs-MPC \
  --tasks PressButton --seeds 101 102 --high-level harness --model Qwen3-VL-8B-Instruct
./scripts/evaluate.sh --benchmark ambench --env-profile FAHexa-Abs-MPC \
  --tasks PressButton --seeds 101 102 --high-level openpi \
  --policy-url ws://127.0.0.1:8000 --policy-id pi05
```

换 ACT 或 Diffusion Policy 时，改成 `--high-level act --checkpoint 路径`
或 `--high-level diffusion_policy --checkpoint 路径`。检查点的状态、相机、
控制频率和动作语义都应与环境匹配。`--policy-id` 是记录名称，服务本身
决定加载的模型。OpenPI 的动作预测频率可在配置的
`policy_options.target_hz` 指定。

AM-Bench 的 `episode_length_s` 可在 JSON 实验配置中设置，两种策略都读取
该值。严格比较策略时，应同时记录每种策略实际使用的传感器。Harness
使用深度图而基线只接收 RGB 时，两组的感知输入也存在差异。

## AIR-VLA 两种 VLA 接法

需要固定本体和 MPC 时，选择 `--high-level openpi`。模型服务使用这套仓库的
相机和 EE8 协议，可以和 `--high-level harness` 对照。同样的选项适用于
`quad_panda` 和 `amg`。

```bash
./scripts/evaluate.sh --benchmark air-vla --platform quad_panda --high-level harness \
  --model Qwen3-VL-8B-Instruct
./scripts/evaluate.sh --benchmark air-vla --platform quad_panda --high-level openpi \
  --policy-url ws://127.0.0.1:8000 --policy-id panda-ee8
```

EE8 服务使用 OpenPI WebSocket 消息格式，可在服务元数据声明
`action_semantics=airvla_ee_absolute`。请求含 `prompt`、两路
`images.front` 和 `images.wrist`（CHW RGB）以及 8 维 `state`
（世界坐标下的工具点 XYZ、WXYZ、实测两指总开口，以米计）。
响应的 `actions` 为 `[H,8]`，每行是世界坐标下的工具点 XYZ、WXYZ
和 `[-1,1]` 夹爪请求。运行器以 10 Hz 消费动作序列。当前这一路向
OpenPI 发送 RGB，Harness 的几何工具还可以读取深度。

需要运行作者的 12 维控制链路时，选择 `--high-level airvla_vla`。

```bash
./scripts/evaluate.sh --benchmark air-vla --platform quad_panda --high-level airvla_vla \
  --policy-url ws://127.0.0.1:8000 --policy-id airvla-original
```

这个分支保留作者的 12 维协议、机体位姿更新、Panda 关节指令和评分器。
任务从同一张本地 AIR-VLA 任务表选取，场景从已链接的原始 USD 目录读取。
结果标为 `airvla_original`，与 MPC 路线的物理判分分别记录。原评分器
用抽屉位移检查开启，缺少关闭判据。因此 12 维路线的 `--all-tasks` 将一条
需要关抽屉的任务记录在 `unscored_tasks`，其余 29 条进入计划。物理判分
路线仍调度完整的 30 条。

## AIR-VLA 微调 π₀.₅ 与全身 MPC

肉罐放到盘子上的单任务检查点使用训练配置 `pi05_airvla_meat`。
其部署脚本和接口文档位于 OpenPI 训练仓库的 `examples/airvla/`。
实际加载目录是
`checkpoints/pi05_airvla_meat/meat_2gpu_3wsteps/29999`。
该目录提供微调参数和肉罐任务的归一化统计。

| 接口 | 字段 |
| --- | --- |
| VLA 图像输入 | 四路 224×224 RGB。机载、透视、固定侧视、腕视分别用 `cam_high`、`cam_low`、`cam_left_wrist`、`cam_right_wrist` |
| VLA 非图像输入 | 7 个实测 Panda 关节角（rad）、单侧夹爪实际位置（m），以及文本指令 |
| VLA 输出 | `50 × 12`。每行是世界系 XYZ 位移增量（m）、yaw 增量（°）、7 个绝对关节目标（rad）、单侧夹爪目标（m） |
| MPC 上层输入 | 世界系末端 XYZ、WXYZ 四元数、归一化夹爪请求 `[-1, 1]`，共 8 个值 |
| MPC 求解输入 | 26 维物理状态及参考量。物理状态包含机体位置姿态、7 个关节角和对应速度 |
| MPC 求解输出 | 4 个旋翼推力（N）和 7 个关节力矩（N·m）。夹爪位置由独立伺服跟踪 |

新增路线从原场景读取四路相机的光学配置和安装位姿。适配器以每次
推理时的实测机体位姿为起点，积分前 5 个动作的世界位移和 yaw，
把目标机体位姿及 7 个关节目标通过 Panda 正运动学转换成末端位姿。
例如单侧夹爪目标 `0.01 m` 对应末端接口的 `-0.5`。策略按 20 Hz 消费
动作，每 5 个动作重新观测并推理。现有 MPC 以原有频率跟踪转换后的
末端参考，机体和关节实际运动由优化器决定。该路线采用同一末端控制
接口，因此可以与 Harness 共享 MPC 和物理判分。比较时应同时报告
各策略使用的相机和深度来源。

仓库原版 `airvla_vla` 执行器也读取 12 维动作，按它自己的机体系位移和
夹爪开关规则直接更新机体位姿及关节位置目标。微调检查点使用世界位移和
米制夹爪位置，以下命令显式选择对应适配器。

```bash
cd /home/ljf/openpi-airvla
CUDA_VISIBLE_DEVICES=2 bash examples/airvla/serve_meat.sh
```

在 Harness 仓库中运行计划，删除 `--dry-run` 可执行仿真。根据机器
空闲显存为两个进程分别选卡。

```bash
./scripts/evaluate.sh --benchmark air-vla --platform quad_panda --controller mpc \
  --high-level openpi --policy-action-semantics airvla_hybrid_12d \
  --policy-url ws://127.0.0.1:8000 --policy-id pi05_airvla_meat \
  --tasks manipulation_room__place_the_meat_can_on_the_plate --repeats 1 --dry-run
```

本次核验包含真实检查点收到四路图像后返回 `50 × 12`、原场景四路
USD 相机定位、真实服务动作经 Panda 正运动学生成 `5 × 8` MPC 参考，
以及任务计划和 42 项回归测试。闭环烟测停在 Isaac Sim Kit 初始化，
肉罐任务的物理跟踪和通过率待验证。

## 抓姿后端与依赖

通过 `--method grasp_pose=<方法>` 或预设的 `methods.grasp_pose` 选择抓姿
后端。AM-Bench 和 AIR-VLA 的默认预设选用 `gpd`。以下三个后端共用候选
筛选、抵近和闭爪流程。

| 方法 | 启用条件 |
| --- | --- |
| 几何法 `geometry` | 使用目标区域与米制深度。实现已包含在仓库中。 |
| GPD `gpd` | 在 `backends.gpd` 配置导出器、上游配置文件和运行目录，并准备对应分类器权重。 |
| GG-CNN `ggcnn` | 在 `backends.ggcnn` 配置上游实现目录及 Cornell 检查点。 |

默认路径见 [AM-Bench 预设](../configs/default.json)和
[AIR-VLA 预设](../configs/air-vla.json)。已有服务器环境提供 GPD 导出器、
分类器权重和运行库。

### GPD 导出器

Use the [upstream GPD project](https://github.com/atenpas/gpd) and its
classifier weights. The exporter passes RGB-D points and target samples to
GPD and emits scores and poses.

```bash
git clone https://github.com/atenpas/gpd.git external/gpd
git -C external/gpd apply "$PWD/integrations/gpd/modern-toolchain.patch"
cmake -S integrations/gpd -B external/gpd-build -DGPD_SOURCE="$PWD/external/gpd"
cmake --build external/gpd-build --target ambench-gpd -j2
```

## LemonHarvesting with and without SAM2

Both groups use AM-Bench, FA-Hexa, IK–PID, Harness, Grounding DINO and GPD.
Each plans one LemonHarvesting rollout with seed 0. Only the segmentation
method changes.

**Box and depth**

```bash
./scripts/evaluate.sh --benchmark ambench \
  --platform fa_hexa --controller ik_pid --high-level harness \
  --tasks LemonHarvesting --repeats 1 \
  --method detection=grounding_dino \
  --method segmentation=none \
  --method grasp_pose=gpd \
  --dry-run
```

**SAM2 mask and depth**

```bash
./scripts/evaluate.sh --benchmark ambench \
  --platform fa_hexa --controller ik_pid --high-level harness \
  --tasks LemonHarvesting --repeats 1 \
  --method detection=grounding_dino \
  --method segmentation=sam2 \
  --method grasp_pose=gpd \
  --dry-run
```

The commands print each plan's output directory. Remove `--dry-run` to launch
the simulation with the configured VLM, or add the same `--model` to both
commands to start a local Qwen checkpoint. After a run, compare
`stage_dashboard.md` for detection, segmentation, localization and grasping,
and `eval_summary.json` for the final task result.

## AIR-VLA 同初态抓取对照

Run one recorded test case with the three grasp-pose backends on the same Quad
Panda and MPC. Each backend gets a fresh physical reset and the identical
reference wrist RGB-D and simulation instance mask. It gets one chance to grip
and lift the target at least 10 cm and hold it for 0.5 s. All methods use the
same quintic end-effector reference interpolation at the native control tick.

```bash
./scripts/evaluate-grasps.sh --case-limit 1 --dry-run
./scripts/evaluate-grasps.sh --gpu 2 --case-limit 1 --video \
  --output-dir runs/paired-grasp-smoke
```

Omit `--case-limit` to use the 20 nominal and randomized tabletop cases in
`configs/grasp-cases.json`. Use `--cases FILE` for a different case specification
and `--methods geometry gpd ggcnn` to select the methods. Use
`--references-from RUN_DIR` to reuse an earlier run’s captured inputs with the
same case specification. GG-CNN uses one-shot
grasp generation from the author's Cornell checkpoint. Geometry and GG-CNN use
the wrist camera's approach axis. GPD samples 6D poses from the scene point
cloud. The launcher uses the backend paths in `configs/air-vla.json`.

See `report.md` for first-attempt success, stage counts and per-case results.
The case directory includes the target mask, the exact input shared by all
methods, the measured reset state, and the optional videos. Cases with invalid
reference data or a mismatched reset are identifiable in the report. Routine
algorithm failures such as no acceptable grasp remain in the paired denominator.

## Harness 五阶段与主动搜索

`workflow.yaml` 定义 Skill 的工具步骤及恢复分支。`stage_report.py` 的
`PHASES` 将执行证据归到五个主阶段。一个阶段可以包含多个工具，
同一个工具也可以提供多个阶段的证据。例如 `grasp` 同时留下抵近路点、
抓取执行和夹宽核验记录。

| 主阶段 | 报告中的证据 |
| --- | --- |
| 建图与搜索 | 当前记录局部换视角的尝试方向、到位次数和选视角方法 |
| 识别、分割与三维定位 | 检测框、掩码、三维候选及各工具耗时 |
| 导航、抵近与对齐 | 抓取前抵近和释放后撤离路点的完成情况 |
| 抓取或接触操作 | 抓姿候选与选取、抓取执行、摘取、搬运与释放、接触与推动 |
| 核验与恢复 | 实测夹宽、首次定位失败后的重定位结果 |

该阶段可覆盖任务前的探索建图、复用地图以及任务中的目标搜索。当前版本已接入局部换视角，建图和基于地图的搜索待接入。

取放 Skill 的物体和目的地定位都可以通过 `on_miss: search` 触发同回合
恢复。搜索以首次定位失败时的腕视为基准，生成最多四个候选方向。到位后
重新调用同一定位工具，物体和目的地各自记录已试方向。
`search=none` 是默认对照，`search=coverage` 由覆盖规则选视角，
`search=vlm_viewpoint` 由模型优先选有线索的方向，不确定时用覆盖规则。
当前范围是末端位置附近的换视角。

比较搜索时固定任务、初态、VLM、相机、检测、分割、抓取方法和控制器。
`stage_dashboard.md` 显示视角到位和重定位结果，`stage_results.json` 和
`tool_events.jsonl` 保留逐次记录。重定位完成表示得到了可用三维候选。
确认找对物体需要独立标注，整任务是否成功以 `eval_summary.json` 的
基准判分为准。按物体和目的地分别统计恢复时，以首次定位失败并触发搜索
的次数为分母。整任务成功率仍按全部有效回合统计。

本轮搜索变更通过了 40 项测试，两套基准的三种搜索配置通过
`--dry-run`。Qwen3-VL-2B 服务在合成图上返回了预期视角。
AM-Bench `LemonHarvesting` 和 AIR-VLA 香蕉取放烟测在场景初始化期间
结束，记录为 `infra_error`。目前没有物理回合的搜索恢复率或整任务对照结果。

## 依赖、预检与输出

### 在 AIR VLA 测试未微调的 π₀.₅ 基座

用 OpenPI 的 Python 启动服务器，从公开的 `pi05_base` 检查点读取参数及 DROID
归一化数据。服务使用 DROID 观测和动作约定。AIR-VLA 适配器把 7 个归一化关节速度
换成一步目标关节角，再用现有 Panda 正运动学生成末端目标交给原 MPC。
此设置使用机身前视代替 DROID 的外部相机，因此记录为跨本体零样本迁移。

```bash
OPENPI_PYTHON=/home/datasets/openpi/repo/.venv/bin/python
CUDA_VISIBLE_DEVICES=2 "$OPENPI_PYTHON" scripts/serve_droid_zero_shot.py \
  --checkpoint /home/datasets/openpi_assets/checkpoints/pi05_base --port 8000
```

用另一个终端运行评测，按机器资源选择仿真 GPU。

```bash
./scripts/evaluate.sh --benchmark air-vla --platform quad_panda --controller mpc \
  --high-level openpi --policy-action-semantics droid_joint_velocity \
  --policy-url ws://127.0.0.1:8000 --policy-id pi05_base-droid \
  --tasks manipulation_room__place_the_meat_can_on_the_plate --repeats 1 --dry-run
```

### 运行环境与输出

- 所有组合都可用 `--dry-run` 生成任务清单。真实运行需要对应服务或检查点。
- OpenPI 路线使用作者的 `openpi_client`。AIR-VLA 12 维路线需要
  `msgpack`、`msgpack-numpy`、`websocket-client` 及环境内的 OpenCV。
  可以将这些运行依赖安装到 `external/native-policy-deps/`。
- ACT 和 Diffusion Policy 使用 [AM-Bench 原版依赖说明](https://ambench.github.io/docs/evaluation/)。
  可把 ACT 和 Diffusion Policy 的额外依赖分别安装到
  `external/native-policy-deps/act/` 和
  `external/native-policy-deps/diffusion_policy/`。LeRobot 0.4.4 使用独立的
  Transformers 4.57 系列依赖。训练权重由使用者提供。
- `manifest.json` 和 `episodes.csv` 记录策略名。逐回合的 `native/`
  保存作者评测器输出，统一报表记录成功判定、耗时和录像。原版策略的
  阶段表使用其原生判据，Harness 专用工具阶段会显示为不适用。
  `worker_wall_seconds` 包含仿真进程启动时间，和评测器记录的回合耗时分别保存。
