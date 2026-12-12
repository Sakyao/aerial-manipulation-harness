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

## VLA 动作接口

零样本与微调使用各自基准的同一套观测和动作协议。模型服务声明 checkpoint 身份，
评测记录所用权重。训练、服务和同场景对照的命令见 [VLA 训练与服务](VLA_TRAINING.md)。

| 基准 | 模型输入 | 接入 MPC 的动作 |
| --- | --- | --- |
| AIR-VLA | 四路 224×224 RGB、7 个 Panda 关节角、单指位置及文本 | 输出 `50×12`。每轮消费前 5 步，在 20 Hz 以实测机体位姿为起点积分世界位移和偏航，将其与绝对关节目标通过正运动学换成 EE8。 |
| AM-Bench | 腕视 RGB、实测末端状态和文本 | OpenPI 服务按 AM-Bench 的末端局部相对协议反归一化和解码，评测端收到绝对 EE8，按原生插值执行。 |

EE8 包含末端 XYZ、WXYZ 四元数和归一化夹爪请求。AIR-VLA 的 `--high-level openpi`
自动选择 Panda 的混合动作协议，使用 `--platform quad_panda --controller mpc`。
`airvla_vla` 保留原版 12 维直执行评分路线，使用它自身的控制和评分。原版未定义抽屉关闭
判据，所以全目录把该任务列入 `unscored_tasks`，其余 29 条进入计划。

## 抓姿后端与依赖

使用 `--method grasp_pose=<方法>` 选择端到端 Harness 的抓姿后端。
使用 `scripts/evaluate-grasps.sh --methods <方法> ...` 选择同初态抓取对照。
每个抓姿后端有一个实现文件，命令名和模块由同一份
[注册表](../src/ambench_harness/tools/backends/__init__.py)维护。

| 方法 | 实现文件 | 输入与外部依赖 |
| --- | --- | --- |
| `geometry` | [geometry_search.py](../src/ambench_harness/tools/backends/geometry_search.py) | 保留原中心和 PCA 闭合方向，使用目标掩码、腕视深度和实际夹爪几何搜索深入量。 |
| `geometry_depth_difference` | [grasp_geometry.py](../src/ambench_harness/tools/backends/grasp_geometry.py) | 独立消融。保留上一版基于两侧可见深度差的实现。 |
| `gpd` | [gpd.py](../src/ambench_harness/tools/backends/gpd.py) | 全场景 XYZ 点云和目标采样点。使用 GPD 原版特征、分类器与配置。 |
| `ggcnn` | [ggcnn.py](../src/ambench_harness/tools/backends/ggcnn.py) | 可选裁剪中心的深度图、Kinova 单帧开环选点、作者 Cornell PyTorch 检查点。 |
| `grconvnet_v2` | [grconvnet_v2.py](../src/ambench_harness/tools/backends/grconvnet_v2.py) | 固定 224×224 RGB-D、作者预处理与首选抓姿、Cornell RGB-D 检查点。 |
| `graspgen` | [graspgen.py](../src/ambench_harness/tools/backends/graspgen.py) | 用掩码反投影的目标点云、作者去离群点和 diffusion 采样、Panda 配置。 |

[depth_grasp.py](../src/ambench_harness/tools/backends/depth_grasp.py) 提供相机反投影。
[grasp.py](../src/ambench_harness/tools/backends/grasp.py) 将抓姿转换成统一的末端抵近与闭爪路点。
默认后端和外部路径由 [AM-Bench 预设](../configs/default.json)、
[AIR-VLA 预设](../configs/air-vla.json)及 [柠檬抓取预设](../configs/ambench-lemon-grasp.json)提供。

### 作者实现与控制接口

| 方法 | 作者公开实现 | Harness 的本体适配和差异 |
| --- | --- | --- |
| GG-CNN | [论文第 V-D 节](https://arxiv.org/abs/1804.05172)、[Kinova 开环源码](https://github.com/dougsm/ggcnn_kinova_grasping/blob/master/ggcnn_kinova_grasping/scripts/kinova_open_loop_grasp.py#L32-L145)。作者读取预测宽度并在接近前调节手指，然后下降、闭爪和抬升。候选取作者推理节点的首选像素并直接读取深度。 | 用当前图像内参将网络宽度转换为米，以碰撞网格和滑动关节上下限换算开度。在当前姿态预调开度，并用关节反馈确认到达，再按原 MPC 接近。超过物理范围时按本体限位饱和。保留作者的先调宽再接近顺序，执行器采用基准 MPC，未移植 Kinova 电机参数、力停靠或视觉闭环。 |
| GR-ConvNet v2 | [论文](https://www.mdpi.com/1424-8220/22/16/6208)、[Baxter 推理](https://github.com/skumra/robotic-grasping/blob/master/inference/grasp_generator.py)、[Baxter 执行](https://github.com/skumra/baxter-pnp/blob/master/tasks/pnp.py#L73-L89)。公开执行脚本收到的是 XYZ 和旋转角，先主动开爪，接近后闭爪。 | 开度指令为完全张开、接近、闭合。记录网络宽度供分析，宽度不参与预调或候选筛选。在航空本体上用实测表面和已标定的 TCP 生成闭爪目标，Baxter 深度模式可单独启用。MPC 接近取代 Baxter 的分步下降和力停靠。 |
| GPD | [论文](https://arxiv.org/abs/1706.09911)、[候选开口筛选](https://github.com/atenpas/gpd/blob/master/src/gpd/grasp_detector.cpp#L308-L365)、[ROS 输出字段](https://github.com/atenpas/gpd_ros/blob/master/msg/GraspConfig.msg)。GPD 会输出开口宽度，且原版探测器用开口范围筛选候选。公开检测接口未给出将该值转换成关节预调命令的执行算法。 | 保留作者生成、评分、排序和显式目标采样接口。候选还需符合本体的开口限位。选定后沿用完全张开、接近、闭合，预测宽度只参与可执行筛选和诊断。 |
| GraspGen | [论文](https://arxiv.org/abs/2507.13097)、[光学点云 demo](https://github.com/NVlabs/GraspGen/blob/2dd8852/scripts/demo_object_pc.py)、[公开仿真闭爪脚本](https://github.com/NVlabs/GraspGen/blob/main/scripts/run_grasp_sim_omniverse.py#L28-L62)。推理输出抓姿和置信度。公开仿真 demo 在目标位姿使用关节闭合限位。 | 在基准中完全张开、接近、闭合。AIR-VLA 使用 Panda 权重与 TCP 换算，FA-Hexa 用 Panda 抓姿重定向。未引入宽度预测或估算，FA-Hexa 结果按重定向口径记录。 |

运行 GR-ConvNet v2 需要作者依赖 `scikit-image`。仿真对齐深度已是米，GR-ConvNet v2 的额外相机标定倍率取 1。

FA-Hexa 的两指关节通过 `RobotIO.compute_gripper_targets` 从 `[-1, 1]` 连续插值，单指范围约 1–45 mm。Quad Panda 的 `NativeMpcPipeline` 将同一个归一化命令映射到单指 0–40 mm。物理开度用两指碰撞包围面的间隙计算，满开分别约 90.0 mm 和 79.8 mm。原 MPC 控制输入、低层执行和观测协议沿用现有实现。

### 本体适配核查（2026-12-11）

以下结果来自旧腕视 RGB-D 与实例掩码回放（每个本体各一帧，seed 101），只验证接口与几何，不计入物理成功率。下文历史实验保留运行时的配置。

- **GG-CNN** 沿用像素宽度按裁剪比例还原，再用相机内参、抓取角和表面深度换算物理开度，最后反解本体关节指令。[Kinova 推理](https://github.com/dougsm/ggcnn_kinova_grasping/blob/master/ggcnn_kinova_grasping/scripts/run_ggcnn.py#L117-L144)中的相机距离修正不属于夹爪余量。[开环执行](https://github.com/dougsm/ggcnn_kinova_grasping/blob/master/ggcnn_kinova_grasping/scripts/kinova_open_loop_grasp.py#L50-L58)限制电机命令，未给预测宽度统一加一个长度。保留本体限位，不移植 Kinova 的电机截断值。
- **GR-ConvNet v2** 选择 `contact_center` 时，按最终执行姿态检查已观测的非目标深度点是否进入张开双指或掌部的碰撞凸包。若进入，记录 `compensated_environment_hits` 并以 `compensated_pose_environment_collision` 拒绝，不改变深度或重选候选。这是执行适配，无法证明遮挡区或整段路径无碰撞。回放中 FA-Hexa 双指分别命中 250、282 点，Panda 无命中。
- **GPD** 两份抓取配置使用 `backends.gpd.hand_geometry=robot`。按[原生手爪模型](https://github.com/atenpas/gpd/blob/master/include/gpd/candidate/hand_geometry.h#L53-L72)写入矩形手指厚度、外宽、伸出长度和半高，FA-Hexa 分别约为 21.00、132.00、98.50、13.00 mm，Panda 为 26.43、132.69、46.30、10.50 mm。开度上下限取自本体。按[原生手位定义](https://github.com/atenpas/gpd/blob/master/src/gpd/candidate/hand.cpp#L38-L42)将导出的物理指尖换回执行参考点，不叠加平面深度补偿。原随机采样、初始咬入量、分类与评分保持不变。两次原生回放各生成 5 个候选。设为 `upstream` 可恢复旧配置和参考点。矩形近似无法描述完整指形。
- **GraspGen** 两份配置开启 `backends.graspgen.filter_collisions`，设为 `false` 恢复原来不做场景过滤的路径。使用[作者场景示例](https://github.com/NVlabs/GraspGen/blob/2dd8852e1be60f5f9d277fafcc621835cdf59110/scripts/demo_scene_pc.py#L334-L353)中的[可选碰撞过滤](https://github.com/NVlabs/GraspGen/blob/2dd8852e1be60f5f9d277fafcc621835cdf59110/grasp_gen/utils/point_cloud_utils.py#L309-L409)，阈值 20 mm，采样 2000 个夹爪表面点，最多 8192 个非目标场景点。Panda 使用作者碰撞网格，FA-Hexa 重定向时使用本体张开双指和掌部凸包。分别检查允许的等价方向，保留原分数，禁止执行被拒方向。回放分别保留 FA-Hexa 7/188、Panda 1/152。采样过滤可能漏检或过于保守，不能保证全身可达。模型 +Z 为抵近轴，+X 为闭合轴，65 mm 预抓取退距沿抵近轴反向设置，属于本项目执行约定。

抓取评测 manifest 用 `gpd_hand_geometry` 和 `graspgen_filter_collisions` 记录启用对应后端时的设置。上述修改未改动 Geometry-Search。

### 平面抓姿的指定目标裁剪

GG-CNN 和 GR-ConvNet v2 默认使用 `target_center`。Harness 用第二阶段提供的目标实例掩码的像素质心定位裁剪窗口，
保留窗口内原始背景、非目标物体及深度信息。目标靠近边缘时把窗口平移至画面内。`image_center`
按原作者规则把窗口放在整图中心，用于原流程对照。缺少实例掩码时，`target_center` 返回
`target_center_requires_instance_mask`，两种模式都要求首选中心落在目标区域且有有效深度。
想用仅检测框的流程时，可显式选择 `image_center`，它沿用原有的检测框检查。

| 方法 | 固定裁剪与网络输入 | 宽度和三维位置 |
| --- | --- | --- |
| GG-CNN | 保持裁剪边长等于整图短边的 400/480，随后重采样为 300×300 单通道深度。 | 宽度按裁剪到网络的比例换回原图像素。中心按 OpenCV 的像素中心映射采样原图深度。统一回映射替代旧实现的索引近似，历史输出可能因取整相差一个像素。 |
| GR-ConvNet v2 | 保持 224×224 的原始 RGB-D 窗口，沿用作者的通道顺序及归一化。 | 中心只加裁剪偏移。预测夹宽使用原始表面深度换算，默认反投影到实测表面。`projection_depth: baxter` 复现原作者的 −40 mm 输入深度偏移。 |

这项适配发生在网络输入端。两种模式都使用相同的预训练权重、网络结构、预处理、输出后处理和作者首选规则。
首选不属于目标时记为 `no_grasp`，不选后续候选。矩形、光学点、角度和宽度都基于同一个裁剪变换与原图内参。
可视化中的黄色边框是窗口，青色点是目标质心，绿／红矩形分别表示首选中心属于／不属于目标。

普通 Harness 评测分别设置 `backends.ggcnn.crop_mode` 和 `backends.grconvnet_v2.crop_mode`。
`save_crop_artifacts` 在各后端配置中可选，普通评测默认关闭，配对抓取评测默认开启。
普通评测的 `manifest.json` 在 `grasp_crop_modes` 记录实际采用的模式，配对评测则在 `planar_grasp_crops`
记录模式和图片开关。运行两组配对抓取评测时，复用同一份参考输入和初态，并分别指定裁剪模式。

```bash
for mode in image_center target_center; do
  ./scripts/evaluate-grasps.sh --config configs/ambench-lemon-grasp.json \
    --methods ggcnn grconvnet_v2 --case-limit 2 --crop-mode "$mode" \
    --references-from runs/lemon-paired-20-2026-12-09 --output-dir "runs/lemon-$mode"
done
```

AIR-VLA 对照改用 `--config configs/air-vla.json --cases configs/grasp-meat-can-seeded.json`，以及对应的参考目录。
评测报告给出首选生成数、目标归属数、`no_grasp` 数和物理成功数。归属既可按有效配对初态计数，也可除以实际生成的首选数。
逐回合的 `grasp_crops/` 含原始 RGB、目标掩码、裁剪后的 RGB／深度／掩码、归一化输入预览、质量图和首选矩形。
`network_arrays.npz` 保存原始米制深度、内参、裁剪深度、对齐的网络掩码、精确输入张量和网络后处理图。
`grasp.json` 的 `diagnostics.planar_grasp` 记录窗口偏移、缩放、原图像素、目标归属及拒绝原因。

#### 本体执行适配复核（下列为 legacy 对照）

- GG-CNN 和 GR-ConvNet v2 仍按作者规则输出同一个首选抓姿。夹爪闭合轴没有正反，执行时在沿靠近轴相差 180° 的两个姿态中选择离实测末端更近的一个。接触点、闭合轴和预测宽度保持相同。GraspGen 的 Panda 配置也声明了这种反向对称，接入层使用同一换算。GPD 与 Geometry 不经过这一调整。
- GR-ConvNet v2 给 Baxter 的 −40 mm 目标与其 50 mm 分步下降和力停靠一起使用。直接把该偏移当作航空夹爪的闭爪位置，会让目标位于可见表面之前。`backends.grconvnet_v2.projection_depth` 默认 `surface`，只把原始深度转换为当前本体的 TCP 目标。`baxter` 保留旧移植方式用于对照。
- GraspGen 的公开 Panda 模型网格沿自身 X 轴放置两指，Z 轴为靠近方向，当前轴映射和 Panda 手掌基准换算已核对。模型排序和候选集合保持作者协议。MPC 的可达性和抵近结果仍记录在逐回合报告。
- 原 200 轮中，GG-CNN 主要在闭爪后失败。宽度饱和和首选中心出目标都按模型输出与机械限位记账。GR-ConvNet v2 在肉罐上 20 轮均闭爪，全部未抬升至 10 cm。GraspGen 两场景各 20 轮均有候选，各仅 2 轮下发闭爪。
- 原评测的 GR-ConvNet v2 使用旧 Baxter 深度。新评测的 `manifest.json` 记录 `grconvnet_v2_projection_depth`，`grasp.json` 记录等价姿态选择和调整前后的目标转角。

#### 裁剪对照验证

64 项单元测试及 8 个子测试通过。两套基准各用 seed 101、102，按相同参考观测和物理初态对照两种裁剪，共 16 个仿真回合。

| 场景 | 方法 | 首选归属（每种模式） | 无抓姿（每种模式） | 物理成功（每种模式） |
| --- | --- | ---: | ---: | ---: |
| AM-Bench 柠檬 | GG-CNN | 2/2 | 0/2 | 0/2 |
| AM-Bench 柠檬 | GR-ConvNet v2 | 2/2 | 0/2 | 0/2 |
| AIR-VLA 肉罐 | GG-CNN | 2/2 | 0/2 | 1/2 |
| AIR-VLA 肉罐 | GR-ConvNet v2 | 2/2 | 0/2 | 0/2 |

每个场景另离线重放 20 张固定参考帧。两种裁剪的目标归属计数相同，柠檬的 GG-CNN／GR-ConvNet v2 分别为 20/20、18/20，肉罐分别为 18/20、20/20。
原图、质量图、首选抓姿和逐回合结果在服务器目录 `runs/planar-crop-paired-5FWtnx/`，总览为 `comparison.md`。

### Geometry-Search

- 输入是固定腕视 RGB-D、相机内参和目标实例掩码。现有中心及 PCA/SVD 方向保持不变；深度图反投影得到完整可见场景点云，再用掩码提取目标点。
- 夹爪模型从当前仿真实际启用的 [FA-Hexa URDF 配套 USD](../benchmarks/ambench/source/ambench/ambench/assets/robots/hexa_scorpion.usd) 和 Quad Panda 的 `airvla_quad_panda.usda` 读取。用启用碰撞网格在抓姿参考系内的包围盒表示掌部、两指厚度和长度，用 USD 滑动关节及本体控制限位计算满开包围盒。TCP 换算独立于深入量。
- 参考 [GPD 的几何深入搜索](https://github.com/atenpas/gpd/blob/master/src/gpd/candidate/finger_hand.cpp#L99-L130)，沿相机 Z 以 **5 mm** 步长搜索，范围由有效指长和掌部的位置限定。点云碰撞余量为 **1 mm**。每个候选使用执行时的满开几何，检查固定朝向下从预抓取路点到最终抓姿的轴向扫掠，再检查非目标点是否挡在闭爪扫掠区。
- 夹持支持由相对两侧的可见轮廓点给出。沿抓取与手指厚度方向配对，两侧各需至少 3 个匹配像素，双侧支持仅用作可行性条件。默认 `deepest` 在全部通过的候选中优先选最深的位置，碰撞余量仍为 1 mm。`support` 消融沿用配对数、余量、较浅深度的旧排序。这个条件也能评价只看到平面的罐盖，且不补齐隐藏侧面。
- 场景点云先按实测末端位姿、指关节开度和夹爪碰撞包围盒剔除当前夹爪自身点，目标掩码内的点始终保留。深度图仍保留原始读数，自身遮挡后的区域继续按未观测处理。
- 新进入目标表面深度后的指尖/掌部空间必须有深度射线证明可通行。被遮挡、超出画面或没有深度返回的采样点均拒绝该候选。靠近相机的部分与轴向扫掠使用可见点云检查，未覆盖进场时整机姿态变化与视野外碰撞。所有候选被拒时返回 `no_grasp`，记录每个深度和拒绝原因。
- **深入量**从目标中心像素的可见表面沿相机 Z 起算。**TCP 偏移**只用于从指尖参考换成 MPC 所控末端点。**预抓取距离**仍是原执行的 65 mm，必要时保留原来的额外 175 mm 抵近段。旧算法通过 `--methods geometry_depth_difference` 单独评估。

普通评测用 `backends.geometry.insertion_ranking` 配置排序。同初态抓取评测可用 `--geometry-ranking support` 启用旧排序。`manifest.json` 写入 `geometry_insertion_ranking`，逐回合的 `geometry_search` 保存实际模式。未指定排序的请求统一使用 `deepest`。复跑旧实验时请显式指定 `support`。

每回合 `grasp.json` 记录预测宽度、物理开度目标、归一化指令、最后一个抵近采样的实测开度、闭爪瞬间开度、最终抓姿及搜索候选。未下发闭爪的回合仅有抵近阶段的观测，未虚构闭爪前的测量值。

### 开度与 Geometry-Search 验证

两套基准各复用固定的 seed 101、102 腕视 RGB-D 与掩码，每种方法使用相同参考输入和物理复位协议。AM-Bench 为 FA-Hexa + MPC 的 LemonHarvesting，判据是摘下后持续夹持。AIR-VLA 为 Quad Panda + MPC 的肉罐抓取，判据是抬升至少 10 cm 并持续 0.5 s。

| 方法 | AM-Bench 柠檬 | AIR-VLA 肉罐 |
| --- | --- | --- |
| Geometry-Search | 0/2（`no_grasp` ×2） | 2/2 |
| Geometry 深度差消融 | 0/2（`not_detached` ×2） | 2/2 |
| GG-CNN | 0/2（`not_detached` ×2） | 1/2（`lift_not_held` ×1） |
| GR-ConvNet v2 | 0/2（`not_detached` ×2） | 0/2（`lift_not_held` ×2） |
| GPD | 2/2 | 2/2 |
| GraspGen | 0/2（`approach_not_reached` ×1、`not_detached` ×1） | 0/2（`approach_not_reached` ×1、`controller_failed` ×1） |

- GG-CNN 的柠檬两轮预测开度为 52.48、55.05 mm，指令 +0.147、+0.206，闭爪前实测 52.50、55.05 mm。肉罐两轮预测 71.85、65.82 mm，指令 +0.800、+0.650，实测 71.85、65.79 mm。四轮的绝对差都在 0.04 mm 内。
- Geometry-Search 的肉罐两轮均选择 0 mm，候选直接与可见表面对齐，各有两个更深候选因满开手指或掌部碰撞被拒。柠檬两轮各搜索 20 个位置，满开夹爪均与可见点云相交，返回 `no_grasp`。旧深度差法给出约 7 mm 深入，在这两轮均未摘下。
- 单元测试为 54 项通过，另有 8 个通过的子测试。初次并行启动的超时已用独立仿真 worker 补跑。以上是两种子的物理验证结果，未据这些回合改变通用参数。

逐回合台账和四组报告保存在服务器仓库的 `runs/gripper-geometry-search-0QEpRL/` 中。台账为 `trial-metrics.tsv`，分组报告为 `lemon-geometry/report.md`、`lemon-serial/report.md`、`can-geometry/report.md` 和 `can-serial/report.md`。

### VLA 抓取评测方法

| 基准 | 零样本 | 微调 | 共用适配器 |
| --- | --- | --- | --- |
| AIR-VLA 肉罐 | `pi05_zero_shot_airvla` | `pi05_airvla_meat` | [airvla_ee_policy.py](../src/ambench_harness/adapters/airvla_ee_policy.py) |
| AM-Bench 柠檬 | `pi05_zero_shot_ambench_ee` | `pi05_ambench_lemon` | [ambench_ee_policy.py](../src/ambench_harness/adapters/ambench_ee_policy.py) |

旧肉罐零样本结果使用了 DROID 协议。新评测方法有独立名称，历史结果按原协议解释。
启用的相机、动作表示、归一化文件和权重身份应随对照结果一起保存。

### 可选的抓取执行层对照（2026-12-11）

基线提交为 `5003034`。默认保持旧执行路径。下列参数可分别写入 JSON 的 `grasp_execution`，或在 `scripts/evaluate-grasps.sh` 使用对应命令行参数。全任务 Harness 从 JSON 读取同一组参数。每次运行的 manifest 和抓姿诊断保存实际开关。

| JSON 键 | 抓取评测参数 | 基线 | 可选值与作用 |
| --- | --- | --- | --- |
| `planar_reference` | `--planar-reference` | `reference_surface` | `contact_center` 只移动 GG-CNN、GR-ConvNet v2 两个平面后端的执行参考点 |
| `closure_check` | `--closure-check` | `legacy` | `measured_contact_region` 使用双指实测位置和速度，保留原来的稳定时间 |
| `orientation` | `--orientation` | `legacy` | `symmetric_feasible` 在同一抓姿上检查两种朝向 |
| `self_filter` | `--self-filter` | `legacy` | `raw` 保留原点云，`robot_geometry` 使用保守的本体外壳过滤 |
| `approach` | `--approach` | `position` | `force_guarded` 最后 65 mm 限速并监测力，强制实测闭爪条件，不能因触碰跳过检查 |

例如，只换平面抓取的参考点时，在已有评测命令后加 `--planar-reference contact_center`。然后保留同一 `--references-from`，再加 `--closure-check measured_contact_region`。选择 GR-ConvNet v2 的旧 Baxter 对照时，保留 `reference_surface`，将 `backends.grconvnet_v2.projection_depth` 设为 `baxter`。它沿观测射线改变反投影深度，不能和夹持面补偿叠加。新执行选项用于抓姿后端，VLA 不参与这组对照。

#### 物理参考点和闭爪条件

正向为夹爪前伸方向。按 USD 中启用的碰撞网格和关节变换，取两指内侧可用夹持面的轴向交集。所有长度以 mm 计。Panda 的控制 TCP 位于手掌原点前方 65 mm，已在换算中扣除。

| 本体 | TCP 至旧参考点 | TCP 至最前端 | 有效夹持区间 | 中心 | 指令前移 | 计划指尖深入量，基线 → 补偿 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FA-Hexa | 180 | 194 | 94–194 | 144 | 36 | 14 → 50 |
| Quad Panda | 47 | 47.30 | 29.65–47.15 | 38.40 | 8.60 | 0.30 → 8.90 |

指令前移量为旧参考点距离减去夹持面中心距离。补偿后夹持面中心与可见表面对齐，未估算物体中心或背面。预抓取退距仍为 65 mm。GPD 和 GraspGen 只记录执行误差与两指位置，它们不提供对应的可见表面点，不填造表面深入量。Geometry-Search 的搜索深入量基于旧参考点，指尖深入量还包括指尖超出该点的部分。

实测门限采用夹持面长度和厚度各四分之一、上限 5 mm。姿态上限取 0.08 rad 与横向允许误差对应的指尖偏角中较小者。速度上限为轴向容差除以 0.15 s，最高 25 mm/s。开度沿用 2 mm 的预张开容差。每帧由两根手指的实测关节位置独立计算，取较浅一侧的深入量，使用两侧夹持面中心较大的运动速度。原有位置和姿态验收仍保留，再额外检查这些条件，第一次发闭爪命令前复查一次。以上是仿真工程限值，不能视为已完成控制精度统计标定。

#### 朝向与自滤

- 五种后端复用等价姿态枚举。仅在碰撞包围盒满足双指对称检查时比较两个方向，GraspGen 还须声明其模型对称。保持原始候选和分数，检查预张开时的双指、掌部、腕部、末段直线扫掠和非目标闭合扫掠。已选抓姿无可行朝向时停止，不改选次优。Geometry-Search 对每个方向独立执行原几何搜索，默认按最大可行深度优先，同深度选较小转角，执行前不再翻转。检查范围限于观测点和末段路径，不能保证整个机械臂的可达性或遮挡区域安全。
- `legacy` 保持 Geometry 原有包围盒自滤，GPD 使用全场景。`robot_geometry` 使用拍摄时的本体状态和未膨胀包围盒，进一步要求点位于碰撞凸包内侧 1 mm 薄层。保留目标点，不补写深度或清空射线。GPD 目标采样及上游随机搜索不变。相邻表面仍可能被凸包近似误删。平面网络和 GraspGen 的输入不变，启用朝向检查时可对其执行检查点云单独自滤。

#### 力反馈

`scripts/calibrate-grasp-contact.py OUTPUT --dt 0.004` 和 `--dt 0.008333333333333333` 在独立平面上测试 100 g 探针。两种步长静载均为 0.981 N，未接触读数为 0 N。10、20、40、80 mm/s 的冲击峰值分别为 0.241、0.482、0.997、1.998 N 和 0.114、0.230、0.462、0.925 N。选两组峰值均低于半个参考载荷的最高实测速度 20 mm/s。0.10 N 触发线位于空载和最小冲击之间。轴向过载线取一个参考载荷，持续 40 ms 终止。这些数值用于仿真，尚未验证为实机安全限值。

四个 Isaac Lab ContactSensor 覆盖两指、掌部及相邻腕部。读取 PhysX 的世界系法向合力历史，沿实测前伸轴分解。闭爪前侧向碰撞或掌腕异常立即终止。轴向接触锁存实测位姿，替换抵近和闭爪目标并清除原前进插值，闭爪验收仍相对原计划。闭爪后两指的正常横向夹紧力单独处理。传感器没有提供切向摩擦力或独立六维腕力。以执行器更新周期响应，完整 Harness 调用频率可能低于独立抓取评测。模型、候选分数、GPD 采样与 MPC 参数均未改变。

#### 单初态对照

服务器 `runs/grasp-execution-7svTLf/` 保存两个仿真的 seed 101 原始观测校验值、逐回合结果、视频与标定采样。每个场景各组使用相同的原始观测文件，独立物理重置。下表是实现检查，不估计总体成功率。

| 单项设置 | FA-Hexa 柠檬 | Quad Panda 肉罐 |
| --- | --- | --- |
| GG-CNN 旧执行 | 未摘下，闭爪前指尖深入 3.39 mm | 成功，0.63 mm |
| GG-CNN 仅改夹持中心 | 未摘下，38.49 mm | 成功，9.24 mm |
| GR-ConvNet v2 仅改夹持中心 | 未摘下，37.69 mm | 成功，9.19 mm |
| GG-CNN 夹持中心加实测门限 | 轴向不足，未闭爪 | 成功，10.00 mm |
| Geometry 仅改等价姿态 | 成功，选 50 mm 搜索深度 | 成功，选 35 mm 搜索深度 |
| GPD 原始点云 | 未抵近 | 成功 |
| GPD 保守自滤 | 未抵近 | 成功 |
| GG-CNN 夹持中心、实测门限及力保护 | 侧向 0.126 N，终止 | 成功，9.02 mm，轴向触发晚于首次闭爪 60 ms |

`diagnostics.selected_grasp` 为计划值，`at_close` 为第一次闭爪指令前的实测值。没有闭爪时检查 `last_gate`、`closure_block` 和 `outcome`。`contact_guard.samples` 各列为仿真秒、轴向阻力、手指侧向峰值、掌部和腕部法向合力模长，力单位 N。姿态以弧度、距离以米记录。闭爪前轴向锁存只经单元测试和标准载荷回放验证。这组实际抓取未覆盖该分支。原 `runs/grasp-by-method-20-fq4pPX/summary.md` 保持 Geometry 柠檬 17/20、肉罐 19/20 本来的结果，未重跑完整评测。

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

Run one recorded test case with the three default grasp-pose backends on the same Quad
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
The pose-backend case directory includes the target mask, the exact shared input,
the measured reset state, and the optional videos. Cases with invalid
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
