# 抓取方法与本体适配

本页说明腕视输入、抓姿生成与统一 MPC 之间的接口。见[最终五方法结果与版本来源](GRASP_FINAL.md)、[评测入口](POLICY_EVALUATION.md#抓姿后端与依赖)、[首轮 200 次](GRASP_200.md)和[中间 120 次](GRASP_120.md)。下文描述最终纳入的版本，历史差异单独标注。

| 方法与 `--methods` 值 | 算法输入 | 原生输出 | 预张开 |
| --- | --- | --- | --- |
| Geometry-Search `geometry` | 可见场景点、目标点、手爪几何 | 固定方向下可行的深入位置 | 全开 |
| GG-CNN `ggcnn` | 单通道深度 | 逐像素质量、平面角、宽度 | 按预测宽度预调 |
| GR-ConvNet v2 `grconvnet_v2` | 四通道深度及 RGB | 逐像素质量、平面角、宽度 | 全开 |
| GPD `gpd` | 场景点云和目标采样点 | 六自由度抓姿、评分、开口宽度 | 全开 |
| GraspGen `graspgen` | 目标点云 | 手掌刚体变换、置信度 | 全开 |
| M2T2 + GraspMolmo `graspmolmo`（实验） | 完整 RGB-D、内外参、任务指令 | M2T2 六自由度候选及 GraspMolmo 选中索引 | 全开 |

[配对评测脚本](../scripts/evaluate-grasps.sh)用 `--methods` 选取表中一个或多个后端。各方法共用[柠檬配置](../configs/ambench-lemon-grasp.json)或[肉罐配置](../configs/air-vla.json)。复核外部依赖时请同时比对[运行时文件指纹](grasp-200/backend.sha256)和[归档时补录的 GPD 文件指纹](grasp-200/gpd-extra.sha256)，另见[最终依赖清单](grasp-final/backend.sha256)与[上游版本](grasp-final/upstream.txt)。

## 共用执行接口

**必要接口适配**解决单位、参考系和控制量的对应关系。**实验协议适配**约束抓哪个目标、使用哪些观测。**执行策略适配**决定如何接近、拒绝或执行一个候选。后两类选择都可能改变最终成功率。网络权重和打分函数保持原样，输入、候选可行域和执行器会影响实际选中的抓姿。

1. [后端注册](../src/ambench_harness/tools/backends/__init__.py)通过 `grasp_pose` 选择实现。配对评测提供同种子共用的腕视 RGB-D、实例掩码、内外参和独立物理复位。完整 Harness 从定位工具取得观测，输入质量可能不同。
2. [平面反投影](../src/ambench_harness/tools/backends/depth_grasp.py)把原图像素和以米计的深度变成相机 XYZ。已知角度和裁剪比例时，像素宽度按两个焦距及该方向的投影换为米。三维后端直接提供空间抓姿。
3. [公共执行器](../src/ambench_harness/tools/backends/grasp.py)读取相机系参考点、3×3 旋转矩阵、分数和宽度字段，处理有效性、适用的开度约束与等价朝向。通过相机外参转至本体控制坐标系，减去旋转后的 TCP 到参考点向量，得到 MPC 的 `XYZ + WXYZ + gripper`。位置以米计，四元数实部在前，夹爪 +1 全开、−1 闭合。两指间隙由[碰撞网格和关节限位](../src/ambench_harness/tools/gripper.py)标定。
4. 沿选中抓姿的前伸轴反向退 65 mm 得到预抓取点。距该点超过 270 mm 时，先经过再后退 175 mm 的远端航点。随后抵近、闭爪、按基准撤离或抬升。该路径是公共执行策略。多个候选的计算筛选与一次物理尝试分别计数。

### 三种距离的区别

TCP 换算描述同一只手的不同参考点。深入量决定夹爪相对可见表面的位置。预抓取退距决定从何处开始最后一段接近。

| 碰撞几何标定，mm | 满开间隙 | TCP 至旧参考点 | TCP 至最前端 | 有效夹持区间 | 夹持面中心 | 平面目标前移 | 计划指尖深入 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| FA-Hexa | 90.0 | 180 | 194 | 94–194 | 144 | 36 | 50 |
| Quad Panda | 79.83 | 47 | 47.30 | 29.65–47.15 | 38.40 | 8.60 | 8.90 |

[执行参考点](../src/ambench_harness/tools/execution.py)沿手指前伸方向移动“旧参考点距离 − 夹持面中心距离”。仅 GG-CNN 和 GR-ConvNet v2 使用`contact_center` 策略。它将有效夹持面中心放到首选像素的可见表面，物体真实中心和背面仍然未知。表中最后一列是计划值，实际值见 `diagnostics.at_close`。原参考面、严格闭爪、力停靠等对照开关见[配置表](POLICY_EVALUATION.md#执行层开关)。

### 平面抓取的停靠与闭爪

仅 GG-CNN 和 GR-ConvNet v2 的最终组启用 `force_guarded` 与 `position_or_contact`。网络只看一帧。[评测公共执行器](../src/ambench_harness/airvla_grasp.py)、[柠檬执行器](../src/ambench_harness/ambench_grasp.py)与 [Harness](../src/ambench_harness/policy.py)共用下列语义。

1. 以五次轨迹抵近，峰值 20 mm/s。正常到位沿用公共位置和姿态判断（配对评测为 16 mm、0.20 rad），保留预张开确认。[指尖、夹持面、横向误差和速度](../src/ambench_harness/tools/execution.py)用于诊断，不再单独否决闭爪。
2. [ContactGuard](../src/ambench_harness/tools/contact_guard.py) 在每个物理采样时刻先将双指世界系法向力相加，投影到当前抵近轴的反向，取正部，再取控制周期内峰值。达到 0.10 N 时锁存实测位姿，停止前进。到位或接触均结束抵近，不再等原航点或持续到位 0.15 s。
3. [GG-CNN 开环脚本](https://github.com/dougsm/ggcnn_kinova_grasping/blob/master/ggcnn_kinova_grasping/scripts/kinova_open_loop_grasp.py#L95-L125)停靠后等待 0.10 s。[Baxter 执行脚本](https://github.com/skumra/baxter-pnp/blob/master/tasks/pnp.py#L36-L89)没有额外停顿，GR-ConvNet v2 在下一控制周期发闭爪指令。等待期间仍检查接触与异常受力。
4. 闭爪指令前，单指横向力达到 0.981 N 或轴向阻力达到 0.981 N 并持续 0.040 s 时中止。指令发出后不再套用抵近轴向过载判据。抵近与闭爪期间均检查掌部、腕部接触（0.10 N）和传感器数据有效性。

这些是仿真接口与安全策略。双指合力仅含接触法向分量，缺少真实腕部力传感器的摩擦、力矩等信息，不能识别接触对象。单指横向峰值可能来自正常斜接触。0.981 N 取自 100 g 参考负载，未标定为不同本体的损伤边界。详见[标定回放和局限](GRASP_FINAL.md#工程核验)。

## Geometry-Search

**来源与算法。** 本项目 2026 年自研几何基线，无独立论文或预训练权重。借鉴 [GPD 指爪深入搜索](https://github.com/atenpas/gpd/blob/master/src/gpd/candidate/finger_hand.cpp)，只做几何计算。实现和注册分别见 [geometry_search.py](../src/ambench_harness/tools/backends/geometry_search.py) 和 [grasp_geometry.py](../src/ambench_harness/tools/backends/grasp_geometry.py)。

**实际流程。** 从有效目标像素中选最接近二维坐标中位数的像素，以其深度和焦距构造平面坐标。SVD 短轴给出闭合方向，沿相机光轴接近。目标投影的 2% 和 98% 分位用于估计横向跨度。深入量由三维搜索决定。

- **接口** 用本体启用的两指和掌部碰撞几何、关节位置及 TCP 建立满开包围盒，限定搜索范围并与实际全开指令匹配。
- **协议** 由同一深度图反投影全场景和掩码内目标，保留目标周围的场景点。按[自身几何](../src/ambench_harness/tools/self_filter.py)剔除手爪点，保护掩码内目标。遮挡区域保持未知。
- **执行** 每 5 mm 检查有效夹持区、双侧支持、静态碰撞、抵近和闭合扫掠及远端可见性，留 1 mm 碰撞余量。双侧支持只作可行性约束，`deepest` 选择最深可行位置。无解记 `no_grasp`。

**保留与局限。** 固定光轴、可见轮廓和包围盒近似限制了侧抓及遮挡物体上的适用性。这里没有 GPD 学习分类器或全身路径搜索。`--geometry-ranking support` 保留点对数优先排序，`--methods geometry_depth_difference` 保留独立的旧深度差估计。两种对照均未进入本轮。

## GG-CNN

**来源与算法。** Morrison 等，[Closing the Loop for Robotic Grasping](https://arxiv.org/abs/1804.05172)，RSS 2018。[作者仓库](https://github.com/dougsm/ggcnn)的 [v0.1 Cornell 权重](https://github.com/dougsm/ggcnn/releases/tag/v0.1)使用 `ggcnn_epoch_23_cornell_statedict.pt`。全卷积网络从深度图生成质量、双角余弦和正弦、宽度图，支持连续更新抓姿。

**实际流程。** [ggcnn.py](../src/ambench_harness/tools/backends/ggcnn.py)沿用 [Kinova 推理节点](https://github.com/dougsm/ggcnn_kinova_grasping/blob/master/ggcnn_kinova_grasping/scripts/run_ggcnn.py)的单帧开环分支。窗口边长取原图短边的 400/480，重采样到 300×300。补洞、减均值、裁限、推理，平滑质量与角度，取质量全局最大像素，宽度乘 150 恢复网络像素单位。

- **接口** 按[裁剪变换](../src/ambench_harness/tools/backends/planar_crop.py)恢复原图位置和宽度，以原始表面深度、当前相机内参换算米制开度，再反解本体关节指令。Kinova 电机数值和相机安装偏移只适用于原硬件。
- **协议** `target_center` 将固定窗口移至掩码质心，边缘平移，保留窗口内实际背景。首选中心越出目标或深度无效即拒绝。`image_center` 用于原中心对照。
- **执行** 保留[先预调开度再抵近](https://github.com/dougsm/ggcnn_kinova_grasping/blob/master/ggcnn_kinova_grasping/scripts/kinova_open_loop_grasp.py)的顺序，按本体限位饱和并确认关节开度。原脚本限制电机输出，未给出通用的额外毫米余量。使用等价短转角与夹持面补偿。

**保留与局限。** 保留作者网络、权重及开环首选规则。目标裁剪改变视野，MPC 位置接近替代 Kinova 设备执行。沿用开环接触停靠思路，未引入连续视觉伺服或 Kinova 硬件力阈值。单帧平面抓姿缺少独立的三维深入量，提前闭爪会影响包围程度。

## GR-ConvNet v2

**来源与算法。** Kumra 等，[GR-ConvNet v2: A Real-Time Multi-Grasp Detection Network for Robotic Grasping](https://doi.org/10.3390/s22166208)，Sensors 2022。[官方仓库](https://github.com/skumra/robotic-grasping)的[四通道 Cornell 模型](https://github.com/skumra/robotic-grasping/tree/183c6f68c44c1c7ff0f07707e2db6fcfd6840d2d/trained-models/cornell-randsplit-rgbd-grconvnet3-drop1-ch32)为 `epoch_19_iou_0.98`。本地转换为 `grconvnet_v2_cornell_state_dict.pt`，归档时核对了全部 115 个张量的原始数据。残差网络从深度和颜色图预测平面抓取质量、角度与宽度。

**实际流程。** [grconvnet_v2.py](../src/ambench_harness/tools/backends/grconvnet_v2.py)使用作者 `grconvnet3.GenerativeResnet`，32 个基础通道。同步裁剪深度、RGB，按作者图像类处理后按 D、R、G、B 拼接，调用作者的 `post_process_output` 与 `detect_grasps`，只检查首选。参见[抓姿生成源码](https://github.com/skumra/robotic-grasping/blob/master/inference/grasp_generator.py)。

- **接口** 仿真深度已为米。使用当前内参和相机外参将首选点、平面角转为三维目标。预测宽度用于记录。
- **协议** 目标质心平移固定 224×224 窗口。保留背景和首选归属检查，与 GG-CNN 共用裁剪记录和拒绝规则。
- **执行** 沿用 [Baxter 脚本](https://github.com/skumra/baxter-pnp/blob/master/tasks/pnp.py)全开、接近、闭合的顺序。使用 `projection_depth=surface` 和 `contact_center`。原 200 回合额外在[最终选定姿态](../src/ambench_harness/tools/backends/grasp.py)检查非目标点是否进入张开双指或掌部碰撞凸包，命中即拒绝并记录 `compensated_environment_hits`。该规则改变可执行候选数，作者 Baxter 脚本未使用。当前默认关闭，可用 `--grconvnet-collision reject` 配合 `contact_center` 恢复。

**保留与局限。** 保留网络与首选生成逻辑。作者的 −40 mm 反投影偏移由 `projection_depth=baxter` 和 `reference_surface` 单独复现。最终采用 MPC 轨迹及上述接触停靠。关闭额外点云拒绝后，邻近障碍仍可能阻碍抵近。

## GPD

**来源与算法。** ten Pas 等，[Grasp Pose Detection in Point Clouds](https://arxiv.org/abs/1706.09911)，IJRR 2017。[官方 GPD](https://github.com/atenpas/gpd)在局部点云中采样手爪位姿，通过几何条件构造候选，以多通道局部表示和分类器评分。采用 [Eigen 配置](https://github.com/atenpas/gpd/blob/master/cfg/eigen_params.cfg)与 [15 通道 LeNet 参数](https://github.com/atenpas/gpd/tree/master/models/lenet/15channels/params)。

**实际流程。** [gpd.py](../src/ambench_harness/tools/backends/gpd.py)把场景 XYZ 和目标采样点分别传给 [C++ 导出器](../integrations/gpd/grasp_csv.cpp)，调用上游探测器，输出位置、三根轴、评分和开口宽度。沿用作者搜索、分类和评分，公共执行器按得分检查本体可执行条件。

- **接口** 根据[手爪模型](https://github.com/atenpas/gpd/blob/master/include/gpd/candidate/hand_geometry.h)写入指厚、外宽、伸出长度、半高和实际开度限位。FA-Hexa 前四项为 21.00、132.00、98.50、13.00 mm，Panda 为 26.43、132.69、46.30、10.50 mm。几何参数改变可行域。按[手位定义](https://github.com/atenpas/gpd/blob/master/src/gpd/candidate/hand.cpp)由物理指尖沿前伸轴分别回退 14.0 和 0.3 mm 至公共参考点，避免重复计算指尖偏移。
- **协议** 通过上游显式采样接口限定目标位置，碰撞输入保留全场景。`self_filter=legacy` 下 GPD 也会收到可见的机器人自身点。
- **执行** 宽度参与可执行筛选。公开检测器没有给出本体电机预调规则，执行采用项目全开、抵近、闭合路径。沿用 GPD 原朝向。`hand_geometry=upstream` 保留旧配置和参考点对照。

**保留与局限。** 探测器内部随机搜索、初始咬入量和评分逻辑沿用原版，指定采样区域及手爪配置影响生成结果。矩形夹爪近似与真实轮廓存在差异，局部几何可行无法保证整机可达。场景种子不保证原生多线程探测器逐位确定。

## GraspGen

**来源与算法。** Murali 等，[GraspGen: A Diffusion-based Framework for 6-DOF Grasping with On-Generator Training](https://arxiv.org/abs/2507.13097)，2025 年预印本。[作者仓库](https://github.com/NVlabs/GraspGen)与 [GraspGenModels](https://huggingface.co/adithyamurali/GraspGenModels) 的 `graspgen_franka_panda.yml`、`graspgen_franka_panda_gen.pth` 和 `graspgen_franka_panda_dis.pth`。扩散生成器从目标点云采样刚体变换，判别器估计置信度。

**实际流程。** [graspgen.py](../src/ambench_harness/tools/backends/graspgen.py)将目标点云中心化、调用上游离群点去除与[扩散采样器](https://github.com/NVlabs/GraspGen/blob/2dd8852e1be60f5f9d277fafcc621835cdf59110/grasp_gen/grasp_server.py)，请求 200 个候选，分数阈值 0.8，恢复平移。输出不含单独开度。

- **接口** 作者 +Z 抵近、+X 闭合，按列 `[2,0,1]` 映射到执行器 +X 抵近、+Y 闭合。Panda 保留手基座至 TCP 的 65 mm 变换。FA-Hexa 使用 Panda 模型的参考深度重定向到航空夹爪，这一跨本体映射属于近似。
- **协议** 实例掩码分离目标点和其余场景点。生成器只读取目标点，过滤器读取非目标场景点。
- **执行** 原 200 回合启用[官方示例](https://github.com/NVlabs/GraspGen/blob/2dd8852e1be60f5f9d277fafcc621835cdf59110/scripts/demo_scene_pc.py)的[可选碰撞过滤](https://github.com/NVlabs/GraspGen/blob/2dd8852e1be60f5f9d277fafcc621835cdf59110/grasp_gen/utils/point_cloud_utils.py)，距离阈值 20 mm，夹爪表面 2,000 点，场景最多 8,192 点。Panda 用作者网格，FA-Hexa 用实际张开双指与掌部凸包。对允许的等价方向分别检查，保留通过方向和原始分数。全开接近后闭合。当前按该示例默认关闭过滤，`backends.graspgen.filter_collisions=true` 恢复原实验。20 mm 是采样表面到非目标点的最小间距要求。关闭过滤可能让环境碰撞或不可达的候选进入执行。

**保留与局限。** 复用 Panda 权重、采样和判别器，未训练航空夹爪模型。等价方向检查、重定向网格和公共航点属于项目适配。采样式碰撞过滤可能误拒或漏检，未覆盖机械臂、机身和整段运动的动力学约束。


## M2T2 + GraspMolmo

[推理入口](../src/ambench_harness/tools/backends/graspmolmo_infer.py)按 [M2T2 真实场景示例](https://github.com/NVlabs/M2T2/tree/be2e5f6feae2f961615ab0f7b643f0f98b0c3a50)对同一帧采样五次，使用 0.4 接触阈值，保留顺序和置信度。将候选变换到相机系，分块计算作者的三维代表点，再由 [GraspMolmo 的 pred_grasp](https://github.com/abhaybd/GraspMolmo/blob/73990b5c5121ac5ab5fd402453bfeeefd270d153/graspmolmo/inference/grasp_predictor.py)按原任务指令选取最近投影。距离相同取原序首项。无候选或无法解析点时记录无抓姿。掩码随观测传入，不裁背景、不限制目标内候选。

[后端](../src/ambench_harness/tools/backends/m2t2_graspmolmo.py)沿用诊断原方案 A。M2T2 的 +Z 抵近、+X 闭合，按列 [2, 0, 1] 换为公共坐标。Panda 从手掌沿抵近轴前移 65 mm 到控制点。FA-Hexa 将实测指腹中心对齐到 M2T2 的 103.4 mm 抓取中心。全开抵近，使用默认到位条件和原姿态，无额外过滤、翻转、深入搜索或重选。权重与环境见[入口说明](POLICY_EVALUATION.md#graspmolmo)。

历史诊断与冻结五方法分开统计。柠檬 0/18，肉罐 2/19。另有三轮显存不足未启动。36 对已生成抓姿的物理对照中，改为 FA-Hexa 指尖对齐或收紧 Panda 闭爪前位置容差均未改变任何回合的成败。这些结果仅反映两项空中抓取任务的系统表现，不用于语义能力排名。

## 下游执行边界

- [GPD 论文的机器人实验](https://arxiv.org/pdf/1706.09911#page=12)包含面向 Baxter 的逆解、规划及选择步骤。本项目保留上游随机采样与分类评分、既有手爪几何及开度接口，未移植 IKFast、OpenRAVE 或另写可达性排序。
- [GraspGen 论文 §4.5](https://arxiv.org/html/2507.13097v1)的实机流程使用 Robotiq 夹爪和 cuRobo 等下游可行性检查。这里保留预训练生成器、判别器及原有分数顺序。官方可选点云过滤关闭，不补充 IK 或路径筛选。模型内部生成多组候选不产生第二次物理尝试。
- 两者均由统一 MPC 执行。模型评分高并不保证当前本体可达，无路径或环境干扰造成的失败计入系统结果。
