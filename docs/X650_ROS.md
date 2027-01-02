# X650、MPC 与 ARC 的仿真接入

## 统一评测的控制回路

[统一入口](X650_EVALUATION.md)的飞行步骤默认使用 `--transport ros2`。每次飞行使用一个单独的本机 ROS 命名空间。Isaac 先提供本体测量和参考，收到对应步的执行量才推进一帧。通信失败会中止该试次，按基础设施异常记录。直接控制对照显式使用 `--transport direct`。

~~~text
Isaac Lab 进程 ↔ 进程间套接字 ↔ ROS 2 bridge 节点
                                     ↕ ROS 2 话题
    X650 acados ↔ 进程间套接字 ↔ ROS 2 control 节点
~~~

这两个套接字仅用于同一台机器上不同 Python 环境之间传输定长数值包。控制请求和执行结果必须经过 ROS 2 话题。Isaac、rclpy 和求解器可以分别使用兼容的解释器和动态库。模型调用及技能编排仍在 Python 层。

| 命名空间内的话题 | 消息 | 用途 |
|---|---|---|
| `clock` | `rosgraph_msgs/Clock` | 仿真时间，每秒 120 个物理步 |
| `odom`、`joint_states` | `nav_msgs/Odometry`、`sensor_msgs/JointState` | 飞行器位姿、速度、机械臂、夹指和倾转状态 |
| `position_cmd`、`joint_targets` | `arcmsgs/PositionCommand`、`sensor_msgs/JointState` | 位置、速度、偏航和关节目标 |
| `actuation` | `std_msgs/Float64MultiArray` | 带步号的求解状态、推力、倾角、关节、偏置和控制分配记录 |

[消息交换](../integrations/arc_x650/arc_x650/lockstep.py)检查时间戳、请求编号及结束确认。[仿真接口](../src/ambench_harness/x650/ros_control.py)检查执行量和求解状态，并保存 `ros_control.npz`。复核检查连续步号、求解次数、控制分配和实际运动记录。120 Hz 是仿真步频，墙钟速度随硬件、模型、渲染和通信变化。

## 准备 ROS 2

使用独立的 ROS 2 Humble 构建环境，需有 rclpy、rclcpp、rosidl、标准消息、colcon 和 CMake。局部规划还需要 C++17、Eigen3、PCL 和 NLopt C++ 头文件与库。使用外部 [ARC 源码](https://github.com/bayes1900/arc/tree/0851112bc62adcad6a5444eb3a22e504a44668d7)，本项目没有打包上游源码或二进制。构建前确认源码与上游依赖的许可。

~~~bash
# 在仓库根目录保存路径，ARC_ROOT 指向单独的 ARC 检出目录
export HARNESS_ROOT="$PWD"
export ARC_ROOT="$(realpath "$ARC_ROOT")"
git -C "$ARC_ROOT" rev-parse HEAD
test -f "$ARC_ROOT/arc/include/fastplanner/fastplanner.h"
source /opt/ros/humble/setup.bash
mkdir -p "$ROS_WORK"
cd "$ROS_WORK"
colcon build --merge-install --base-paths "$ARC_ROOT/msgs" \
  "$HARNESS_ROOT/integrations/arc_x650_planning" \
  --packages-select arcmsgs arc_x650_planning
~~~

`ROS_WORK` 由使用者设为可写的独立工作区。只需要控制回路时，可只构建 `$ARC_ROOT/msgs` 中的 `arcmsgs`。回到 Isaac 终端单独设置以下路径，避免把 ROS 的 Python 库混入 Kit。ROS 控制端的 `arc_x650` 由运行器从本仓库加载。非系统安装的 Humble 请把前缀和解释器都改为对应路径。

~~~bash
export X650_ROS_PREFIX=/opt/ros/humble
export X650_ROS_OVERLAY="$ROS_WORK/install"
export X650_ROS_PYTHON=/usr/bin/python3
export X650_ARC_PLANNER="$X650_ROS_OVERLAY/lib/arc_x650_planning/arc_local"
# 只构建控制消息时改用 unset X650_ARC_PLANNER
PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH" python -c 'from ambench_harness.x650 import ros_control as r; print(r.settings())'
~~~

## 局部规划和上游 ARC 的边界

[规划客户端](../integrations/arc_x650/arc_x650/planning.py)发布 `depth`、`camera_info` 和 `query`，输入只有深度、标定、相机位姿和规划起终点。[C++ 节点](../integrations/arc_x650_planning/src/arc_local.cpp)直接使用 ARC 的 SdfMap、FrontierDetector、Astar 与 FastPlanner，输出 `path`、`frontiers` 和 `map_counts`。请求的算法若拒绝规划，保留拒绝结果。中间件故障单列并停止。

每次规划由单帧深度构造局部地图。跨帧表面体素计数单独服务于覆盖评测。局部图允许探索未知区域，腕部扫掠检查只能覆盖观测到的障碍。持续维护的全局地图、语义探索、负载和全机避碰、上游整套实机飞控及 PX4 联调仍需验证。X650 非线性 MPC 的移植边界见 [ARC 控制](X650_ARC_PORT.md)。

## 早期独立硬件接口与飞行诊断

下文保留空载飞行、原有参考桥及已知位置工件举升的诊断方法。旧的 `SimEndpoint` 是单独的接口，运行它不会自动产生上述 ROS 2 逐步控制证据。

## 机体与控制

从用户提供的 `X650_IsaacSim_URDF_Pack.zip` 原样取用两套 [URDF](../platforms/x650/urdf) 和九个 [STL](../platforms/x650/meshes)。选倾转版作为主验证机型，普通四旋翼作为对照。坐标为 FLU，单位为米、千克、弧度和秒。机身自由飞行，保留固定传感器与 TCP 坐标系。导入时检查各连杆是否存在以及总质量是否一致。

| 项目 | 倾转版 tilt | 普通版 quad |
|---|---|---|
| 整机质量 | 4.764 kg | 4.276 kg |
| 对角轴距 | 0.695 m | 0.712 m |
| 水平加速 | 四个倾转舵机偏转推力，限位约 ±45° | 机身横滚和俯仰 |
| 机械臂 | 三个平行俯仰轴 | 同左 |
| 指垫净距 | 1.4–63.4 mm | 同左 |

压缩包给出几何、质量、惯量、驱动上限和气动系数，没有 MPC 源码。[模型](../src/ambench_harness/x650/model.py)按当前臂姿重算系统质心与锁定关节惯量。[近悬停 MPC](../src/ambench_harness/x650/mpc.py)按 120 Hz 更新，在 1 秒预测时域内用 32 个区间求解有界加速度，输出质心处的机体系合力与力矩。预测时冻结当前朝向和臂姿，三关节与夹指单独用限速位置伺服。伺服增益是仿真试设值。预测模型未覆盖接触力、执行器时延、风或传感器噪声。

[分配器](../src/ambench_harness/x650/allocation.py)依照随包指南采用推力系数 5.30×10⁻⁵、反扭矩系数 0.024 m、转速上限 780 rad/s。按各桨局部 +Z 在桨毂施力，旋向只改变反扭矩符号。桨叶转速用于推力换算，未模拟高速旋转的视觉与陀螺效应。MuJoCo 与 PhysX 的伺服实现和积分方式不同，不能直接用两者的误差差值评价机型优劣。

## 运行

在项目根目录使用源码或可编辑安装。每次指定新的输出目录。以下命令只启动仿真。

```bash
# Mac 或 Linux 的独立 MuJoCo 环境
python -m pip install -e '.[x650]'
D=$(mktemp -d)
python -m ambench_harness.x650.flight --variant tilt --output "$D/mj-tilt"
python -m ambench_harness.x650.flight --variant quad --output "$D/mj-quad"

# 已配置的 Isaac Lab 3 环境，使用自带解释器及 PhysX
export PYTHONPATH=src:integrations/arc_x650
python -m ambench_harness.x650.flight --engine isaac --device cpu --variant tilt --output "$D/physx"
python -m ambench_harness.x650.flight --engine isaac --device cpu --variant tilt --stock-lift --output "$D/lift"
python -m ambench_harness.x650.flight --engine isaac --device cpu --variant tilt --stock-lift --compensate-load --output "$D/compensated"
```

空载诊断从机身高度 1.2 m 开始，悬停 1 秒后给定相对位移 (0.18, −0.08, 0.10) m、偏航 0.10 rad、臂角变化 (0.06, −0.04, −0.02) rad 和单指行程 26 mm。连续执行 6 秒。每个物理步开始时记录状态和目标，保存 `flight.csv` 和 `summary.json`。最后一个样本为 5.9917 秒。只有初始时设置机体状态。

工件举升使用与 [I1](../src/ambench_harness/unified/scene.py) 同尺寸与质量的 72 × 45 × 48 mm、80 g 自由刚体。已知初始位置和固定抓姿，机身受 MPC 控制，物体只通过物理接触运动。同步保存 `lift.csv` 中的物体、TCP 和两指轨迹。夹住时指令与实测开度本来就会不同。该检查没有相机搜索、Geometry Search、场景随机化和运送交付。

举升持续 10 秒、共 1200 个物理步。前 1 秒检查静置，1–3 秒下降，4.4–4.9 秒合爪，5.3–7.5 秒上升 180 mm，之后保持。末尾 0.5 秒要求工件离桌超过 60 mm、两指净距在 45±4 mm、两指行程差不超过 4 mm、工件接近 TCP 且相对位移变化不超过 5 mm。详细判定见 [lift.py](../src/ambench_harness/x650/lift.py)。这里通过位姿和开度判断持物状态，未测两指接触力。

仅在倾转版固定臂姿举升时可选 `--compensate-load`。使用上一步分配的合力与力矩，以及本步质心速度和角速度变化，估计垂向外力与滚转、俯仰扰动力矩。估计值经过限幅和时间常数 0.35 秒的低通滤波。控制器无需读取工件质量、实时位置或抓取标签。接触冲击、快速摆臂及变化载荷仍需另测。

## ROS 2 与 ARC

[桥接包与复现步骤](../integrations/arc_x650/README.md)采用同机回环，ROS 节点与仿真进程分别使用自己的 Python。控制器始终位于仿真端。支持两种输入模式，分别是标准 `geometry_msgs/PoseStamped` 和 [ARC PositionCommand](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/msgs/msg/PositionCommand.msg)。机体参考使用 world 坐标，机械臂与手指使用按关节名称传递的 `JointState`。用独立 ROS 域、`ROS_LOCALHOST_ONLY=1` 和仿真时钟，未连接飞控或实体设备。

在 ROS 模式下，超过 0.25 仿真秒无新有效指令就切到当前位置悬停。评估外部目标跟踪应查看 `last_tracking_error_mm` 和 `final_to_command_mm`。若已超时，`final_error_mm` 对应新的悬停目标。探针单独记录 5.9 秒附近收到的位置、关节和消息数。

[ARC 原平台](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/bringup/config/hardware.yaml)包含一个臂部偏航轴和三个俯仰轴，[低层消息](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/msgs/msg/UamCommand.msg)与 [非线性 MPC](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/tools/mpc/uam_mpc_model.py)都依赖四臂关节。因此本实现接收上层轨迹参考，未直接加载原机型的求解器。验证消息与探针只覆盖接口，ARC 完整规划、建图和视觉链路仍需联调。

## 迁移到九项任务前

先看[抓取几何核查](X650_DIAGNOSTICS.md)。[操作点换算](../src/ambench_harness/x650/targets.py)在给定机身偏航与三关节角时，从两指内侧中点求机体目标。原抓姿要求额外腕部滚转或偏航时会显式拒绝。I1 已使用腕部 RGB-D 和适配 X650 的夹爪几何，其他任务仍需逐项验证可行抓姿、碰撞、接触判据并重新生成阶段起点。新旧机型分开记录，旧的 118/120 抓取结果不能用于推断 X650 的成功率。

## 2026-12-29 服务器联调记录

Isaac Lab 3、CPU PhysX、无相机。下表每行是一个 10 秒的独立倾转版举升回合。三次都达到诊断判据。输入已知位置和姿态，未测搜索或交付能力。

| 轨迹来源 | 垂向和力矩补偿 | 末半秒最低离桌高度 | 结束时机身位置误差 |
|---|---|---:|---:|
| 仿真内脚本 | 关闭 | 143.47 mm | 21.951 mm |
| 仿真内脚本 | 开启 | 179.79 mm | 0.102 mm |
| ROS 2 原生 ARC 轨迹消息和关节目标 | 开启 | 179.79 mm | 0.105 mm |

ROS 端发送 1195 条轨迹参考。仿真端仅接受目标，独立计算控制、接触和物体运动。最后半秒内夹指净距约 44.87 mm，TCP 相对预定夹持点最大偏差约 3.21 mm。机身误差不能代替末端定位误差。单次理想反馈下的结果不能外推为真机精度。
