# X650 仿真与 ROS 2 Humble

统一评测默认使用 [lockstep.py](arc_x650/lockstep.py) 传递控制请求和执行量。[planning.py](arc_x650/planning.py) 连接 [ARC 局部规划节点](../arc_x650_planning)。话题、构建命令、环境隔离和证据格式见[控制回路说明](../../docs/X650_ROS.md)。

## 独立参考桥

下文的参考桥用于两个进程之间传递状态和参考轨迹。ROS 端使用 Humble 的 Python 环境。仿真端通过 `SimEndpoint` 通信，可单独使用 MuJoCo 或 Isaac Lab 的 Python 环境。飞行控制、机械臂控制和推力分配由本仓库的 X650 模块执行。

## 与 ARC 的兼容范围

按 [ARC 0851112b](https://github.com/bayes1900/arc/tree/0851112b) 的 [PositionCommand.msg](https://github.com/bayes1900/arc/blob/0851112b/msgs/msg/PositionCommand.msg) 和 [trajserver.h](https://github.com/bayes1900/arc/blob/0851112b/sim/include/trajserver.h) 对接单机的轨迹参考及里程计。使用 ARC 轨迹发布端时，将其 `odometry` 和 `position_cmd` 分别映射到 `/x650/odom_world` 和 `/x650/position_cmd`，并使用同一仿真时钟。

ARC 的 `UamCommand.arm_joint` 固定为四个关节，X650 有三个臂关节和两个对称夹指。桥接器不接入该低层命令、ARC 原机型的控制器或 PX4。图像、点云、TF 和完整规划栈也不在此接口内。下文探针验证单机飞行、关节指令和 I1 轨迹执行。

| 默认话题 | 桥接器方向 | 消息与约定 |
| --- | --- | --- |
| `/x650/odom_world` | 发布 | `nav_msgs/msg/Odometry`，位姿从 `world` 到 `base_link`。沿用 ARC 的世界系线速度和机体系 FLU 角速度，消费端需注意这两者的坐标系不同 |
| `/x650/joint_states` | 发布 | `sensor_msgs/msg/JointState`，`quad` 为三臂关节和两夹指，`tilt` 另含 `tilt_0_joint` 到 `tilt_3_joint`。未提供速度时 `velocity` 为空 |
| `/clock` | 可选发布 | `rosgraph_msgs/msg/Clock`，默认关闭。同一个 ROS 域仅启用一个时钟源 |
| `/x650/position_cmd` | 订阅，`input_mode:=arc` | `arcmsgs/msg/PositionCommand`，`frame_id=world`。仅 READY (1) 和 COMPLETED (3) 有效，其余状态清除参考 |
| `/x650/goal_pose` | 订阅，`input_mode:=pose` | `geometry_msgs/msg/PoseStamped`，`frame_id=world`。仅接受位置和纯偏航的单位四元数，速度参考为零 |
| `/x650/joint_targets` | 订阅 | `sensor_msgs/msg/JointState`，以名称匹配 `position`，随下一条有效飞行参考发送 |

关节目标需恰好包含 `arm_j1_joint` 到 `arm_j3_joint`（弧度）及 `gripper_left_joint`、`gripper_right_joint`。两指行程必须相同，范围为每指 0–0.031 m。倾转角由本地分配器控制。

桥传递 ARC 的位置、速度、加速度、偏航和偏航角速度。当前 `flight.py` 只使用位置、速度和偏航。增益和轨迹编号不参与控制。所有命令均需使用仿真时间，可直接复制最新里程计的 `header` 并持续更新。未来时间戳和超过 0.25 仿真秒的旧命令会被丢弃。飞行参考中止或超时后，`poll_reference` 返回 `None`，飞行诊断程序在当前位置制动悬停。每次仿真重置需新建 `SimEndpoint`。

## 三个终端运行一次闭环检查

以下命令均从本仓库根目录开始。前两个终端使用 ROS 2 Humble、系统 Python 和同一空闲的 ROS 域。将 `ARC_SOURCE` 改为本地 ARC 源码目录。仅构建消息包和桥接器即可。

**终端一** 启动桥接器。

```bash
source /opt/ros/humble/setup.bash
export ARC_SOURCE=/path/to/arc
export ROS_DOMAIN_ID=91 ROS_LOCALHOST_ONLY=1
ROOT="$PWD"
mkdir -p "$HOME/x650_bridge_ws"
cd "$HOME/x650_bridge_ws"
colcon build --base-paths "$ARC_SOURCE/msgs" "$ROOT/integrations/arc_x650" \
  --packages-select arcmsgs arc_x650 --symlink-install \
  --cmake-args -DPython3_EXECUTABLE="$(command -v python3)"
source install/setup.bash
ros2 launch arc_x650 bridge.launch.py variant:=tilt input_mode:=arc publish_clock:=true
```

**终端二** 启动探针，等待仿真。若仿真启动时间较长，可增大超时秒数。

```bash
source /opt/ros/humble/setup.bash
source "$HOME/x650_bridge_ws/install/setup.bash"
export ROS_DOMAIN_ID=91 ROS_LOCALHOST_ONLY=1
python3 scripts/x650_ros_probe.py --arc --timeout 120
```

**终端三** 使用已安装项目仿真依赖的解释器。选择新的输出目录。

```bash
PYTHONPATH=src:integrations/arc_x650 python -m ambench_harness.x650.flight \
  --engine mujoco --variant tilt --ros --seconds 6 --output "$(mktemp -d)/flight"
```

探针在第 1 仿真秒开始发送机体目标 `(0.18, -0.08, 1.30) m`、偏航 `0.10 rad` 和关节目标。第 5.9 秒检查时间单调、状态回传、位置误差小于 3 cm、三关节最大误差小于 0.015 rad、两指各自行程与 26 mm 的误差小于 2 mm。仿真端输出 `summary.json` 和 `flight.csv`。其中 `ros_reference_ticks` 是控制循环使用有效参考的步数，不能直接当作收到的消息条数。MuJoCo 结果用于独立诊断，Isaac Lab 需在对应环境中另行运行并记录。

没有编译 `arcmsgs` 时，可在已加载 Humble 的终端一从本仓库根目录直接运行下面命令。终端二仅加载 Humble，保持相同 ROS 域，去掉探针的 `--arc`。

```bash
export ROS_DOMAIN_ID=91 ROS_LOCALHOST_ONLY=1
PYTHONPATH=integrations/arc_x650 python3 -m arc_x650.bridge \
  --ros-args -r __ns:=/x650 -p variant:=tilt -p input_mode:=pose -p publish_clock:=true
```

两端需在同一主机并共用回环网络。默认通过 `127.0.0.1` 的 UDP 46500 传状态、46501 传参考。示例飞行程序使用固定端口，串行执行。更换机型或模式时先结束上一组探针、桥接和仿真进程，等桥接器输出与当前机型和话题匹配的启动日志，再启动仿真。仅看到 `summary.json` 不能判断通信成功。遇到 `failure.txt`、探针失败或 `ros_reference_ticks=0` 均视为无效测试，保留日志并另建目录重测。

## 用 ARC 消息驱动工件举升

先按 [X650 说明](../../docs/X650_ROS.md)生成无 ROS 的倾转版 `--stock-lift` 轨迹。启动相同的桥接器。终端二将 `/path/to/lift` 换为该次举升的实际输出目录。

```bash
python3 scripts/x650_ros_probe.py --arc --timeout 600 --lift-plan /path/to/lift/flight.csv
```

终端三启动新的 Isaac Lab 场景。

```bash
PYTHONPATH=src:integrations/arc_x650 python -m ambench_harness.x650.flight \
  --engine isaac --device cpu --variant tilt --ros --stock-lift --compensate-load \
  --output "$(mktemp -d)/arc-lift"
```

探针根据新回合的时间戳选择原文件中以 `ref_` 开头的目标列，按帧发送飞行和关节目标。仿真端禁用内置轨迹，不复制实测机体或物体状态。最终以新回合 `summary.json` 中的 `lift_passed` 和 `lift.csv` 检查工件运动。探针只验证通信和目标跟踪，无法独立判断工件是否被举起。

## 同步执行 I1 视觉抓取和交付

使用上文三个终端的 Python 环境，在独立 ROS 域内启动全新的桥和探针，每次只跑一个种子。以下两个 ROS 终端均需加载 Humble 和已编译的原生 `arcmsgs`，工作目录为仓库根目录。示例路径 `/tmp/x650-i1-run` 必须尚未创建。终端二和三需指向相同的输出目录。

终端一启动同步模式。

```bash
export ROS_DOMAIN_ID=93 ROS_LOCALHOST_ONLY=1
PYTHONPATH=integrations/arc_x650 python3 -m arc_x650.bridge --ros-args \
  -r __ns:=/x650 -p variant:=tilt -p input_mode:=arc \
  -p require_synced_joints:=true -p publish_clock:=true
```

终端二等待首条里程计，再读取当前回合生成的参考轨迹。

```bash
export ROS_DOMAIN_ID=93 ROS_LOCALHOST_ONLY=1
python3 scripts/x650_ros_probe.py --timeout 1800 --arc --i1-plan /tmp/x650-i1-run/ros_plan.csv
```

终端三按 [I1 的 Python 环境](../../docs/X650_I1.md)启动仿真和离线复核。

```bash
export PYTHONPATH="src:integrations/arc_x650:benchmarks/ambench/source/ambench_learn:benchmarks/ambench/source/ambench:${PYTHONPATH:-}"
python -m ambench_harness.x650.l1 --job I1 --ros --seed 101 --video --output /tmp/x650-i1-run
python -m ambench_harness.x650.check_l1 /tmp/x650-i1-run --video --seed 101
```

检查探针 `unique_ticks=5040`、终态 `last_t=42.0` 和复核结果 `ros_reference_ticks=5040`。同步模式下仿真等待每步的飞行和关节目标，使用同一时间戳重发里程计不会推进仿真。超过 5 秒未收到匹配指令会终止该次诊断，不会改用内置指令。`ros_received.csv` 包含实际收到的位置、速度、偏航、臂和单指目标、序号和时间戳。终态只发送反馈。若相机未产生可行抓姿，仿真写入 `no_grasp`，没有 ROS 轨迹，此时应停止待命探针。每个回合后结束该次桥接器。

## 测试

```bash
ARC_SOURCE=/path/to/arc python3 -m pytest -q -rs integrations/arc_x650/test
```

未指定 `ARC_SOURCE` 时跳过源码字段核对。未加载 `arcmsgs` 时跳过生成消息测试。禁止本地端口绑定时跳过真实 UDP 测试。单元测试不能代替上述 ROS 闭环检查。
