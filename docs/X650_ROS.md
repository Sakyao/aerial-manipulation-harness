# X650、MPC 与 ARC 的仿真接入

本页记录三项基础验证，包括空载飞行、ROS 2 指令与状态回传、已知位置工件举升。完整工作台上的视觉抓取、连续交付、基准 阶段判分和 ROS 同步执行另见 [X650 工业 I1](X650_DIAGNOSTICS.md)。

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
