# X650 倾转版的 ARC 非线性 MPC 迁移范围

**建议在汇报中称为“沿用 ARC 的非线性 MPC 求解方法，为 X650 倾转版重新建模并生成专用求解器”。** 当前优化器预测机体运动和夹爪中心的运动，给出质心处的合力和力矩。机械臂、夹指、倾转舵机与旋翼仍由 X650 的控制模块驱动。完整的 ARC 飞行与机械臂联合控制器尚未迁移。

## 依据与迁移边界

对照版本固定为 [ARC 提交 0851112b](https://github.com/bayes1900/arc/commit/0851112bc62adcad6a5444eb3a22e504a44668d7)。[ARC 的四旋翼模型](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/bringup/urdf/ua_quad.urdf#L31-L150)带一个偏航和三个俯仰臂关节，四个旋翼安装位固定。[原 C++ 封装](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/include/manipulation/mpc/common.h#L131-L136)会检查机型文件指纹。直接替换 URDF 无法改变已经生成的状态维度与旋翼映射。

项目中的 [X650 倾转版 URDF](../platforms/x650/urdf/x650_standard_tilt.urdf) 与用户提供的压缩包内同名文件逐字节一致。随包指南使用“4-DOF”描述，实际可独立控制的臂关节为三个平行俯仰轴，另有一个平行夹爪开合自由度和四个旋翼倾转关节。建模以关节树为准。该压缩包提供模型和导入参数，未附 MPC 源码。

| 项目 | ARC 原始实现 | X650 当前适配 | 核验方法 |
| --- | --- | --- | --- |
| 求解流程 | [CasADi 建模与 acados 生成](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/tools/mpc/generate_uam_mpc.py#L84-L90)，[SQP_RTI、Gauss–Newton、ERK、HPIPM 部分凝聚与 QP 热启动](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/tools/mpc/uam_mpc_model.py#L408-L446) | [保留上述求解配置](../src/ambench_harness/x650/arc_ocp.py)，32 个预测区间共 0.64 s，每个 20 ms。控制周期为 1/120 s | 查生成的 JSON、动态库和求解状态。预测间隔与控制周期各自核对 |
| 状态与输入 | [欠驱动 43 维、全驱动 45 维状态](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/tools/mpc/uam_mpc_model.py#L46-L51)，[8 维输入控制四旋翼推力增量与四关节指令速率增量](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/tools/mpc/uam_mpc_model.py#L172-L229) | 13 维状态、6 维绝对力和力矩。臂姿、倾角、指间开度用于更新质量分布，不进入优化变量 | 用不同臂姿核对质心、非对角惯量与末端运动，检查悬停、转向和四元数符号 |
| 跟踪代价 | [工具与机体位姿、速度、关节、指令增量和障碍距离](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/tools/mpc/uam_mpc_model.py#L231-L335) | 保留非线性最小二乘、工具和质心位置及速度权重、跟踪项终端十倍权重。改用机体姿态与角速度、净线加速度和角加速度罚项。未加入独立工具姿态、臂关节及障碍距离代价 | 用正运动学重建夹爪中心，分别查位置和速度残差。静止悬停时净加速度罚项应为零 |
| 参考与热启动 | [欠驱动分支按上次轨迹移位](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/include/manipulation/mpc/underact.h#L161-L202) | [运行时](../src/ambench_harness/x650/arc_nmpc.py)按当前参考速度外推位置，保持参考姿态，参考角速度为零。首次以悬停初始化，后续按控制周期和预测间隔之比插值旧解 | 核对 33 个状态节点、32 个控制节点、四元数归一化与正负号连续性，每回合重置旧解 |
| 执行器与载荷 | [预测执行器响应和臂关节运动](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/tools/mpc/uam_mpc_model.py#L184-L229)，[控制层计算机械臂动态反力矩](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/include/manipulation/control/controller.h#L460-L472) | [X650 飞控](../src/ambench_harness/x650/flight.py)在求解后独立补偿垂向扰动和滚转、俯仰力矩，再做有界分配与关节伺服。未移植 ARC 的执行器滞后、臂动态反力和扰动估计器 | 比较补偿前后指令与分配结果，检查推力、倾角和角速度饱和。另用实际关节反馈核对跟踪 |

## 求解器接口与参数来源

- 状态按世界系质心位置、世界系速度、机体到世界的单位四元数 `xyzw`、机体系角速度排列。ARC 的[四元数函数](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/tools/mpc/urdf_model.py#L206-L223)使用 `wxyz`。两套数组不可直接互传。
- 每节点 26 个参数依次为总质量、行优先的 3×3 锁定惯量、13 维参考状态和质心到夹爪中心的机体系偏移。[机体模型](../src/ambench_harness/x650/model.py)每周期按实测构型重算。预测期内构型固定，末端速度包含机体转动引起的速度，忽略臂相对运动。载荷补偿独立执行，求解器不读取物体真值。
- 当前优化器允许横向各轴 ±15 N、垂向 0–66 N，滚转、俯仰、偏航力矩分别为 ±3、±4、±1.8 N·m。这些是仿真控制设计值。物理分配另依据 URDF 的倾角 ±0.7854 rad、角速度上限 6 rad/s，以及随包导入指南第 3.1 节的推力系数、反扭矩系数和转速上限。详见[分配器](../src/ambench_harness/x650/allocation.py)。

## 编译与接口选择

[ARC 的 CMake 构建](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/CMakeLists.txt#L147-L185)为生成的 C 代码指定 `-O3` 并链接 acados、HPIPM 和 BLASFEO。X650 调用本机 acados 模板完成编译。比较速度时需检查实际编译选项和库版本。

从完整仓库根目录执行。先配置 Python 项目依赖、CasADi、与本机 acados 库匹配的 `acados_template`、模板渲染器和 C 编译器，`ACADOS_SOURCE_DIR` 指向已构建的 acados 根目录。以下为 Linux Bash 命令。Mac 本机测试将 `LD_LIBRARY_PATH` 换成 `DYLD_LIBRARY_PATH`，在本机重新编译。后续命令沿用同一终端环境。

```bash
export PYTHONPATH="$PWD/src:$PWD/integrations/arc_x650:$PWD/benchmarks/ambench/source/ambench_learn:$PWD/benchmarks/ambench/source/ambench:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
BUILD="$(mktemp -d)/x650"
python -m ambench_harness.x650.arc_ocp --output "$BUILD"
python -m ambench_harness.x650.arc_native --build "$BUILD"
export X650_ARC_BUILD="$BUILD"
python -m pytest -q -rs tests/test_x650_arc_ocp.py tests/test_x650_arc_nmpc.py \
  tests/test_x650_arc_native.py tests/test_x650_control_replay.py \
  tests/test_x650_model.py tests/test_x650_allocation.py
```

第一步生成 `x650_arc.json`、`c_generated_code/` 和求解器动态库。第二步用 [arc_native.c](../src/ambench_harness/x650/arc_native.c) 生成 `libx650_step.so`，Mac 上为 `libx650_step.dylib`。保持目录完整。`X650_ARC_BUILD` 供测试发现已编译库，运行器仍需显式传参。

| [飞行](../src/ambench_harness/x650/flight.py)、[单项](../src/ambench_harness/x650/l1.py)或[三项批测](../scripts/x650_l1_calibration.py)参数 | 控制与数据接口 | L1 批测 `solver_interface` |
| --- | --- | --- |
| 不指定求解器 | 线性 MPC | `linear` |
| `--arc-solver "$BUILD"` | Python 传参、准备热启动并调用 acados | `python` |
| `--arc-solver "$BUILD" --arc-native` | 复用正运动学计算，C 接口传参、准备热启动并调用同一 acados 求解器 | `native` |

非线性求解限倾转版。`--arc-native` 单独使用会报错，缺少 C 接口时不会自动编译或降级。ROS 2 指令传输与求解器选型相互独立。参见 [K1 闭环控制对照](X650_K1_NMPC.md)及[三项统一版本的运行与复验命令](X650_I1.md)。

## 校验与计时

[方程测试](../tests/test_x650_arc_ocp.py)用独立的旋转计算检查四元数微分、力的坐标变换、角动量项和夹爪中心速度。[机体测试](../tests/test_x650_model.py)与[分配测试](../tests/test_x650_allocation.py)检查 URDF 和各桨的合力矩重建。缺少依赖时应区分跳过和通过。求解状态为零只代表该次求解器调用正常结束，任务完成仍由物理轨迹判定。

L1 的 `nmpc.csv` 记录 `solve()` 耗时，含动作前的稳定阶段。与 [ARC 内部计时](https://github.com/bayes1900/arc/blob/0851112bc62adcad6a5444eb3a22e504a44668d7/arc/include/manipulation/mpc/common.h#L550-L595)一样，传参、预热轨迹准备和解的读取在计时区外。打开分段计时后，`timing.csv` 只覆盖动作循环。比较两套控制器时，应对齐动作区间、参考轨迹、控制频率及录像设置，分别报告求解、完整控制和物理整步的耗时与跟踪误差。两者的优化问题不同，无法由此单独推断求解库的加速比。

### 服务器同输入回放

归档 `i1/control-replay-106-v3/comparison.json` 的输入来自 `i1/k1-evidence-v2/K1-106`，观测策略为 `depth_evidence_v2`。[回放程序](../src/ambench_harness/x650/control_replay.py)把同一条实测状态与参考指令序列逐步送给四条控制路径，每步轮换执行顺序。排除前 120 步预热，统计 5,040 个动作步。这里没有重新推进仿真，也没有新增抓取样本。

| 路径 | 控制均值 / ms | 控制 P99 / ms | acados 求解均值 / ms | 控制超过 8.33 ms 的步数 |
| --- | ---: | ---: | ---: | ---: |
| 线性 MPC | 1.292 | 1.395 | 不适用 | 1 |
| 非线性，Python 接口 | 2.155 | 2.369 | 0.613 | 1 |
| 非线性，Python 接口复用正运动学 | 1.924 | 2.107 | 0.617 | 0 |
| 非线性，C 接口复用正运动学 | 1.683 | 1.871 | 0.614 | 1 |

三条非线性路径的原始合力、力矩、旋翼推力、倾角、臂关节和夹指指令最大绝对差均为 0。相较原 Python 路径，复用正运动学并采用 C 接口后完整控制均值降低 21.9%，acados 求解均值变化不足 0.001 ms。节省主要来自求解之外的计算。该单条记录不含物理、渲染与通信耗时，不能证明真机实时性。

以下命令可在完成 [K1 闭环对照](X650_K1_NMPC.md)后对新记录做同样的回放。`D` 指向该次闭环对照的父目录。输入须为使用 `--timing` 生成、保留 `control_inputs.npz` 的实际执行回合。若使用其他回合，计时和样本数可能变化。回放程序自动加载所有接口。

```bash
python -m ambench_harness.x650.control_replay "$D/arc/K1-106" \
  --arc-solver "$BUILD" --output "$D/replay-106"
```

## 优先增强建议

**先让优化器考虑当前倾角下可实现的力。** 以四个倾转轴均从零开始为例，按现有分配器限速，单个控制周期最多改变 0.05 rad。各桨推力非负，因此合力满足 `水平合力 ≤ 垂向合力 × tan(0.05)`。按空载质量 4.764 kg 和悬停垂向力 46.735 N 计算，单步水平合力的理论上界约 2.34 N，明显低于优化器允许的单轴 15 N。该上界只针对给定起点和垂向力，力矩要求还可能进一步缩小可实现范围。

L1 非线性控制的 `allocation.csv` 依次记录优化器请求 `raw`、补偿后请求 `corrected` 和分配器预计合力矩 `allocated`。先用后两者的差值定位分配误差，再对齐实测倾角。分配器预计值仍需与仿真反馈核对。

建议用已有桨毂位置、推力方向、倾角限幅、角速度及推力上限，对**补偿后的请求**加入首个控制周期的可达约束。核验分配误差、饱和比例、末端跟踪和求解耗时。电机和舵机时间常数、机械臂瞬态反力模型应在获得辨识数据后再引入。
