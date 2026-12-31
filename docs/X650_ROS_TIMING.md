# I1 原生 ARC 与 ROS 2 同步计时对照

本页是单独的飞控校准。校准用台架和试件不参与高位灯具任务的统计，时延和回放也不计入整程成绩。

[独立脚本](../scripts/x650_ros_timing.py)用 I1 金属毛坯搬运，比较仿真内直接执行和 ROS 2 逐步同步执行。控制器固定为 X650 倾转版、原生 acados SQP-RTI、32 个 20 毫秒预测区间、32 段 HPIPM、fast 控制路径。协议为 独立控制协议。此前[两种子计时](X650_DIAGNOSTICS.md)使用线性 MPC，另行保留。

## 服务器准备

在 Linux 的完整 X650 仓库快照中，保留 `src/`、`platforms/`、`scripts/x650_ros_probe.py` 和 `integrations/arc_x650/arc_x650/`。在这些文件已齐备时只需增加 `scripts/x650_ros_timing.py`。无需安装新的 ROS 包。仿真使用已能运行 [X650 L1](X650_DIAGNOSTICS.md) 与[原生 ARC](X650_ARC_PORT.md) 的解释器、资产目录、Python 模块、动态库及求解器构建目录。

ROS 端使用单独的系统 Python、Humble 和已生成的 `arcmsgs.msg.PositionCommand`。按[桥接说明](../integrations/arc_x650/README.md)准备当前机器对应的 ROS 工作空间。`ROS_ENV` 指向用户指定的可信 Bash 环境脚本，只负责加载 ROS 和消息的路径，例如以下两行。脚本会在每个 ROS 子进程中分别加载该文件。它不继承仿真虚拟环境的 `PYTHONPATH` 或 `LD_LIBRARY_PATH`。如使用自定义安装，请在该文件中显式导出所需变量。

```bash
source /opt/ros/humble/setup.bash
source "$HOME/x650_bridge_ws/install/setup.bash"
```

在同一主机选择两个未使用的连续 ROS 域，以下示例采用 93、94。桥接器和探针设置 `ROS_LOCALHOST_ONLY=1`，只使用本地 ROS 域。UDP 固定为 `127.0.0.1:46500` 和 `127.0.0.1:46501`。程序在首个回合前和每次 ROS 启动前尝试同时绑定两个端口，随后释放，不发送探测包。任一端口已被占用时不会接入原有桥接器。端口检查不代表 ROS 域内没有其他节点。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/x650_ros_timing.py run \
  --kit-root "$KIT" --arc-solver "$SOLVER32" \
  --ros-env "$ROS_ENV" --ros-python /usr/bin/python3 \
  --domain-id 93 --output "$NEW"
python scripts/x650_ros_timing.py verify --input "$NEW"
```

`SOLVER32` 直接指向含 `x650_arc.json`、原生适配器和 `c_generated_code/` 的本机 32 段构建目录。`KIT` 用于串行复用 Kit 缓存。`NEW` 是尚不存在的新目录。默认依次运行 101 直连、101 ROS、104 ROS、104 直连。用 `--seed 101` 可先单独检查一对，再用另一个目录运行完整计划。两种子均为已有开发样本，不能外推到所有任务或未见种子。

两个模式均调用 `ambench_harness.x650.l1`，保持 CPU PhysX、腕部策略 反馈策略、`--arc-native --fast-control --no-active-view --slew-reference --compensation-limit-n 6 --timing`，不录视频。只有同步路径启用 `--ros`。每个回合重新启动仿真进程。同步路径依次启动桥、探针和仿真，三个子进程仅在该回合内并发。每个 ROS 节点的启动等待上限为 45 秒，单回合外部监督上限默认 1,800 秒，可用 `--timeout` 调整。仿真内部仍保持每步 5 秒同步超时。失败或中断时只向本次启动且仍在运行的子进程发送终止信号。不自动重试，不清理既有服务。

## 数据流和验收口径

1. 仿真端根据实测腕图、实例掩码和几何搜索生成本回合参考。直连时直接把参考输入控制器。同步时把参考写入 `ros_plan.csv`。探针收到当前里程计后按时间发布 ARC 位置命令及三臂关节、双指目标。桥只在两类命令与当前里程计时间匹配后发送完整参考。仿真等待期间物理时钟暂停，同一步可能重复上报里程计。
2. 每次必须有 120 个稳定步和 5,040 个动作步。`check_l1.check_episode` 从原始观测、阶段和轨迹重算抓取与交付，检查控制条件和 5,160 次正常求解。另核实原生求解器、fast、固定抓前视角、无视频和场景层摘要。执行完整动作但交付失败会记录实际结果。抓前拒绝没有完整的 5,040 步通信证据，不能作为完成的计时对照。
3. 同步回合必须保留 `ros_plan.csv`、`ros_received.csv` 与探针终态。按 120 Hz 核对 5,040 行时间戳，允许绝对差至 `1e-8` 秒。序号须为非负、严格递增整数，可因同一时刻重发出现间隔。计划与接收值差不超过 `1e-9`，收到的参考与 `control_inputs.npz` 对应位置、速度、偏航、臂关节、单指目标完全相同。探针需报告 `unique_ticks=5040` 和 `last_t=42.0`。终态只回传状态，不新增指令。重发次数按 `sent − 5040` 单独计数。
4. 同一配对的任务配置及场景必须相同。逐项报告抓姿、稳定记录、飞行日志、目标日志和分配日志的字节一致性，比较反馈与参考输入、指令、机体、工件、夹指和末端轨迹。仅当完整 38 维控制输入逐位相同时，额外要求对应分配与推力差不超过原数值护栏 `1e-7`。若反馈或物理判定已分叉，保留真实差异，不能把全部计时差归因于传输。

## 输出和复核

`plan.json` 记录调度、求解器与源码摘要以及运行路径。每个 `I1-<种子>/` 下的 `direct/` 和 `ros/` 为独立原始仿真回合。同级保留两份 `*.process.json`、仿真日志、`bridge.log` 和 `probe.log`。离线复核需要完整报告目录，尤其要保留原始 CSV、NPZ、JSON、场景 USDA、进程记录及日志。`verify` 只重算既有记录并比对 `comparison.json`，不启动 ROS、Kit 或 acados，不执行归档中保存的任何命令。文件摘要用于一致性检查，无法替代来源认证。

- `episodes` 给出各回合的阶段、成功、I1 持物复核、求解记录、实际接收数和探针统计。`pairs` 给出同种子的指令及轨迹最大偏差和整步均值差。`modes` 合并相应模式下实际动作步，报告均值、P50、P95、P99 和超过 8.33 毫秒的次数。
- `control` 包含求解准备、`mpc_wrench`、补偿、分配与臂爪指令。`solve` 是 `mpc_wrench` 的子计时。`ros_exchange` 包含本机 UDP、ROS 消息、配对、轮询和参考比较，不能解释为纯网络延迟。`tick` 还计入物理步、状态采集及记录。`other` 为整步减控制、物理步和同步交换。首次生成场景、稳定、取图、参考生成及文件落盘均不在动作时间内。
- 两侧仍由仿真端计算视觉、轨迹、飞行控制和推力分配。实验验证逐步参考传输，不提供异步飞控、真实机载链路或实时性证据。旧线性 I1-101、104 的本地离线复核各有 5,040 个有效参考，计划与接收数值和时间戳最大差均为零。新版原生 ARC 的结果须以服务器独立运行目录为准。

```bash
python -m pytest -q -rs tests/test_x650_ros_timing.py tests/test_x650_ros_delivery.py integrations/arc_x650/test/test_i1_bridge.py
```
