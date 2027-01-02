# X650 原生非线性控制的同输入加速实验

本页是单独的飞控校准。校准用台架和试件不参与高位灯具任务的统计，时延和回放也不计入整程成绩。

> 此处为 Mac 先导测试。后续 X650 九项批测显式启用 fast。Linux 服务器的四路与三路交错回放见 [控制计算对照](X650_COMPACT.md)。

**在 Mac 上回放 K1 的同一条控制记录，完整控制计算的中位耗时从 0.566 ms 降至 0.474 ms，减少 16.2%。** 五轮比较中，原生基线与实验后端的全部 33 个输出分量逐位一致。两者的 acados 求解中位耗时均为 0.280 ms。收益主要来自求解前后的 Python 计算。

[可选后端](../src/ambench_harness/x650/fast_control.py)已接入本地飞行和 L1 入口，默认关闭。另有[离线回放](../src/ambench_harness/x650/fast_replay.py)。以下结果来自 Mac。没有新增 Isaac Lab 抓取样本，也没有测量服务器整步、ROS 通信、成像或物理仿真提速。

## 方法

使用服务器存档 固定的 K1 控制输入归档。该回合的观测策略为 深度观测校准，使用 X650 倾转版、6 N 垂向补偿限幅、按上一指令限制夹指速度。先用 `check_episode` 重算记录，再用 `validate_trace` 对照原始飞行与物体轨迹。输入文件 SHA-256 为 `61ba37e443fe2ea5adaf4dea95c79bdc1cf1fee797b48e76ce7c88a9016666c3`。

每轮分别为两个后端开启独立求解器实例，按同一顺序处理每个实测状态和参考指令。在每一步交替两者的先后次序，下一轮反转起始顺序。保留原有 120 Hz 控制周期、32 个预测区间、每区间 20 ms、SQP-RTI 步骤、热启动、参数、约束和容差。每步都实际调用求解器。

1. 原生基线为 `FlightControl` 搭配现有 `arc_native`，已经共享正运动学结果。历史上从 Python 调用改成 C 接口的收益单独记录，不能和本轮百分比相加。
2. 实验后端 `FastFlightControl` 继承同一个 `FlightControl.step`。四个倾转关节和三个臂关节一起转成旋转矩阵，再按 URDF 原顺序逐链相乘。机身和目标姿态一起检查、转换为四元数。没有复用上一帧的构型。
3. 分配器将两个基底合成一组列，用同一叉积公式计算力矩。仍使用 `np.linalg.lstsq`，若推力越界则调用原分配器的有界 BVLS 分支。预测合力矩矩阵保持与原路径相同的内存顺序，避免舍入差异进入下一步载荷补偿。原补偿器、手臂和夹指伺服逻辑保持一致。

## 本机时延与等价性

环境为 macOS arm64、Python 3.12.12、NumPy 2.6.0、SciPy 1.18.1、acados 0.6.2，设置 `OPENBLAS_NUM_THREADS=1` 与 `OMP_NUM_THREADS=1`。以下统计汇总每个后端五轮共 25,200 个动作步。每轮开头 120 个稳定步参与状态演进和数值比较，排除在时间统计之外。重复回放只用来检查时延稳定性。

| 每步墙钟耗时，ms | 原生 P50 | P95 | P99 | 实验 P50 | P95 | P99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 完整控制计算 | 0.566 | 0.605 | 0.687 | 0.474 | 0.506 | 0.573 |
| MPC 合力与力矩计算 | 0.362 | 0.386 | 0.431 | 0.331 | 0.352 | 0.393 |
| 其中 acados 求解 | 0.280 | 0.298 | 0.329 | 0.280 | 0.297 | 0.327 |
| 旋翼和倾角分配 | 0.069 | 0.076 | 0.091 | 0.043 | 0.049 | 0.059 |
| 其余控制计算 | 0.136 | 0.148 | 0.174 | 0.100 | 0.110 | 0.130 |

完整控制计时从取得状态数组后开始，止于下发动作前，包含正运动学、质心与惯量、MPC、载荷补偿、分配、关节指令与控制器内部记录。`other` 是逐步扣除 MPC 和分配后的余项。求解包含在 MPC 内，各分位数不能相加。完整控制均值由 0.564 降至 0.470 ms，降低 16.7%。五轮各自的中位耗时降幅为 16.1%–16.3%。超过 1/120 秒的控制步数原生 1 次、实验 0 次。单机短回放不足以证明最坏时延或硬实时能力。

含稳定步在内，每个后端共比较 25,800 步。每步逐项比较四个旋翼推力、四个倾角、三个臂关节指令、一个夹指指令、原始及补偿后及分配器预测的三组合力力矩、三个补偿估计量，最大绝对差均为 0。两边的求解状态均为 0。该结论限于本次记录、库版本和平台。不同 BLAS、处理器或其他轨迹需要重新核对。

## 独立的四路回放

使用同一份 K1-106 输入另做三轮。按 `linear`、`python`、`native`、`fast` 顺序每步循环轮换先后，每轮起始顺序也前移一位。各路分别统计 15,120 个动作步。线性 MPC 的预测模型不同，只比较耗时。三条 ARC 路径两两比较，每对含稳定步共 15,480 步，每步 33 个输出分量逐位一致。

| 完整控制计算，ms | 均值 | P50 | P95 | P99 | 超过 1/120 秒的步数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 线性 MPC | 0.365 | 0.356 | 0.394 | 0.486 | 0 |
| ARC Python | 0.718 | 0.706 | 0.822 | 0.981 | 0 |
| ARC 原生 C 接口 | 0.580 | 0.571 | 0.653 | 0.770 | 1 |
| ARC 原生 C 接口加批量计算 | 0.484 | 0.480 | 0.559 | 0.671 | 0 |

四路回放中，快速控制的平均耗时比 ARC Python 降低 32.5%，比原生接口降低 16.5%，仍比线性 MPC 高 32.9%。这是同一条轨迹的重复计时，不据此比较控制精度或任务成功率。四路和双路实验分别统计。

## 本地复验

使用[原生构建步骤](X650_ARC_PORT.md)中已经准备好的 `BUILD` 和 Python 环境。`EPISODE` 指向保留 `result.json`、腕图、`states.csv`、`flight.csv`、`control_inputs.npz` 等文件的完整单回合目录。下面只读取已有动态库，输出目录必须是新的。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export X650_ARC_BUILD="$BUILD"
python -m pytest -q -rs tests/test_x650_fast.py tests/test_x650_check_l1.py tests/test_x650_l1_calibration.py
OUT="$(mktemp -d)"
python -m ambench_harness.x650.fast_replay "$EPISODE" --arc-solver "$BUILD" \
  --repeats 5 --output "$OUT/paired"
python -m ambench_harness.x650.fast_replay "$EPISODE" --arc-solver "$BUILD" \
  --four-way --repeats 3 --output "$OUT/four"
```

各目录的 `comparison.json` 保存各分量最大误差、逐位一致标记、合并统计和分轮统计。`arc_pairs` 逐对列出非线性控制的偏差，`linear_role` 标明线性路径仅计时。`timings.csv` 逐帧记录各路径的纳秒数、回放轮次、步号及先执行的后端。四路模式中 `first_backend_index` 对应 `backend_order` 的零起始下标，线性路径没有 acados 求解列。输出非有限、求解失败、记录不一致或绝对偏差超过原控制回放的 `1e-7` 保护界限时会终止。应另外检查 `bitwise_equal`，通过保护界限不等同于逐位一致。

## 可选执行入口

[飞行](../src/ambench_harness/x650/flight.py)、[L1 单项](../src/ambench_harness/x650/l1.py)和[三项串行批测](../scripts/diagnostics/x650_l1_calibration.py)仅在 `--arc-solver "$BUILD" --arc-native` 与 `--fast-control` 同时指定时启用批量计算。省略 `--fast-control` 保留原控制路径。批测的 `--observation-policy surface` 仍为默认值，`反馈策略` 是独立视觉实验。比较速度时应固定观测策略。

```bash
python -m ambench_harness.x650.flight --engine mujoco --variant tilt --seconds 6 \
  --arc-solver "$BUILD" --arc-native --output "$OUT/hover-ref"
python -m ambench_harness.x650.flight --engine mujoco --variant tilt --seconds 6 \
  --arc-solver "$BUILD" --arc-native --fast-control --output "$OUT/hover-fast"
cmp "$OUT/hover-ref/flight.csv" "$OUT/hover-fast/flight.csv"
```

Mac MuJoCo 无物体闭环测试的两份 720 步轨迹逐字节一致，末端机身位置误差均为 2.742 mm，求解失败数均为 0。该检查仅验证空场悬停和阶跃响应。

在具备 [Isaac Lab 和完整场景资产](X650_DIAGNOSTICS.md)的环境中可按下列命令运行。此处给出调用方法，尚未据此报告服务器成绩。

```bash
python -m ambench_harness.x650.l1 --job K1 --seed 106 --timing --observation-policy surface \
  --arc-solver "$BUILD" --arc-native --fast-control --output "$OUT/k1-fast"
python scripts/diagnostics/x650_l1_calibration.py --seed 201 202 203 --observation-policy surface \
  --arc-solver "$BUILD" --arc-native --fast-control --video-first --output "$OUT/l1-fast"
```

飞行 `summary.json`、L1 单回合 `result.json` 和批测 `summary.json` 各任务条目都会记录布尔字段 `fast_control`。旧记录缺此字段时按关闭处理。[单批复核](../src/ambench_harness/x650/check_l1.py)拒绝混用开关和在非原生路径上标为开启。[测试](../tests/test_x650_fast.py)另覆盖关节扰动、推力越界、倾角饱和、无效旋转、求解异常及热启动输入。跨批对照还需核对两侧配置，后续应在同种子闭环下比较执行轨迹、阶段得分和包含物理仿真的整步耗时。
