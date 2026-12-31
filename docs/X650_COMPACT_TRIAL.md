# X650 三项 L1 控制器闭环对照

本页是单独的飞控校准。校准用台架和试件不参与高位灯具任务的统计，时延和回放也不计入整程成绩。

[独立入口](../src/ambench_harness/x650/compact_trial.py)用 K1 岛台搬罐、A1 分拣台搬果和 I1 毛坯搬运检验两件事。第一，在相同的实测状态与参考命令下，compact 与 fast 是否给出逐位一致的控制输出。第二，分别接入物理仿真后，抓取、交付和每步耗时如何变化。协议名为 独立控制协议，独立于九任务主组、掩码对照及[旧输入交错回放](X650_COMPACT.md)。

## 运行与复核

在已能运行 [X650 原生 ARC](X650_ARC_PORT.md) 和 [任务协议](X650_BENCHMARK.md) 的服务器环境中，从仓库根目录运行。`BUILD` 指向已有的原生求解器目录。父进程与子进程使用同一 Python 及动态库环境。输出须为新目录，Kit 缓存仅供本批串行复用。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D="$(mktemp -d)"
python -m ambench_harness.x650.compact_trial run \
  --jobs K1 A1 I1 --seed 601 602 603 --kit-root "$D/kit" \
  --arc-solver "$BUILD" --output "$D/trial"
python -m ambench_harness.x650.compact_trial verify --input "$D/trial"
```

默认 3 项 × 3 个种子 × 2 条路径，共 18 次独立物理启动。可在 `run` 后加 `--include-linear`，使用独立新目录执行 27 次，线性 MPC 只作另一套模型的闭环参考。每个任务和种子内按轮换顺序运行各控制器。若只需预检可使用 `--jobs K1 --seed 601`。物理拒绝或任务失败照常留档。子进程异常或证据不合格会保留日志，继续余下启动，汇总时在 `issues` 单列并以非零状态退出。没有自动重试和覆盖。默认不录像，避免编码干扰计时。

`verify` 可在 Mac 的 X650 离线环境中读取**完整目录**，包括每个进程记录和发生分叉时生成的交叉回放文件。它按原始腕图、阶段轨迹、动作输入、命令输出和时钟重新核对 `comparison.json`，不加载服务器的动态库、不重跑仿真，也不重新生成回放。只带汇总文件无法完成复核。

## 哪些条件相同

三路均从 [l1.main](../src/ambench_harness/x650/l1.py) 启动，采用 X650 倾转机体、Isaac Lab CPU PhysX、腕部观测 反馈策略、120 Hz、参考夹指限速、6 N 扰动补偿限幅、标准运输轨迹、闭爪前有条件重拍一次。无 ROS、失败重抓或外部位姿修正。首个稳定段 120 步，动作段正常为 5,040 步。拒绝可能只留下稳定段，或在第 630 个动作步之后补拍拒绝。动作段为空时保留拒绝和稳定证据，耗时无样本。

| 路径 | 飞行控制与补偿 | 数值比较 |
|---|---|---|
| fast | `FastFlightControl` 和 `LoadCompensation` | 当前原生 ARC 基线 |
| compact | `CompactFlightControl` 和 `CompactCompensation` | 相同原生 OCP、热启动流程、分配器、关节与夹指伺服 |
| linear 可选 | `FlightControl` 和 `LoadCompensation`，采用 `HoverMPC` | 模型不同，单报耗时和真实交付 |

每次启动都建立新仿真器、场景和控制器。配置切换限定在子进程上下文内。`plan.json` 保存调度、运行编号、关键代码与编译物摘要及环境。`K1-601/fast.log`、`fast.process.json` 和 `fast/result.json` 分别保存日志、子进程编号及返回码、物理结果和实际控制类。`result.json` 中 `fast_control` 仅在 fast 为真，compact 由 `trial.backend` 与两项类名识别。复核还检查任务、种子、场景、控制条件与独立进程记录。摘要用于约束归档一致性，无法单独认证物理来源。

## 如何判断数值是否一致

1. 对每次独立飞行，调用 [check_episode](../src/ambench_harness/x650/check_l1.py) 重算 反馈策略 视觉、抓取与交付判据，核对实际轨迹、参考、稳定期和原生求解状态。另核验 `timing.csv` 的每步嵌套、`allocation.csv` 全部 18 维，以及飞行日志中的推力和补偿量。
2. 分开报告首图几何输入、稳定记录、控制输入、目标与末端轨迹和物理裁决是否一致。`same_first_frame` 比较深度、指定实例掩码、相机内外参，不衡量 RGB 像素。`same_inputs` 要求 `control_inputs.npz` 从首次稳定到结束的全部 38 维浮点输入逐位相同。`matched_prefix_steps` 包含稳定段。相同种子仍可能出现不同反馈。
3. 对完全相同的输入，直接比较两次物理执行时在模拟器入口记录的 `trial_outputs.npz`。每步 33 维依次是 4 个推力、4 个倾角、3 个臂关节、1 个夹指指令、原始及补偿后和分配器预测的三组 6 维合力力矩、3 个补偿值。要求有限且 float64 逐位相同，包括正负零。线性分支保存 15 维，省去 ARC 的三组力矩数据。
4. 若反馈或长度分叉，保留各自独立的物理结果。服务器父进程分别用新建的另一套控制器，从稳定首步完整回放两条输入。`compact-on-fast.npz` 与 `fast-on-compact.npz` 分别对照原飞行的 33 维输出。`same_input_evidence=cross_replay` 表示逐位一致性来自这组回放。它不产生新的物理交付或闭环计时样本。
5. 任一数值不一致会记录复核异常。`complete` 表示调度和证据核验完整，允许原任务失败，也允许两条物理路径因输入分叉而结果不同。判断交付是否相同还须读 `pairs[].same_physical_verdict` 和各自的 `episodes[].stages`、`success`。缺乏动作段的稳定步一致性不能外推到运输阶段。

## 时间读法

- `episodes[].timings` 给出每回合动作段均值、P50、P95、P99 和超过 8.33 ms 的次数。原始纳秒值保存在每条路径的 `timing.csv`、`nmpc.csv`。后者包含 120 个稳定步，汇总前已去除。
- `closed_loop` 按任务和全体汇总通过核验的路径。`matched_arc` 只含控制输入逐位相同且动作段非空的两路 ARC，`control_change.mean_reduction` 与 `p50_reduction` 为 1 减 compact 与 fast 对应值的比，`median_saving_us` 是同一步 fast 减 compact 的中位数。输入不一致时不补造匹配时延。所有合并分位数按步计，不能把相邻步当作独立种子。
- `control` 从读取状态数组后计至发往模拟器前，包含动力学量、MPC 准备和求解、补偿、分配、关节及夹指伺服。`solve` 包含于 `mpc_wrench`，后者和 `allocation` 均包含于 `control`。`outside_solve` 是完整控制减原生求解时间。线性组的 `axis_calls` 沿用原计时定义。
- `plant_step` 在控制计时停止后开始，包含记录所发命令的开销。`tick` 还包含状态采集、日志与实际执行的补拍等。首次取图、进程启动、稳定段、结果压缩、最终拒绝时未执行控制的循环及离线交叉回放均不计入动作段时间。这些墙钟时间受机器负载影响。三种子试运行适合发现错误和估计成本，不足以保证实时性或总体性能等价。

## 本机检查边界

Mac 对既有服务器 K1-401 的 `反馈策略-standard` 存档复核了 5,040 个动作步时间关系。用 Mac 原生求解器分别重放该轨迹含稳定段的 5,160 个输入，fast 和 compact 每步 33 维输出均逐位相同。这是离线控制回放。本文未将其计为新闭环样本。独立闭环结果以新批次 `comparison.json` 为准。

```bash
X650_ARC_BUILD="$BUILD" python -m pytest -q tests/test_x650_compact_trial.py \
  tests/test_x650_compact.py tests/test_x650_check_l1.py
```
