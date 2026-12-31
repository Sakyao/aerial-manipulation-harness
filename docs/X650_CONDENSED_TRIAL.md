# X650 机载控制的部分凝聚闭环对照

[闭环入口](../src/ambench_harness/x650/condensed_trial.py)单独检验在相同的 compact 控制器中，HPIPM 的 `qp_solver_cond_N` 从 32 调到 8 时，实测飞行反馈、抓取和完整交付是否变化，以及每步控制耗时如何变化。协议为 `x650-compact-condensing-physical-v1`。它沿用 [compact_trial](X650_COMPACT_TRIAL.md) 的 K1、A1、I1 三个 L1 任务，独立于九任务正式批次。不得将两种凝聚设置的结果计入正式主组或互相补足样本。

## 部署与预检

前提是已有完整可用的 compact 物理运行环境和[凝聚对照构建工具](X650_CONDENSING.md)。复用同机生成的 `build.json`、`32/` 和 `8/`。两份求解器由相同的原始 X650 OCP 源生成，构建目录含绝对路径。如果服务器已经分别部署了 `compact-live-v1` 与 `condensing-compact-v1/scripts/x650_condensing.py`，只需向**独立运行源码树**加入 `src/ambench_harness/x650/condensed_trial.py`。保留原生成目录不动。无需上传 Mac 动态库、测试数据或额外第三方包。

下面的 Bash 示例假定 `LIVE` 是含新文件的完整源码树，`TOOLS` 是含 `scripts/x650_condensing.py` 的目录，`SOLVERS` 指向两份求解器共同的父目录。先进入与旧 compact 物理实验相同的 Python、Isaac Lab、acados、资产和动态库环境。

```bash
export PYTHONPATH="$LIVE/src:$TOOLS:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -c 'from ambench_harness.x650 import condensed_trial as t; print(t.__file__, t.study.__file__)'
python -m ambench_harness.x650.condensed_trial run \
  --jobs K1 A1 I1 --seed 601 602 603 --build "$SOLVERS" \
  --kit-root "$KIT" --output "$NEW"
python -m ambench_harness.x650.condensed_trial verify --input "$NEW"
```

若需仅预检一次配对，可指定 `--jobs K1 --seed 601`，使用独立新目录。示例种子仅展示调用方式，正式使用哪些种子应在查看结果前确定。`NEW` 必须尚不存在，`KIT` 是串行共用的独立 Kit 缓存。若没有现成的两份本机求解器，在目标机器执行 `python "$TOOLS/scripts/x650_condensing.py" build --output "$SOLVERS"`，使用新构建目录，默认只生成 32 和 8。含 16 和 4 的先导目录不能直接当作本次双组构建。

## 物理执行与证据

- 每个任务与种子运行两次独立的 Isaac Lab CPU PhysX 仿真，交替调换先后顺序。示例共 18 个独立子进程。两组使用相同的腕部几何输入、观测策略 v4、一次有条件换位机会、基于参考的夹指限速、6 N 补偿限幅和标准运输轨迹。不开 ROS、录像、失败重抓或额外位姿修正。沿用原 L1 判据。一次抓取拒绝和真实交付失败均保留。
- 预测仍为 32 个 20 毫秒区间，控制频率 120 Hz。两边都用 `CompactFlightControl`、`CompactCompensation` 及原生 ARC 适配器。计划记录各组构建、源码、运行环境和独立进程身份。`result.json` 的 `trial.backend` 均为 `compact`，用 `trial.cond_N` 区分组别。
- 运行前检查生成源码、配置和库摘要，核对实际加载路径。物理控制器须全程持有指定求解器。飞行结束后从同一实例读取最后一步实际凝聚 QP 的首个 `pcond_R` 块。32 段应为 6×6，8 段应为 24×24。每次控制步的求解状态和次数由 `nmpc.csv` 复审，包含开头的 120 个稳定步。探测在动作计时之外执行。
- 复用原 `check_episode` 及 `compact_trial._audit_arm`，重新核对观测、状态、参考、控制分配、原始指令、阶段与完整判据、物理设备和计时嵌套。另要求同一配对的任务配置和场景报告相同，原始场景 `.usda` 字节与报告摘要一致，两个子进程独立且退出成功。
- 对每条不同的完整反馈输入，在同机分别重新实例化 32 与 8 段求解器，从第一个稳定步开始连续回放。每条飞行记录的 33 列指令必须由自身设置逐位复现。两种设置在同一输入上的最大绝对差均须不超过 `1e-7`，允许不同浮点运算顺序造成的微小差异。若两次物理输入完全一致，只需要对这条共同输入生成两份控制回放，否则分别生成四份。回放不计入飞行次数、任务成功或物理计时。
- `comparison.json` 保留每次通过单组复核的物理结果和各配对的独立裁决。`complete` 为真仅表示调度、证据和数值复核完整。`same_physical_verdict` 另行比较成功、阶段、失败原因及独立持物诊断。若程序崩溃、出现数值偏差、不能逐位复现自身指令或材料不全，`issues` 会列出问题，程序以非零状态退出。严禁只挑通过的配对代表整组实验，先检查 `complete`、`independent_flights` 和 `verified_pairs`。

## 时间与可比性

| 字段 | 计入范围 | 可以回答的问题 |
| --- | --- | --- |
| `closed_loop` | 通过复核的配对，按任务和全体汇总，真实失败及无动作拒绝均入回合计数 | 两组各完成多少回合，各自实际执行时间分布如何 |
| `full_motion` | 两边都执行完计划的 5,040 个动作步，不要求成功 | 去掉动作时长不一致的配对后，实际控制时延如何 |
| `matched_inputs` | 两边从稳定首步开始的所有 38 维反馈与参考逐位一致，且都存在动作步 | 同输入下的逐步控制时间差、均值与中位数相对变化 |

`same_first_frame` 比较腕图深度、掩码与相机内外参。`same_settle` 单独比较目标初始与稳定状态。`matched_prefix_steps` 包含 120 步稳定期。相同种子仍可能出现不同反馈，甚至不同裁决。严格配对为空时不能用双向回放或 `full_motion` 补造同输入闭环收益。

控制、原生求解、分配、物理和单步总时间分别汇总。计时仅覆盖实际动作步，不含加载、稳定、首图与最终判分。未执行动作的拒绝没有动作时延样本。完整控制计时在向模拟器发指令前结束，记录指令开销进入物理步时间。`control_change.mean_reduction` 为 1 减 8 段平均控制耗时与 32 段对应值的比值。分位数按步汇总，连续控制步不能当成独立实验种子。

## 转移及离线复核

复制完整输出树，保留 `plan.json`、`comparison.json`、每个配对的 `cond32.process.json`、`cond8.process.json`、`cond*-on-*.npz`、两个回合的原始 NPZ、CSV、JSON、任务场景 USDA 和日志。`verify` 在 X650 离线核验环境重算物理判据、时延和已保存的控制差异，不加载服务器动态库或重新运行仿真。它不单独证明档案来源。原运行机需保留求解器与匹配源码以供进一步复现。

Mac 本地检查使用已有 K1-401 的 5,160 行输入，通过新控制装配入口回放，验证实际 QP 首块维数分别为 6 和 24，两个设置均能逐位复现自己的指令，跨设置 33 列最大绝对差约 `2.00e-13`。这里只验证程序和既有输入的数值行为，新闭环结果须以服务器新建的原始日志为准。

```bash
X650_COND_BUILD="$SOLVERS" X650_ARC_BUILD="$SOLVERS/32" \
  python -m pytest -q tests/test_x650_condensed_trial.py tests/test_x650_compact_trial.py tests/test_x650_condensing.py
```
