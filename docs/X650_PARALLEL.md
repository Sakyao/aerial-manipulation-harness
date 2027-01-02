# 运行连续任务和配对对照

日常使用[统一评测入口](X650_EVALUATION.md)。下文保留单协议运行和旧记录复核所需的底层命令。

先完成[安装与自检](X650_INSTALL.md)。以下为 Linux Bash 示例。`ROOT` 是新实验的父目录，`KIT_A`、`KIT_B` 是已准备好且没有其他实验占用的独立 Kit 缓存。`X650_ARC_BUILD` 指向编译好的原生求解器。卡号和种子请按本次实验预登记设置。

~~~bash
mkdir -p "$ROOT"
opts=(--gpu 0 1 --per-gpu 1 --kit-roots "$KIT_A" "$KIT_B"
      --min-disk-gib 8 --arc-solver "$X650_ARC_BUILD" --seed {1701..1710})
python -m scripts.x650_parallel "${opts[@]}" --methods geometry mask \
  --output "$ROOT/results" --dry-run
python -u -m scripts.x650_parallel "${opts[@]}" --methods geometry mask \
  --output "$ROOT/results"
~~~

每个任务、方法、种子使用一个独立进程。两种方法共 180 个回合，单用 `--methods geometry` 为 90 个。调度器会检查显存、内存压力、空闲磁盘和 Kit 锁。`plan.json` 给出固定清单，`progress.json` 的 `checked` 只表示复核完毕。`rows[].success` 才表示物理成功。`issues` 中的异常须诊断和保留。相同计划的 `--resume` 只承接已核验单元，不能重抽失败种子。

## 并发与资源

`--per-gpu` 设置单个队列的上限，实际同时运行数还取决于 Kit 缓存数、可用显存、主机内存、内存压力与输出文件系统余量。多个项目队列通过当前用户专用的文件锁协调启动。启动后的 60 秒内，调度器为延迟建场的进程预留显存与主机内存。按每个并行仿真 6 GiB 峰值估算，计入各队列的在途预留后仍需至少 7.5 GiB 余量才能启动新进程。这里是资源保护参数，实际峰值随场景、驱动和渲染设置变化。同一卡上相邻启动间隔至少 9 秒。外部作业仍有可能在运行途中占用内存。

Linux 上的 `/dev/shm` 消耗主机内存，写满时即使磁盘尚有空间也可能影响建场。复核通过后应将完整输出和运行源码保存到持久存储。仅保留 `progress.json` 不能重放原始物理证据。

## 物理设备与卡号

新建 X650 连续任务和独立抓取准备批次默认用 GPU 运行 PhysX。`--gpu 0 1` 指定调度可用的物理卡。调度器按卡的 UUID 限定子进程可见设备，所以两个进程都可以显示 `cuda:0`。用启动日志中的卡号确认分配。每个进程运行一个环境，实际并发还受独立 Kit 缓存数量和资源检查限制。ARC 原生求解器与视觉模型的设备配置独立。

显式 CPU 对照使用 `--physics-device cpu`，相机渲染仍需要显卡。旧计划缺少 `physics_device` 时按 CPU 处理，续跑旧批次也要显式指定 CPU。独立抓取的执行阶段沿用准备批次的设备。更换后端请创建新目录，同一批次禁止混合两种设备。

核对 GPU 运行时，先看 `plan.json` 中的 `physics_device`，再看每个回合 `result.json` 中的 `physx`。要求 `gpu_dynamics=true`、`broadphase="GPU"`、`tensor_device="cuda:0"`。这些值来自初始化后的物理场景和运行时张量。用同一任务、种子与控制器比较两种后端的耗时和物理结局，分别报告。

## 复核

~~~bash
python -m scripts.x650_report --seed {1701..1710} \
  --primary "$ROOT"/results/geometry/*/ --output "$ROOT/main"
python -m scripts.x650_report --seed {1701..1710} \
  --primary "$ROOT"/results/geometry/*/ --baseline "$ROOT"/results/mask/*/ \
  --output "$ROOT/paired"
~~~

报告要求同一批十个不同种子。每个输入目录包含 `manifest.json`、`audit.json`、退出收据与原始任务目录。移动归档时用 `--map-root 原绝对目录 新绝对目录`。完整报告会复核原始传感器、轨迹、输出和视频，汇总表不能单独用于复核。已用于调试的种子须单独声明。

## 高位插入诊断

~~~bash
python -u -m scripts.x650_parallel "${opts[@]}" --track insertion \
  --methods geometry --jobs I2 I3 --output "$ROOT/section"
~~~

本组只改握持偏差估计到装配参考的传递。逐种子对照原始 I2、I3 的夹持、插入、松开与撤离。记录接收端先验、入口误差、最小深度与撤离后保持。禁止用这一组的成功覆盖主组失败。两组方法和协议由源证据强制区分。

## 共享对位工序的九任务配对

这组试验的自变量仍然是抓取方法。操作层只在执行同轴插入时提供方向。对位工具读取一次公开腕部点云、掩码、标定与所选抓姿，在指腹接触范围内拟合可见圆弧。拟合成立且轴线一致时，把估计的工具到截面中心的偏移投影到装配轴的垂直平面，再反向修正运送末段。拟合条件不成立时记录空偏移，按名义参考执行一次。不修改夹取动作、轴向深度、场景、装配公差或裁判。

这里的目标工位与操作方向仍为专家条件。不能从一个圆柱工件的结果推断非圆截面、偏心连接器或未知插孔的对位能力。工具在[测量模块](../src/ambench_harness/x650/insertion.py)，工单转换在[专家规划模块](../src/ambench_harness/x650/side_plan.py)，[对位实验](../src/ambench_harness/x650/benchmark_assembly.py)与默认的名义工序分别记录协议。被测候选器和安全检查没有新增任何任务条件。

~~~bash
common=(--gpu 0 1 --per-gpu 1 --kit-roots "$KIT_A" "$KIT_B"
        --min-disk-gib 8 --arc-solver "$X650_ARC_BUILD" --seed {2101..2110})
python -B -m scripts.x650_parallel "${common[@]}" --track aligned --methods geometry mask \
  --output "$ROOT/assembly"
python -B -m scripts.x650_report --track aligned --seed {2101..2110} \
  --primary "$ROOT/assembly/geometry/"*/ --baseline "$ROOT/assembly/mask/"*/ --output "$ROOT/paired"
~~~

单独估计对位工序的作用，可冻结同一源码和种子，再运行名义工序的 I2 和 I3。保留两边的状态文件。只有两组实测抓姿、曝光、抓取参考均匹配才能作此对照。

~~~bash
python -B -m scripts.x650_parallel "${common[@]}" --track full --methods geometry \
  --jobs I2 I3 --output "$ROOT/nominal"
python -B -m scripts.diagnostics.x650_insert_audit --track aligned --seed {2101..2110} \
  --baseline "$ROOT/nominal" --diagnostic "$ROOT/assembly" --output "$ROOT/offsets.tsv"
~~~
