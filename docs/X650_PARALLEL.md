# X650 第四版多卡运行

这里的并行单位是一条完整飞行。每个进程在指定显卡上独立启动 Isaac Lab，使用自己的 Kit 目录，结束后释放显存。另一个 Python 进程事先占用的 PyTorch 缓存无法直接给它使用。旧版 FA-Hexa 的常驻服务只适用于同一个进程内顺序执行的旧任务。

## 启动与查看结果

先按[安装说明](X650_INSTALL.md)配置好 Isaac Lab、场景、原生求解器目录 `BUILD` 和 `PYTHONPATH`。在 Linux 项目根目录执行下面的 Bash 示例。选择实际可用的物理卡号，先加 `--dry-run` 可检查计划，不启动仿真，也不会建立输出目录。

```bash
D="$(mktemp -d)"
echo "$D"
args=(--gpu 0 2 3 --per-gpu 3
      --kit-roots "$D"/kit-{1..8}
      --methods geometry mask --seed {1201..1210}
      --arc-solver "$BUILD" --output "$D/results")
python -m scripts.x650_parallel "${args[@]}" --dry-run
nohup python -uB -m scripts.x650_parallel "${args[@]}" > "$D/run.log" 2>&1 < /dev/null &
echo "$!"
```

每个目录同时只给一条飞行使用。可以传入之前已经预热的独立 Kit 目录。示例最多使用八个进程，单卡最多三个。调度器按可用显存与当前负载分配，考虑主机内存余量、正在启动的任务和磁盘余量。启动间隔至少九秒。内存压力较高且余量不足时暂停分配。默认磁盘剩余少于 6 GiB 时暂停新任务，已开始的飞行仍会继续写入。用 `--min-disk-gib` 可调节。没有定时任务重新占用显存。

- `$D/run.log` 记录开始、结束、卡号与异常。
- `$D/results/plan.json` 保存计划。两组各九项、每项十个种子，共 180 条飞行。几何组优先，长任务优先，每个目标只有一次抓取机会。
- `$D/results/progress.json` 中 `checked` 是已核验的数量。查看 `rows[].success` 判断任务是否完成。未到达后续阶段的样本仍在记录里。飞行中的任务和有问题的记录分别见 `running`、`issues`。
- `$D/results/geometry/K3-1201/K3-1201/overview.mp4` 是原始视频示例。简化对照用 `mask` 子目录。
- 保留原始目录。只有调度器已退出、原工作进程全部结束时才使用相同参数追加 `--resume`。正常的任务失败会被保留，不会自动再跑。已有目录中证据缺失或进程异常时先排查，不能当成未开始或擅自补样。累计三个基础设施错误就停止分发，等待其余工作进程正常结束。

## 完成后复核

```bash
python -B scripts/x650_v4_report.py --primary "$D"/results/geometry/*/ \
    --baseline "$D"/results/mask/*/ --output "$D"/results/paired
python -B scripts/x650_v2_difficulty.py --edition v4 \
    --input "$D"/results/paired --output "$D"/results/difficulty
```

这两条命令适用于完整双组实验。自定义小规模检查可以使用 `--jobs K2 I3 --seed 1101`，开发种子请单独保存。正式结果须按[第四版口径](X650_V4.md)复核全矩阵。抓取方法比较与控制器耗时测量分开运行。并行仿真时的系统负载会改变计时。
