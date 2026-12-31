# 运行连续任务和配对对照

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
