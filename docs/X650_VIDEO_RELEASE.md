# X650 九项完整成功视频的交付与复验

此工具只读服务器 Isaac Lab / PhysX 主组归档。每项固定选取**完整任务成功的最小种子**。A3 的一段包含连续采摘三果，I3 的一段包含拆旧灯和安装新灯。精选成功样例只适合展示。报告成功率请使用对应版本的完整批次统计。

| 命令参数 | 主组与种子 | 发布格式 | 全批次统计 |
| --- | --- | --- | --- |
| `--edition v4`（当前演示） | `x650-nine-v4`，1201 至 1210 | `x650-success-originals-v4` | [v4 报告](../scripts/x650_v4_report.py) |
| `--edition v3` | `x650-nine-v3`，1201 至 1210 | `x650-success-originals-v3` | [v3 报告](../scripts/x650_v3_report.py) |
| 打包工具默认或 `--edition v1` | `x650-nine-v1`，301 至 310 | `x650-success-originals-v1` | [全矩阵导出](X650_BENCHMARK_METRICS.md) |
| `--edition v2` | `x650-nine-v2`，801 至 810 | `x650-success-originals-v2` | [v2 报告](../scripts/x650_v2_report.py) |

制作和复验须选用同一版本，各核验九项任务、每项十个种子。混用版本、引入掩码中点对照组或改用其他种子均会被拒绝。

## 制作

当前第四版请按[主组报告和打包命令](X650_V4.md)明确指定 `--edition v4`。下列示例用于历史归档。

从项目根目录运行，按[安装说明](X650_INSTALL.md)配置 Python 3.11 以上的离线环境、完整源码树、X650 模型和 `PYTHONPATH`。需要 `imageio-ffmpeg` 及能执行 `showinfo` 的 FFmpeg。打包和复验无需启动仿真或连接服务器。以下 Bash 示例中 `ARCHIVE` 指向含四个完整分片的归档目录，`VIDEO_DIR` 是归档之外尚不存在的新目录。

```bash
SHARDS=(
  "$ARCHIVE/benchmark-v1-K-301-310"
  "$ARCHIVE/benchmark-v1-A-301-310"
  "$ARCHIVE/benchmark-v1-A3-301-310"
  "$ARCHIVE/benchmark-v1-I-301-310"
)
python scripts/x650_video_release.py build --input "${SHARDS[@]}" --output "$VIDEO_DIR"
```

v2 使用单独的交付目录。将 `V2_SHARDS` 填为 v2 几何主组的实际分片路径，分片数量不限。若只有一份覆盖全矩阵的原始归档，可只填该目录。

```bash
V2_SHARDS=("$KITCHEN_V2" "$AGRICULTURE_V2" "$A3_V2" "$INDUSTRY_V2")
python scripts/x650_video_release.py build --edition v2 --input "${V2_SHARDS[@]}" --output "$VIDEO_V2"
python scripts/x650_video_release.py verify --edition v2 --input "$VIDEO_V2"
python scripts/x650_video_release.py verify --edition v2 --input "$VIDEO_V2" --source "${V2_SHARDS[@]}"
```

每个分片需保留 `manifest.json`、`audit.json`、原始记录和关联日志。只有单一来源、同名目录、任务和种子序列与清单完全一致时，脚本才自动将审计中的原绝对目录映射到当前分片。若改了目录名，追加 `--map-root "$OLD_ROOT" "$ARCHIVE"`，将审计中的原始根目录映射到本机对应目录。可以多次指定，优先匹配最具体的路径。验证原始材料时也支持相同参数。

1. 通过 `export_x650_benchmark.collect` 重读全部 90 回合，从状态、指令、观测和求解记录复算。两版均要求原生 ARC 类非线性控制、V4 顶抓与自适应侧抓、无失败重抓。v2 在 `x650_v2_report._grid` 和 `benchmark_v2.audit_context("geometry")` 作用域内串行执行，退出后恢复旧协议。拒绝缺项、重复、进程异常、审计矛盾及未约定的实验变体。正常任务失败仍属于有效记录。
2. 每个任务从成功回合中取最小种子。若没有成功，或该回合缺原片、视频未通过验证、抓取目标不完整或带有独立审计警告，整批停止。不会跳到第二个成功回合。v2 对没有完整成功的任务逐项列出失败结果及次数，不发布残缺片单。
3. 只按文件复制 `overview.mp4` 与精选回合的必要证据。先在临时目录完成下述独立复验，再移到目标位置。不会拼接、重编码、插帧或覆盖已有目录。解码只用于核验，不输出处理过的影片。

## 交付目录

| 相对路径 | 内容 |
| --- | --- |
| `<任务>-<种子>.mp4` | 根目录九个可播放原片，如 `K2-303.mp4`。原目录中对应 `K2-303/overview.mp4` |
| `README.md` | 中文片单、动作步数、时长及首尾覆盖边界 |
| `manifest.json` | 主协议、90 个成功布尔值、原审计和原分片清单的 SHA256、九段相对来源、摘要、字节数与时钟 |
| `evidence/<任务>-<种子>/` | 归档原始腕图、任务配置、场景、状态、求解、时钟、计分等复验材料 |
| `SHA256SUMS` | 相对路径的 SHA256 清单，覆盖除清单自身以外的全部文件 |

v2 随每个入选回合保留生成的原始 `.usda` 场景层和同名 `.json`，与 `result.json` 中的 `edition_evidence` 交叉核验。I2、I3 保留原灯具资产名 `lamp-v1-<任务>-<种子>`。K2、K3 另附 `physics.json`，复核原质量下均质圆柱的转动惯量。A1、A2、A3 复核果实网格，并按实际姿态重算水平余量。离线复核不访问场景层引用的外部资源。

主清单与说明不写入机器绝对路径。场景层等证据文件保留原字节，可能含原部署路径。交付前请核对归档来源和分发权限。独立复验使用严格文件清单，打开目录时若系统自动生成隐藏文件，应在干净副本上核验。

## 复验层次

```bash
# 比对传输后的文件内容，可选用 macOS 的 shasum -a 256 -c SHA256SUMS
(cd "$VIDEO_DIR" && sha256sum -c SHA256SUMS)

# 只需交付目录、匹配版本源码和离线复核环境
python scripts/x650_video_release.py verify --input "$VIDEO_DIR"

# 有原始分片时，另从 90 回合重判并比较所选证据和影片的摘要
python scripts/x650_video_release.py verify --input "$VIDEO_DIR" --source "${SHARDS[@]}"
```

独立复验拒绝链接、未列出的文件和摘要不符的内容。它在临时目录重建九个回合的原始文件名，调用主组的物理记录判分和录像核验，重建清单与说明，并检查所选种子符合完整布尔表。其余 81 个回合没有随包提供原始轨迹，只有加 `--source` 才会复算全部得分。摘要用于比对，无法证明来源真实性。若需跨机器证明一致，请通过可信渠道另外比对原始 `SHA256SUMS` 的摘要。

## 录像连续性的边界

- 每个任务先稳定 120 步。稳定段、加载时间和额外终态帧不在影片内。动作从第 0 步开始，120 Hz 时钟共 N 步，时长 N/120 秒。逐行检查控制与状态时间，求解记录需含开头 120 步，零失败。
- 每 5 个物理步在执行当前动作前采一帧，目标帧率 24 fps。末帧对应第 `5 × floor((N−1)/5)` 步，之后可能还有 0 至 4 行状态样本。名义播放时长为 `ceil(N/5)/24` 秒。以 K2-303 的单条复核为例，5334 步共 44.45 秒，1067 帧，末帧在第 5330 步即 44.416667 秒。
- 原复核器逐帧解码，保留视频时间戳，核对显示序号、PTS 和 `video_ticks.csv`。帧数不足、显示时间跳变、重复或移位的物理时钟会被拒绝。时钟一致不能单独排除像素重复或归档之前的等时长替换，也不证明每个像素对应唯一物理状态。
- 这是对仿真日志的离线复判。没有重新执行闭环物理仿真，不测接触力，不代表真机表现。程序回归见 `tests/test_x650_video_release.py`，其中微型视频只用于检测解码和时钟异常。
