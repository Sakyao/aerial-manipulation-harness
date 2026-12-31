# X650 腕部 RGB 指点诊断

本文对应连续任务中已经出现的腕图。给定独立专家观测，比较模型指点和固定图像中心，再进行预测掩码的真实抓取，请看[独立抓取评测](X650_GRASP_STAGE.md)。两个实验有各自的输入清单和分母。

**研究问题**是给定抓取目标的自然语言描述，Qwen3-VL-8B-Instruct 能否在机器人实际拍到的第一张腕部 RGB 图上指中指定实例。模型只给出一个二维位置或回答目标不可见。结果只反映在当前取景、提示和实例判据下的视觉指示能力。点中外壳不保证该点能夹取，也不能证明模型理解安装方向、插入约束或整项任务。

## 样本和隔离

[独立入口](../scripts/x650_pointing.py)使用[主组导出器](../scripts/export_x650_benchmark.py)严格复核 301–310 九项任务的完整 90 回合，按固定任务与种子顺序枚举。可一次传入多份互不重叠的主组分片，也可传一份覆盖全矩阵的合并审计。缺少回合、重复、原始轨迹不一致或协议不符时终止。不按仿真得分、模型回答或掩码面积筛选样本。

- 每回合 K1、A1、I1 各取第一次曝光。换过视角时读取 `wrist_initial.npz`，否则读取 `wrist.npz`。零动作拒绝只要有首帧也纳入。
- 侧向任务按真实进入的目标序号取 `wrist_1.npz` 等。跳过同一目标的 `_second` 补拍。A3 最多三次，I3 依次为旧灯和新灯。初态后来被裁判判为无效，但已实际拍摄的目标仍纳入。若柜门未打开或前序失败导致后续目标没有曝光，记为未到达，不补图。
- 计划上限为 120 个目标。多个目标可能属于同一条连续轨迹，无法将这些图像一概视为相互独立的试验。所见视角由主组控制与先前动作决定。
- 文件读取、目标序号和原始轨迹核验都在父进程。父进程仅从原始 `rgb` 数组重新编码 384×384、三通道、无元数据、无标注的 PNG。每次通过管道交给[模型进程](../src/ambench_harness/x650/recover_vlm_worker.py)的只有 `rgb_png` 和 `prompt`。任务编号、文件名、种子、评测结果、实例掩码、深度、相机参数、物体坐标与历史答复均不作为模型输入。每题独立会话。两进程使用同一系统用户，未提供操作系统级恶意代码隔离。
- 全部原始回答先写盘，关闭模型进程后才用实例掩码给预测点计分。没有追问、纠错、吸附到最近目标或利用前面的判分。

## 提示词

以下是每次发给模型的完整单行文本，将 `{target}` 替换为表中短语。不给坐标示例或目标位置提示。

```text
This is a robot wrist camera image. Point to one visible spot on {target} where the gripper could grasp it. If the target is not visible, reply only NOT_VISIBLE. Otherwise reply only [x,y] with two integers from 0 to 1000. Use 0 at the left edge and 1000 at the right edge for x. Use 0 at the top edge and 1000 at the bottom edge for y.
```

| 工单 | 替换短语 |
| --- | --- |
| K1 | the food can on the kitchen island |
| K2、K3 | the red can on the shelf |
| A1 | the loose yellow lemon on the sorting table |
| A2、A3 每个目标 | a ripe yellow lemon on the tree |
| I1 | the rectangular metal workpiece on the table |
| I2、I3 新灯 | the replacement lamp module in the supply rack |
| I3 旧灯 | the old lamp module in the wall socket |

这种问法已经给出对象类别和操作情境。特别是同图若出现多个符合描述的成熟黄果，判分只认该次曝光所指定的实例。点到另一颗同样成熟的果实也会判为未命中，不能据此断言模型分不出成熟果。

## 判据

去除首尾空白，严格接受 `NOT_VISIBLE` 或一对用方括号、逗号表示的 0 到 1000 十进制整数。坐标缩放到原图，像素列为 `floor((x × (W−1) + 500) / 1000)`，行同理。仅当 `mask[行, 列]` 为真时记一点命中，不扩张掩码。其他回答含说明性文字、多点、越界或小数都判为无效。模型未返回完整消息或进程异常时整个实验报错，不能将其计为模型答错。

| 字段 | 分母和含义 |
| --- | --- |
| `observation_coverage` | 实际取到首帧的目标数除以计划目标数 |
| `valid_rate` | 格式正确的坐标或不可见回答除以实际首帧数 |
| `point_coverage` | 有效坐标数除以实际首帧数 |
| `hit_per_observation` | 命中数除以实际首帧数，保留不可见和无效回答 |
| `hit_given_point` | 命中数除以有效坐标数，需同时报告坐标覆盖率 |
| `hit_given_nonempty_mask` | 命中数除以有非空实例掩码的首帧数 |

分母为零给出 `null`。同时列出不可见、无效、非空掩码和未到达数。`not_visible_empty_mask` 单列模型回答不可见且实例掩码为空的数量。原始掩码还要求目标处存在有效深度，因此掩码为空本身不能证明人眼看不见目标。`totals` 按实际目标汇总，`by_job` 逐任务计算，避免将同一任务多个目标的贡献看作任务等权。

## 命令与资源

从仓库根目录执行。`PY` 指向原 X650 复核环境，需可导入项目源码并解码原视频。`PY_QWEN` 指向有 PyTorch、Transformers 和 Pillow 的本地模型环境。每个 `ROOT` 是主组批次根或其 `audit.json` 文件。合并审计依赖原分片和轨迹，不能只复制汇总表。

```bash
"$PY" scripts/x650_pointing.py run \
  --input "$ROOT_A" "$ROOT_B" --output "$NEW" \
  --model-python "$PY_QWEN" --threads 12
"$PY" scripts/x650_pointing.py verify --input "$NEW"
```

默认模型路径为 `models/Qwen3-VL-8B-Instruct`，可用环境变量 `X650_VLM_MODEL` 或显式 `--model` 指定本地目录。同一进程加载一次，禁用 CUDA 和远端模型拉取，使用 CPU FP32、12 个计算线程、1 个互操作线程、贪心解码，每题最多 12 个新 token。最多生成 1,440 个 token。按 80 亿参数估算，仅 FP32 参数约 32 GB（约 29.8 GiB），还需考虑模型加载、视觉编码和激活缓存。可预留约 48–64 GiB 主存作为起始容量估计，实际峰值需在运行时测量。总耗时包括完整主组复核、模型载入、逐图推理及读写。若每题平均 5 秒，120 题仅推理约 10 分钟，这个算例不代表服务器实测速度。

目录包含 `plan.json`、逐题原始回执 `answers/0000.json` 等，以及 `report.json`。记录模型版本、配置散列、加载时间、逐题耗时、原图像素散列、完整文本、原始回答、掩码散列和逐题判分。输出目录必须新建。Mac 复制完整主组与诊断归档后可离线复核，原路径前缀不同时可重复指定 `--map-root`。

```bash
"$PY" scripts/x650_pointing.py verify --input "$LOCAL_NEW" \
  --map-root "$SERVER_PREFIX" "$LOCAL_PREFIX"
```

复核重建实际曝光清单、图像和提示，复算原始回答、像素、掩码命中及汇总，检查主组审计散列。它不重新推理，也不依赖本地 Qwen 权重。文件散列用于发现意外变动，不能证明每个权重分片或推理来源。回归命令为 `python -m pytest -q tests/test_x650_pointing.py tests/test_x650_recover_vlm.py`。合成归档与脚本化回答只验证协议和程序，未提供真实模型的准确率。
