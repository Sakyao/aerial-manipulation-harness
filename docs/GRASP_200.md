# 五种抓取方法的 200 回合归档

2026-12-11 至 12 日，统一空中操作评测协议下的系统级单次抓取对照。每种方法在每个场景各 20 次，种子 101–120。两组均有 20 个完整配对初态，200 条有效结果，基础设施错误和缺失均为 0。每轮一次实际尝试，生成失败或拒绝执行计入分母。

| 方法 | 柠檬成功 | 肉罐成功 | 合计 | 柠檬 / 肉罐下发闭爪 | 候选阶段墙钟时间中位数，秒，柠檬 / 肉罐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Geometry-Search | 17/20 | 19/20 | 36/40 | 17 / 19 | 0.128 / 0.035 |
| GG-CNN | 0/20 | 5/20 | 5/40 | 18 / 18 | 0.612 / 0.517 |
| GR-ConvNet v2 | 5/20 | 8/20 | 13/40 | 8 / 20 | 0.675 / 0.406 |
| GPD | 0/20 | 16/20 | 16/40 | 3 / 20 | 2.145 / 1.332 |
| GraspGen | 2/20 | 1/20 | 3/40 | 3 / 6 | 13.388 / 12.909 |

各后端计时范围和进程启动开销不同，表中时间采用评测器的候选阶段记录。逐回合与失败统计见[结果清单](grasp-200/trials.csv)。

## 条件与判据

Isaac Sim 6.1、Isaac Lab 3.0，MPC、控制周期五次插值、18 s 抓取预算。用同种子的参考腕视 RGB、仿真深度和实例掩码，独立复位并校验初态。每组 20 个观测哈希，每个哈希在五种方法间一致。GT 用于初态准备、指定目标输入与评分。实验范围从近距离抓取开始，搜索、检测、分割预测和最终投放不计分。

- [AM-Bench LemonHarvesting](../src/ambench_harness/ambench_grasp.py) 用 FA-Hexa。按场景种子重置，由评测器读取目标位置，给 MPC 下发沿世界 X 后退 0.30 m 的腕部准备目标。闭爪后沿 −X 撤离 0.14 m。按任务脱离信号和连续夹持 0.5 s 判定。
- [AIR-VLA 肉罐](../src/ambench_harness/airvla_grasp.py) 用 Quad Panda，场景任务为 `manipulation_room__place_the_meat_can_on_the_plate`。Harness 的[种子采样](../src/ambench_harness/grasp_eval.py)给物体 XY 各 ±0.14 m、偏航 ±180°，工具相对横向偏移各 ±0.09 m，高度参数 0.27–0.42 m。闭爪后计划抬升 0.14 m，物体需较初始位置升高至少 0.10 m 并稳定夹持 0.5 s。
- 两组评分还要求夹宽在开闭极限内侧 2 mm 之间，目标距手指参考点小于 0.10 m。相对手爪位置漂移超过 0.02 m 时重新计时。这里的物体状态仅供评测器判定，不输入抓姿算法。

## 实际配置与解释边界

[两套入口和原始命令](POLICY_EVALUATION.md#抓姿后端与依赖)显式选择五种方法、`target_center` 和 `contact_center`。冻结配置见 [Lemon](grasp-200/lemon.json)、[Meat-can](grasp-200/meat-can.json)。网络、权重来源与适配依据见[方法记录](GRASP_METHODS.md)。

| 本轮启用 | 影响与观察 |
| --- | --- |
| Geometry 的 `deepest`、自身包围盒过滤 | 柠檬 3 次未抵近，肉罐 1 次无可行解。固定光轴和深入搜索适合这两组近距离初态，未验证跨场景泛化。 |
| GG-CNN 的预测预开度、GR-ConvNet v2 的完全张开，两者均对齐夹持面中心 | GG-CNN 在柠檬上 18 次闭爪均未摘下。肉罐两种平面方法各有 13、11 次抬升未稳持。 |
| GR-ConvNet v2 使用 `surface` 和项目的最终碰撞拒绝 | 柠檬 12 次无抓姿中，2 次首选越出目标，10 次补偿后与可见环境点重叠，另有 3 次闭爪后未摘下。 |
| GPD `hand_geometry=robot`、全场景碰撞点、原候选朝向 | 两场景均生成 20 次候选。柠檬 17 次在闭爪前抵近超时，肉罐 16 次成功。超时本身不足以确定碰撞或关节限位。 |
| GraspGen `filter_collisions=true`，Panda 权重，FA-Hexa 重定向 | 两场景分别保留 205/3396、22/2662 个候选。柠檬 17 次未抵近，肉罐 12 次过滤后全部候选被拒。 |

公共执行选择 `closure_check=legacy`、`orientation=legacy`、`self_filter=legacy`、`approach=position`。原朝向策略允许平面方法选短转角，GraspGen 受过滤后可用方向限制。统一等价姿态检查、统一保守自滤、严格实测闭爪和力停靠是可选对照，本轮均关闭。

抵近位置容差为 16 mm。Panda 平面方法计划指尖深入 8.9 mm，首次发出闭爪命令时，GG-CNN 和 GR-ConvNet v2 的实际指尖深入中位数分别为 −1.1、−3.9 mm，参照初始可见表面且取两指较浅者。这个时刻可能早于实际接触。结果同时受抓姿生成、输入裁剪、过滤、运动可达性和闭爪时机影响。两场景的本体、任务与评分也同时变化，不能从该表单独估计算法或某个开关的因果贡献。

## 源码与数据索引

- 运行时基线 `50030349231e2b8f1c931cc57b6b53cb19cb51e9` 加当时工作区改动。归档提交 [7d711d9](https://github.com/Sakyao/aerial-manipulation-harness/tree/7d711d9cadcd14304e7d28c1e600e30f32043ca0) 在实验后按冻结快照建立。其 Git 文件与 `srcroot/` 一致。外部依赖、场景资产和模型另行提供。
- 原始目录 `/home/datasets/sjs-grasp-final-200-mNx2Ws/`。保留 `srcroot/`、`refs/`、两场景的 `manifest.json`、`results.json`、`report.md`、逐回合请求、诊断、日志和 300 段 MP4。两组分别录制双路和单路。`*.args`、`launch.sh`、`summarize.py` 记录原调度与汇总方式。
- 独立存档 `/home/datasets/sjs-grasp-archive-200-NHoDo6/`。`grasp-200.tar` 包含冻结源码、输入和实验产物，排除临时缓存及外部依赖链接。`contents.sha256` 覆盖 7,884 项。校验归档使用 [archive.sha256](grasp-200/archive.sha256)。
- [运行时后端指纹](grasp-200/backend.sha256)包括平面网络、GraspGen 配置及双模型、GPD 导出器和 Eigen 配置。GPD 的分类参数、手爪与图像配置在归档时[另行计算](grasp-200/gpd-extra.sha256)，这部分只有归档时指纹。模型版本和已知源码来源见方法页。外部包和 GPU 算子不保证逐位复现。

在服务器执行以下只读校验。若解包到其他位置，先恢复外部依赖和资产链接，运行脚本时将 `--references-from` 改为对应的参考目录，并指定全新的输出目录。

```bash
cd /home/datasets/sjs-grasp-archive-200-NHoDo6
sha256sum -c archive.sha256
cd /home/datasets/sjs-grasp-final-200-mNx2Ws
sha256sum -c --quiet protocol.sha256 snapshot.sha256
sha256sum -c --quiet ../sjs-grasp-archive-200-NHoDo6/contents.sha256
cd srcroot
sha256sum -c --quiet ../backend.sha256 ../../sjs-grasp-archive-200-NHoDo6/gpd-extra.sha256
```
