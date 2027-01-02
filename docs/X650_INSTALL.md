# X650 安装、解包与只读自检

请从含 `src/`、`scripts/`、`benchmarks/`、`platforms/` 的项目根目录开始。复核包另有 `REVIEW.md`、`REVIEW.json` 与 `SHA256SUMS`。现行任务和物理运行命令见[统一评测入口](X650_EVALUATION.md)。下文区分离线重算与首次启动仿真。

## Mac 或 Linux 离线复核

在项目根目录执行。USD 测试需要与当前解释器兼容的 USD Python 绑定。原生求解器、外部资源和模型相关用例可能因环境跳过，运行后查看跳过原因。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy Pillow PyYAML imageio-ffmpeg pytest
export PYTHONPATH="$PWD:$PWD/src:$PWD/integrations/arc_x650:$PWD/benchmarks/ambench/source/ambench:$PWD/benchmarks/ambench/source/ambench_learn:${PYTHONPATH:-}"
python -B scripts/x650_doctor.py --profile tests
python -m ambench_harness.x650.benchmark geometry verify --help
python -m ambench_harness.x650.benchmark mask verify --help
python -B -m pytest -p no:cacheprovider -q -rs tests/test_x650*.py
~~~

需要原始轨迹的报告参见[批量复核](X650_PARALLEL.md)。仅复制表格无法复核。压缩包可用 `python scripts/package_review.py --verify "$ZIP"` 检查。解包后在源码根目录重新设置模块路径。

## Linux 仿真与控制

统一入口默认使用 ROS 2 Humble 逐步控制。请先按[ROS 2 配置](X650_ROS.md)设置 `X650_ROS_PREFIX`、`X650_ROS_OVERLAY` 和 `X650_ROS_PYTHON`。要启用局部规划，再设置 `X650_ARC_PLANNER`。进程内控制对照请加 `--transport direct`。

使用课题组为 Isaac Lab 3.0、Isaac Sim 6.1、PhysX 和相机渲染准备的 Linux 环境。切换到该环境的 Python 后重新执行上文的 `export PYTHONPATH`，也要保留第一个 `$PWD`，以便导入本项目的 `scripts.x650_benchmark`。自检会报告缺失或被同名包遮蔽的入口。确认该环境具备离线复核所需的库和 FFmpeg，勿直接覆盖配套的 PyTorch、CUDA、NumPy 或 USD。Isaac Lab、`isaaclab_physx`、PyTorch、Warp、Kit 与 USD 须能在各自的加载时机使用。物理使用 CPU 时，相机渲染仍需 GPU。自检不会启动 Kit 或检查图形设备、许可、渲染与运行时插件。

按 [ARC 构建说明](X650_ARC_PORT.md) 准备 C 编译器、构建工具、CasADi、acados 库、同版本 `acados_template` 和模板渲染器。设置 `ACADOS_SOURCE_DIR` 和对应系统的动态库路径，使用 `arc_ocp` 与 `arc_native` 为当前平台生成新的 `BUILD`。不要跨系统复制生成库。Mac 可以单独复核原生控制输入，无需 Isaac Lab。编译完成后设置 `export X650_ARC_BUILD="$BUILD"` 再运行 `python -B scripts/x650_doctor.py --profile arc`。检查覆盖库文件、状态与输入维度、32 步 0.64 秒 SQP-RTI 与 HPIPM 配置，实际可加载性和数值结果另用[原生回放](X650_COMPACT.md)检查。

### 先用工业 I1 跑通一次

I1 是[高位拆灯回收](X650_BENCHMARK.md)。三项工业任务都使用包内场景贴图。这个例子只需要上述仿真环境和本机编译的求解器，可在配置厨房和农业资产之前执行。使用同一个终端，`ACADOS_SOURCE_DIR` 保持与编译时相同的绝对路径。已编译的求解器目录 `BUILD` 可以使用相对路径。下列命令每次都创建新目录。

```bash
export ISAACLAB_PYTHON="$(python -c 'import sys; print(sys.executable)')"
export X650_ARC_BUILD="${BUILD:?请先按 ARC 说明编译求解器}"
D="$(mktemp -d)"
echo "$D"
args=(--seed 1101 --arc-solver "$BUILD" --kit-root "$D/kit" --output "$D/i1")
bash scripts/experts/x650/I1.sh "${args[@]}" --dry-run
python -B scripts/x650_doctor.py --profile sim --demo --jobs I1 &&
  bash scripts/experts/x650/I1.sh "${args[@]}"
```

`--dry-run` 只显示命令。实际运行后检查 `$D/i1/audit.json` 的 `verified` 和 `jobs.I1[0].success`。演示入口退出码 0 表示任务成功，3 表示证据有效但任务失败，2 表示参数有误。若返回 1，先看 `$D/i1/logs/I1-1101.log` 及审计错误。已录制的连续全景在 `$D/i1/I1-1101/overview.mp4`，未开始动作即拒抓时可能没有视频。以下命令从同一份记录另写复核结果，无需再次启动仿真。

```bash
python -m ambench_harness.x650.benchmark geometry verify --input "$D/i1" --output "$D/i1-check"
```

### 其余场景的资源与来源

| 任务 | 仿真另需的场景资源 |
| --- | --- |
| K1 | `AIRVLA_ROOT` 下的 `amg_generated/manipulation_room.usda`、`environments/manipulation_room.usd` 及被引用的原始资产。另需 `AMBENCH_OBJECTS/configuration/materials/light-wood.png` |
| K2、K3 | 与 K1 相同，使用同一肉罐 |
| A1、A2、A3 | `AMBENCH_ASSET_CACHE` 下完整的 `isaac/omniverse-content-staging.s3.us-west-2.amazonaws.com/Assets/simready_content/` 目录，含 `common_assets/props/lemon_01/lemon_01.usd`、`materials/physics/physics_organic.usda` 及全部相对引用。需要两层 RigidBody 变体 |
| I1、I2、I3 | 新灯、旧灯和墙上灯座均由代码生成。请保留包内的室内场景贴图 |

三个根目录默认分别为 `benchmarks/air_vla`、`benchmarks/ambench/source/ambench/ambench/assets/objects` 和 `~/ambench_assets`。在授权范围内从下列来源准备资源。

- **K1 的原始场景**来自 [AIR-VLA](https://github.com/SpencerSon2001/AIR-VLA)。还需向课题组取得与原始场景配套的派生层 `amg_generated/manipulation_room.usda`，保留原目录结构及其引用，包括用到的 `isaac_assets/`。复核包没有这些场景文件。仅有上游原始场景时，不能靠改文件名生成派生层。
- **厨房木纹材质**来自 [AM-Bench](https://github.com/ambench/ambench) 的对象目录，参见[第三方说明](../benchmarks/ambench/THIRD_PARTY_NOTICES.md)。设置 AMBENCH_OBJECTS 后会整体改用新根目录。
- **果实**来自 NVIDIA SimReady 的 Isaac 资产缓存。需另备与课题组实验相同的完整缓存，保留从 `isaac/` 开始的目录结构。自检在 `lemon_01/` 下校验 `lemon_01.usd`、`lemon_01_base.usd`、`lemon_01_inst.usd`、`lemon_01_inst_base.usd` 四层。对应 SHA-256 见[场景凭据](../src/ambench_harness/x650/scene_evidence.py)的 `LEMON_LAYERS`。若文件存在但摘要不符，请换回对应版本的资产。

只覆盖需要修改的根目录。推荐在项目根目录运行自检和仿真。跨目录运行时，先按上文设置包含项目根目录的绝对 `PYTHONPATH`，并在启动仿真的同一目录执行自检。相对路径的起点取决于入口。

| 设置 | 直接运行批量脚本或模块 | 运行 `scripts/experts/x650/*.sh` 或 `x650_demo.py` |
| --- | --- | --- |
| 自检参数 | `--profile sim` | `--profile sim --demo` |
| `X650_ARC_BUILD`，对应 `--arc-solver` | 调用目录 | 调用目录，父进程先解析求解器位置 |
| `AMBENCH_OBJECTS`、`AIRVLA_ROOT`、`AMBENCH_ASSET_CACHE` 和相对的 `IMAGEIO_FFMPEG_EXE` | 调用目录 | 项目根目录，仿真子进程在那里启动 |

`--demo` 只改变自检的参照目录，不启动仿真。三个场景根目录会展开开头的 `~`。求解器与模型目录请使用 `$HOME`、绝对路径或普通相对路径，带引号的 `"~/…"` 会保留字面量。以下为示例布局，请按存放位置调整。

```bash
export AIRVLA_ROOT="$HOME/datasets/AIR-VLA"
export AMBENCH_ASSET_CACHE="$HOME/ambench_assets"
# 仅在改用完整外部对象目录时启用下一行
# export AMBENCH_OBJECTS="$HOME/datasets/ambench/source/ambench/ambench/assets/objects"
python -B scripts/x650_doctor.py --profile sim --jobs K2 K3
python -B scripts/x650_doctor.py --profile sim
```

省略 `--jobs` 检查全部九项。自检只检查依赖和资源，不解析完整 USD 引用树，不能代替物理仿真。

## 可选功能

| 自检模式 | 还需单独准备 |
| --- | --- |
| `--profile clearance` | 在离线环境安装 `mujoco>=3.2` 与提供 `pxr` 的 `usd-core`。只做[侧向净距诊断](X650_SIDE_CLEARANCE.md)，不替代碰撞力实测。勿在 Kit 环境混装独立 USD |
| `--profile ros` | 先加载 ROS 2 和已编译的 ARC 消息工作区，包含 `rclpy`、标准消息、`arcmsgs` 及源码内的 `arc_x650`。发布时钟另需 `rosgraph_msgs`。该自检检查当前解释器，统一入口在独立的 ROS 环境运行控制节点，详见[ROS 接口](X650_ROS.md) |
| `--profile vlm` | 在模型进程所用的 Python 中准备 PyTorch、支持 Qwen3-VL 的 Transformers、Pillow 与本地完整权重，`X650_VLM_MODEL` 指向模型目录。自检只看配置、分词文件和权重文件是否存在，不校验每个分片。详见[恢复实验](X650_RECOVERY_VLM.md) |

## 在仿真器中核对物体质量与惯量

[独立诊断](../src/ambench_harness/x650/props_check.py)需要 Linux 上真实的 Isaac Lab、PhysX、渲染和对应的场景资产。它复用标准机器人导入、初始姿态、工位和摄像机配置，在初始化完成后、稳定段开始前读取各物体的运行时属性。没有控制指令、抓取、录像或得分，省去 acados 构建与 `--arc-solver`。上文 `--profile sim` 是整批仿真的前置检查，若只运行此项，可单独核对场景和 Isaac 环境。

```bash
D="$(mktemp -d)"
python -m ambench_harness.x650.props_check \
  --jobs K1 K2 K3 A1 A2 A3 I1 I2 I3 --seed 301 \
  --kit-root "$D/kit" --output "$D/props"
```

各任务用独立 Kit 进程，串行复用缓存。检查器只读物体属性，允许在新目录产生导入的 USD、日志和报告，不编辑源资产。每项的 `props.json` 留存组合后的 USD 属性、子对象的覆盖值、单位、缩放、包围盒以及 PhysX 实际质量、局部质心位姿和 3×3 惯量张量。USD 的 `principalAxes` 按实部在前导出。PhysX 的 `physx_local_com_pose` 原样保留接口传回的七个数，前三个为位置，四元数部分只查范数。使用姿态前应确认对应版本的分量顺序。总表 `summary.json` 汇集全部对象和异常标记，原始 Kit 日志及生成的 USD 可能带有机器路径，分享前单独检查。

- 完整九任务应有 12 个任务目标、14 个受保护果实及 K3 滑门，共 27 个对象记录。其中 A2 检查一颗目标和八颗青果，A3 检查三颗目标和六颗青果，I3 分别检查旧灯和新灯。由代码产生的装饰果实不属于动态目标。
- `complete` 和退出码 0 仅表示所有选定任务的读数完整，异常另看 `flagged_objects` 及每个对象的 `flags`。导入失败、对象缺失或读数不可用时保留其他任务的结果，查看 `errors` 和对应任务的 `kit.log`。
- 以质量 m 和可见几何与碰撞几何合并后的世界包围盒对角线 D 为参考。若全部质量都在该盒内，最大主惯量不应超过 mD²。报告列出主惯量、最大回转半径、上界及比值，同时检查张量对称性、正定性、主惯量三角关系、质心旋转与显式根质量。包围盒上界很宽，只能筛查显著过大的惯量。没有标记也不能证明质量分布、接触或材质正确。

**如何核对来源。** 三个厨房任务从 AIR-VLA 原场景引用食品罐，需核对原始 USD 及导入值。A1、A2、A3 在根节点指定 0.050 kg，但引用的 SimReady 网格可能另有惯量或质心设置，需检查变体和最终 PhysX 读数。仅从源码或历史质量记录无法确定这两类物体的实际惯量。K2、K3 参考柜罐的 USD 显式声明 0.005 kg 和三个 0.01 kg·m² 的主惯量，若引擎保留该值应触发量级告警，不能从声明直接推断实际采用值。

I1 由 72×45×48 mm、0.080 kg 的盒体生成，没有手填主惯量。按均匀实体盒计算，局部三轴应约为 (2.886, 4.992, 4.806) × 10⁻⁵ kg·m²。Mac 上在内存重建 I2 和 I3 的灯具 USD，各灯为 0.085 kg、四个启用碰撞的基元，仅显式指定质量。按各基元等密度相加并折算至质心，参考值约为 (2.07, 4.56, 4.67) × 10⁻⁵ kg·m²。灯罩与壳体有重叠，该估计仅用于检查数量级。这些是几何与源码核对，服务器实际值以运行时报告为准。
