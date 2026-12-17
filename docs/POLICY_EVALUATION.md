# 在统一入口切换上层策略

两套基准都通过 `scripts/evaluate.sh --high-level ...` 选择策略。`harness`
是默认策略，使用 VLM、Skills、Tools 和所选环境的控制器。加入的策略入口均使用
当前仓库的 Isaac Sim 6.1 / Isaac Lab 3 运行环境。

| 基准 | 策略 | 模型来源 | 执行与判分 |
| --- | --- | --- | --- |
| AM-Bench | `harness` | Qwen 检查点或已运行的 VLM 服务 | 环境配置的机器人和控制器，AM-Bench 判分 |
| AM-Bench | `act` | `--checkpoint` 指向 LeRobot 的 `pretrained_model` 或包含它的 checkpoint 目录 | 作者的 ACT 评测器，使用同一环境与判分 |
| AM-Bench | `diffusion_policy` | `--checkpoint` 指向训练权重文件 | 作者的 Diffusion Policy 评测器，使用同一环境与判分 |
| AM-Bench | `openpi` | `--policy-url` 指向兼容的 π₀ / π₀.₅ 服务 | 作者的 OpenPI 评测器，使用同一环境与判分 |
| AIR-VLA | `harness` | Qwen 或已运行的 VLM 服务 | 8 维末端目标、所选本体的 MPC、`airvla_amg_physical_v1` |
| AIR-VLA | `openpi` | `--policy-url` 指向兼容末端协议的服务，或通过适配器接入微调 AIR-VLA π₀.₅ | 与上一行共用本体、MPC、场景和物理判分 |
| AIR-VLA | `airvla_vla` | `--policy-url` 指向原版 12 维动作服务 | 原版动作执行方式和评分器，通过 6.1 兼容层运行 |

## AM-Bench Table II paired evaluation

一键启动同一套 AM-Bench 任务设置下的 Harness 与 OpenPI VLA。每组默认
12 项任务，每项 30 轮。基准本体采用原版 FA-Hexa，控制链是 IK–PID，
策略动作频率 20 Hz，两组接收 384×384 腕部 RGB 和末端／夹爪状态。
保留任务自带的随机化、时限和原版判据，采用默认关闭的外加扰动设置。
[论文第 4.1 节及附录 B.2](https://arxiv.org/html/2609.00641v1#S4.SS1)

```bash
./scripts/compare-table2.sh --dry-run
./scripts/compare-table2.sh --vla-url ws://127.0.0.1:8000 \
  --vla-id pi05-my-checkpoint \
  --depth-model /home/datasets/models/Depth-Anything-V2-Metric-Indoor-Small-hf
```

OpenPI 服务加载与 AM-Bench 末端动作及状态字段兼容的 π₀ 或 π₀.₅ 检查点。
`--vla-id` 记录服务实际使用的检查点身份。Harness 默认通过现有启动器加载
Qwen3-VL-8B-Instruct，也可用 `--use-vlm-service` 配合已运行的 VLM 服务。
腕视 Harness 从 RGB 估计米制深度，使用本地的
[Depth Anything V2 室内米制模型](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)。
两组都屏蔽前视和 Isaac 深度。Harness 使用腕部标定及相机安装位姿进行反投影。
预设关闭录像和抓姿导出，普通评测入口仍可使用前视和仿真深度。

两组固定同一组种子、任务、指令和环境，使用同一套末端目标插值方法。
OpenPI 保留原版评估器默认每次执行 8 个动作再推理，依赖服务按兼容的
末端动作协议导出。当前仓库发布的原版语言指令表缺 NDT，因此两组共用
Harness 里的 NDT 指令，并在 `comparison.json` 标明来源。种子序列
是本地配对选择，论文未公开逐回合种子。运行基于仓库已移植到
Isaac Sim 6.1 / Isaac Lab 3.0 的基准。上述设置用于同协议对照，
使用自有检查点时，成绩应以本次实际运行结果为准。

`--tasks PressButton --repeats 1` 可先做冒烟。输出根目录下，
`harness/` 和 `vla/` 各自保留原始结果、阶段报告和运行配置。
`comparison.json` 记录约定和经过核对的结果，整任务成功率按任务宏平均，
子任务完成率仅对提供中间判据的任务宏平均。回合缺失、基础设施失败或
运行时环境不一致时，命令以失败退出。

## 选择相机与深度来源

普通评测可用 `--cameras wrist`、`--cameras wrist front`，或者 Harness 的
`--cameras front`。Harness 可用 `--depth-source sensor` 读取仿真深度，
也可用 `--depth-source estimated --depth-model DIR` 从选定的 RGB 图估深度。
当前几何 Harness 依赖米制深度。学习策略的现有 RGB 接口使用 `none`，
OpenPI 可以选择腕视或腕视加前视，模型服务需与所选输入兼容。
ACT 和 Diffusion Policy 由检查点声明所需相机，实际列表记录在逐回合结果中。AIR-VLA 原版 12D 保留四路输入。
录像相机单独配置，录像画面仅在同时选作策略输入时才进入策略。

```bash
./scripts/evaluate.sh --benchmark ambench --tasks PressButton --repeats 1 \
  --high-level harness --cameras wrist front --depth-source sensor --dry-run

./scripts/compare-table2.sh --harness-cameras wrist front --harness-depth-source sensor \
  --tasks PressButton --repeats 1 --dry-run
```

对照入口的 `--cameras` 同时设置两组，`--harness-cameras` 和 `--vla-cameras`
可以分别覆盖。上例只给 Harness 增加前视与传感器深度，报告会将它标为
观测配置不同的对照。保留两组默认腕视时，报告仍标出 Harness 额外使用的
米制深度模型。

每组的 `manifest.json` 中，`resources` 列出策略相机、深度来源、权重、
工具输入和外部程序。工具列表描述本轮配置可用的方法，实际调用见
`tool_events.jsonl`。插件方法可在 JSON 配置的 `method_resources` 下声明
所需输入与依赖，例如地图、轨迹规划服务或检查点。该字段用于记录来源，
方法实现负责连接并检查资源。

## AM-Bench 同环境对比

两组选择同一个环境配置、任务和种子。以下命令使用 FAHexa 和全身 MPC。
如果检查点训练时采用 `FAHexa-Abs-PID` 等其他配置，可以显式指定
`--env-profile`，并给对照组使用相同配置。

```bash
./scripts/evaluate.sh --benchmark ambench --env-profile FAHexa-Abs-MPC \
  --tasks PressButton --seeds 101 102 --high-level harness --model Qwen3-VL-8B-Instruct
./scripts/evaluate.sh --benchmark ambench --env-profile FAHexa-Abs-MPC \
  --tasks PressButton --seeds 101 102 --high-level openpi \
  --policy-url ws://127.0.0.1:8000 --policy-id pi05
```

换 ACT 或 Diffusion Policy 时，改成 `--high-level act --checkpoint 路径`
或 `--high-level diffusion_policy --checkpoint 路径`。检查点的状态、相机、
控制频率和动作语义都应与环境匹配。`--policy-id` 是记录名称，服务本身
决定加载的模型。OpenPI 的动作预测频率可在配置的
`policy_options.target_hz` 指定。

AM-Bench 的 `episode_length_s` 可在 JSON 实验配置中设置，两种策略都读取
该值。严格比较策略时，应同时记录每种策略实际使用的传感器。Harness
使用深度图而基线只接收 RGB 时，两组的感知输入也存在差异。

## VLA 动作接口

零样本与微调使用各自基准的同一套观测和动作协议。模型服务声明 checkpoint 身份，
评测记录所用权重。训练、服务和同场景对照的命令见 [VLA 训练与服务](VLA_TRAINING.md)。

| 基准 | 模型输入 | 接入 MPC 的动作 |
| --- | --- | --- |
| AIR-VLA | 四路 224×224 RGB、7 个 Panda 关节角、单指位置及文本 | 输出 `50×12`。每轮消费前 5 步，在 20 Hz 以实测机体位姿为起点积分世界位移和偏航，将其与绝对关节目标通过正运动学换成 EE8。 |
| AM-Bench | 腕视 RGB、实测末端状态和文本 | OpenPI 服务按 AM-Bench 的末端局部相对协议反归一化和解码，评测端收到绝对 EE8，按原生插值执行。 |

EE8 包含末端 XYZ、WXYZ 四元数和归一化夹爪请求。AIR-VLA 的 `--high-level openpi`
自动选择 Panda 的混合动作协议，使用 `--platform quad_panda --controller mpc`。
`airvla_vla` 保留原版 12 维直执行评分路线，使用它自身的控制和评分。原版未定义抽屉关闭
判据，所以全目录把该任务列入 `unscored_tasks`，其余 29 条进入计划。

## 抓姿后端与依赖

完整任务入口 `scripts/evaluate.sh --method grasp_pose=...` 读取 Skill 的定位结果。抓取对照入口 [evaluate-grasps.sh](../scripts/evaluate-grasps.sh) 按 `--methods` 列表对同一参考初态逐一独立复位。评测器使用腕视仿真深度和目标实例掩码，每轮只执行一次抓取。方法原理、权重下载、坐标转换与局限见[五种方法](GRASP_METHODS.md)，实验版本与结果见[最终归档](GRASP_FINAL.md)、[原始 200 回合](GRASP_200.md)和[三方法补测](GRASP_120.md)。

### 选择场景、种子和方法

从仓库根目录运行。`--dry-run` 只打印计划。实际执行时去掉该参数，指定尚不存在的 `--output-dir`。需要选择 GPU 时将 `--gpu N` 放在所有参数之前。若已设置 `CUDA_VISIBLE_DEVICES`，直接使用该环境。

| 任务 | `--config` | `--cases` |
| --- | --- | --- |
| 柠檬，FA-Hexa + MPC | [ambench-lemon-grasp.json](../configs/ambench-lemon-grasp.json) | [grasp-lemon-cases.json](../configs/grasp-lemon-cases.json) |
| 肉罐，Quad Panda + MPC | [air-vla.json](../configs/air-vla.json) | [grasp-meat-can-seeded.json](../configs/grasp-meat-can-seeded.json) |

例如只选择肉罐的 seed 107 和 GG-CNN。`seeds` 属于案例文件，`--case-limit N` 取前 N 个初态。下例生成临时案例，不覆盖仓库配置。切换柠檬时同时替换上表两条路径。

```bash
cases=$(mktemp)
python3 -c 'import json,sys; spec=json.load(open(sys.argv[1])); spec["seeds"]=[107]; print(json.dumps(spec))' configs/grasp-meat-can-seeded.json > "$cases"
./scripts/evaluate-grasps.sh --config configs/air-vla.json --cases "$cases" \
  --methods ggcnn --crop-mode target_center --planar-reference contact_center \
  --output-dir runs/meat-107 --video --dry-run
```

### 复核五方法完整计划

以下命令适合检查五种方法的单次调用。全局位置模式与分组补测不同，复现旧版需检出冻结提交 `7d711d9`。以下 Bash 命令对应 2 个场景 × 20 个种子 × 5 种方法。归档机使用 `REF_ROOT` 复用 40 份已校验观测。新环境若需自行采集参考数据，可省略两条命令中的 `--references-from` 及其路径。只采集初态用 `--references-only`。新采集数据需另记观测哈希。

```bash
REF_ROOT=/home/datasets/sjs-grasp-final-200-mNx2Ws/refs
common=(--methods geometry ggcnn grconvnet_v2 gpd graspgen --video
        --planar-reference contact_center --crop-mode target_center --dry-run)
./scripts/evaluate-grasps.sh --config configs/ambench-lemon-grasp.json \
  --cases configs/grasp-lemon-cases.json --references-from "$REF_ROOT/lemon" \
  --output-dir runs/paired-lemon "${common[@]}"
./scripts/evaluate-grasps.sh --config configs/air-vla.json \
  --cases configs/grasp-meat-can-seeded.json --references-from "$REF_ROOT/meat-can" \
  --output-dir runs/paired-meat "${common[@]}"
```

省略 `--methods` 时默认仅运行 `geometry gpd ggcnn`。AIR-VLA 的默认 [grasp-cases.json](../configs/grasp-cases.json) 是另一组桌面案例。`grasp-meat-can-scene-approach.json` 保留从场景起点执行准备动作的对照，`grasp-meat-can-vla-scene-reset.json` 用于 VLA 场景复位。五方法实验显式使用上表的案例文件。

### 冻结版平面抓取评测

执行代码 `5e15912`。以下命令预览两个场景的 80 次计划，实际运行时移除 `--dry-run` 并使用新输出目录。复用同种子的腕视 RGB、GT Depth、Oracle Mask 和参考初态。保留 MPC、18 s 预算及单次抓取判据。Geometry-Search、GPD 与 GraspGen 走位置抵近，版本及实际运行配置见[最终归档](GRASP_FINAL.md)。

```bash
REF_ROOT=/home/datasets/sjs-grasp-final-200-mNx2Ws/refs
for scene in lemon meat-can; do
  if [[ $scene == lemon ]]; then
    cfg=ambench-lemon-grasp
    cases=grasp-lemon-cases
  else
    cfg=air-vla
    cases=grasp-meat-can-seeded
  fi
  shared=(--config "configs/$cfg.json" --cases "configs/$cases.json"
          --planar-reference contact_center --crop-mode target_center --video
          --references-from "$REF_ROOT/$scene" --dry-run)
  ./scripts/evaluate-grasps.sh "${shared[@]}" --methods ggcnn grconvnet_v2 \
    --approach force_guarded --closure-check position_or_contact \
    --output-dir "runs/$scene-planar"
done
```

### 执行层开关

命令行参数与配置中的 `grasp_execution` 对应，实际值见 `manifest.json`。最终平面组指 GG-CNN 与 GR-ConvNet v2。另三种方法保持位置抵近、常规闭爪和原朝向配置。GraspGen 的过滤开关单列在表后。各方法的版本和成绩见[最终归档](GRASP_FINAL.md)。

| 命令行参数 | 默认 | 原 200 回合 | 最终平面组 | 可用对照 |
| --- | --- | --- | --- | --- |
| `--planar-reference` | `reference_surface` | `contact_center` | `contact_center` | 用 GG-CNN 和 GR-ConvNet v2 的夹持面中心对齐可见表面 |
| `--closure-check` | `legacy` | `legacy` | `position_or_contact` | `measured_contact_region` 同时核验实测指尖、轴向、横向、姿态和速度 |
| `--orientation` | `legacy` | `legacy` | `legacy` | `symmetric_feasible` 校验等价方向及局部扫掠 |
| `--self-filter` | `legacy` | `legacy` | `legacy` | `raw` 保留全场景，`robot_geometry` 用本体几何保守排除自身点 |
| `--approach` | `position` | `position` | `force_guarded` | `force_guarded` 启用低速抵近、接触锁存和过载保护。原严格模式在接触后继续检查计划深入量。最终两种平面方法显式配合 `--closure-check position_or_contact`，轴向接触可替代到位判定 |
| `--grconvnet-collision` | `off` | `reject` | `off` | 配合 `contact_center` 时，`reject` 拒绝最终手爪凸包内有非目标场景点的抓姿 |

- `--geometry-ranking deepest|support` 切换深入排序。旧深度差法为独立的 `--methods geometry_depth_difference`。
- `--crop-mode target_center|image_center` 覆盖两个平面后端的 `crop_mode`。本轮为 `target_center`。目标裁剪依赖掩码。仅检测框路线可选 `image_center`。配对入口默认保存裁剪证据，可用 `--no-crop-artifacts` 关闭。
- `backends.grconvnet_v2.projection_depth` 默认 `surface`。使用 `baxter` 时必须选择 `reference_surface`，避免叠加补偿。
- `backends.gpd.hand_geometry` 固定为 `robot`。`backends.graspgen.filter_collisions` 默认关闭，原 200 回合为 `true`。开启时仍使用 20 mm 间距。入口按后端配置解析相对路径，模型文件和外部源码需另行准备。
- 接触校准见 [calibrate-grasp-contact.py](../scripts/calibrate-grasp-contact.py) 和 [contact_guard.py](../src/ambench_harness/tools/contact_guard.py)。最终版 `position_or_contact` 在常规到位或轴向接触后结束抵近。GG-CNN 等待 0.10 s，GR-ConvNet v2 不额外等待。闭爪后仍检查掌部和腕部，停止使用抵近轴向过载判据。[阈值与诊断说明](GRASP_METHODS.md#平面抓取的停靠与闭爪)。同名开关在历史版本 `b44a5b4` 中含额外闭爪否决，复现实验必须同时指定代码版本。

### 抓取结果与核查

`report.md` 和 `results.json` 记录有效配对、候选、闭爪、撤离或抬升、成功及失败原因。基础设施错误、初态不一致和无效参考需单列，正常的 `no_grasp` 计失败。归档清单按全部计划回合统计。

- `<case>/reference/` 保存共享观测 `observation.npz`、腕视图与目标掩码。复用时校验案例定义和任务目录指纹。
- `<case>/<method>/` 保存 `request.json`、`worker.log`、`grasp.json` 及可选录像。`diagnostics.selected_grasp` 对应计划，`at_close` 对应首次闭爪指令前实测。未闭爪时可核查已完成航点和拒绝原因。
- 平面后端 `grasp_crops/` 下保存原图、裁剪区域、掩码、网络输入、质量图和首选矩形。`network_arrays.npz` 保存精确数组，`diagnostics.planar_grasp` 保存映射和目标归属。黄色框为窗口，青色点为目标质心，绿/红矩形分别对应归属通过/失败。

### VLA 抓取评测方法

| 基准 | 零样本 | 微调 | 共用适配器 |
| --- | --- | --- | --- |
| AIR-VLA 肉罐 | `pi05_zero_shot_airvla` | `pi05_airvla_meat` | [airvla_ee_policy.py](../src/ambench_harness/adapters/airvla_ee_policy.py) |
| AM-Bench 柠檬 | `pi05_zero_shot_ambench_ee` | `pi05_ambench_lemon` | [ambench_ee_policy.py](../src/ambench_harness/adapters/ambench_ee_policy.py) |

旧肉罐零样本结果使用了 DROID 协议。新评测方法有独立名称，历史结果按原协议解释。
启用的相机、动作表示、归一化文件和权重身份应随对照结果一起保存。

### GPD 导出器

当前 `gpd` 使用论文式 (1)，运行还需下面的 IKFast 和 OpenRAVE 环境。旧五方法结果保留历史版本，不能用当前同名入口直接复现。

Use the [upstream GPD project](https://github.com/atenpas/gpd) and its
classifier weights. The exporter passes RGB-D points and target samples to
GPD and emits scores and poses.

```bash
git clone https://github.com/atenpas/gpd.git external/gpd
git -C external/gpd apply "$PWD/integrations/gpd/modern-toolchain.patch"
cmake -S integrations/gpd -B external/gpd-build -DGPD_SOURCE="$PWD/external/gpd"
cmake --build external/gpd-build --target ambench-gpd -j2
```

### graspmolmo

M2T2 + GraspMolmo 与其他方法共用场景配置。完整任务用当前 Harness 指令，独立评测用柠檬基准指令或 AIR-VLA 任务目录中的原始命令。支持 FA-Hexa 和 Quad Panda，使用默认抓取执行选项。

当前服务器可直接指定已验证的本地模型目录。该目录下的 `env.sh` 在独立子进程执行，只使用可信安装。其 Python 环境需包含 CUDA、PyTorch、PointNet2 扩展、Transformers、Accelerate 和两份上游源码。工作目录应有 `M2T2-master/config.yaml`、`m2t2/m2t2.pth` 和 `GraspMolmo/`（[allenai/GraspMolmo](https://huggingface.co/allenai/GraspMolmo/tree/9aa184d698ffc41382524875f0c585e7499c62f5)）。保留权重精度，按显存余量将部分模型放到 CPU。每次在线调用都加载模型，注意显存和进程超时。

```bash
export GRASPMOLMO_ROOT=/home/datasets/sjs-graspmolmo-20261214
./scripts/evaluate.sh --platform fa_hexa --tasks LemonHarvesting --repeats 1 \
  --method grasp_pose=graspmolmo --output-dir runs/gm-task --dry-run
./scripts/evaluate-grasps.sh --config configs/air-vla.json \
  --cases configs/grasp-meat-can-seeded.json --methods graspmolmo --case-limit 1 --dry-run
./scripts/evaluate-grasps.sh --config configs/ambench-lemon-grasp.json \
  --cases configs/grasp-lemon-cases.json --methods graspmolmo --case-limit 1 \
  --references-from /home/datasets/sjs-grasp-final-200-mNx2Ws/refs/lemon \
  --graspmolmo-choices "$GRASPMOLMO_ROOT/mpc40/choices" --dry-run
```

前两条评测命令预览在线调用。最后一条预览冻结回放，仅限独立抓取评测。实际运行时去掉 `--dry-run`，指定新的 `--output-dir`。回放在 `*-<seed>.json` 中按种子、观测 SHA256 和任务指令精确匹配唯一记录，缺失或重复即报错。清单区分 live 与 replay，回放耗时不能作为模型推理耗时。

## LemonHarvesting with and without SAM2

Both groups use AM-Bench, FA-Hexa, IK–PID, Harness, Grounding DINO and GPD.
Each plans one LemonHarvesting rollout with seed 0. Only the segmentation
method changes.

**Box and depth**

```bash
./scripts/evaluate.sh --benchmark ambench \
  --platform fa_hexa --controller ik_pid --high-level harness \
  --tasks LemonHarvesting --repeats 1 \
  --method detection=grounding_dino \
  --method segmentation=none \
  --method grasp_pose=gpd \
  --dry-run
```

**SAM2 mask and depth**

```bash
./scripts/evaluate.sh --benchmark ambench \
  --platform fa_hexa --controller ik_pid --high-level harness \
  --tasks LemonHarvesting --repeats 1 \
  --method detection=grounding_dino \
  --method segmentation=sam2 \
  --method grasp_pose=gpd \
  --dry-run
```

The commands print each plan's output directory. Remove `--dry-run` to launch
the simulation with the configured VLM, or add the same `--model` to both
commands to start a local Qwen checkpoint. After a run, compare
`stage_dashboard.md` for detection, segmentation, localization and grasping,
and `eval_summary.json` for the final task result.

## Harness 五阶段与主动搜索

`workflow.yaml` 定义 Skill 的工具步骤及恢复分支。`stage_report.py` 的
`PHASES` 将执行证据归到五个主阶段。一个阶段可以包含多个工具，
同一个工具也可以提供多个阶段的证据。例如 `grasp` 同时留下抵近路点、
抓取执行和夹宽核验记录。

| 主阶段 | 报告中的证据 |
| --- | --- |
| 建图与搜索 | 当前记录局部换视角的尝试方向、到位次数和选视角方法 |
| 识别、分割与三维定位 | 检测框、掩码、三维候选及各工具耗时 |
| 导航、抵近与对齐 | 抓取前抵近和释放后撤离路点的完成情况 |
| 抓取或接触操作 | 抓姿候选与选取、抓取执行、摘取、搬运与释放、接触与推动 |
| 核验与恢复 | 实测夹宽、首次定位失败后的重定位结果 |

该阶段可覆盖任务前的探索建图、复用地图以及任务中的目标搜索。当前版本已接入局部换视角，建图和基于地图的搜索待接入。

取放 Skill 的物体和目的地定位都可以通过 `on_miss: search` 触发同回合
恢复。搜索以首次定位失败时的腕视为基准，生成最多四个候选方向。到位后
重新调用同一定位工具，物体和目的地各自记录已试方向。
`search=none` 是默认对照，`search=coverage` 由覆盖规则选视角，
`search=vlm_viewpoint` 由模型优先选有线索的方向，不确定时用覆盖规则。
当前范围是末端位置附近的换视角。

比较搜索时固定任务、初态、VLM、相机、检测、分割、抓取方法和控制器。
`stage_dashboard.md` 显示视角到位和重定位结果，`stage_results.json` 和
`tool_events.jsonl` 保留逐次记录。重定位完成表示得到了可用三维候选。
确认找对物体需要独立标注，整任务是否成功以 `eval_summary.json` 的
基准判分为准。按物体和目的地分别统计恢复时，以首次定位失败并触发搜索
的次数为分母。整任务成功率仍按全部有效回合统计。

本轮搜索变更通过了 40 项测试，两套基准的三种搜索配置通过
`--dry-run`。Qwen3-VL-2B 服务在合成图上返回了预期视角。
AM-Bench `LemonHarvesting` 和 AIR-VLA 香蕉取放烟测在场景初始化期间
结束，记录为 `infra_error`。目前没有物理回合的搜索恢复率或整任务对照结果。

## 依赖、预检与输出

### 运行环境与输出

- 所有组合都可用 `--dry-run` 生成任务清单。真实运行需要对应服务或检查点。
- OpenPI 路线使用作者的 `openpi_client`。AIR-VLA 12 维路线需要
  `msgpack`、`msgpack-numpy`、`websocket-client` 及环境内的 OpenCV。
  可以将这些运行依赖安装到 `external/native-policy-deps/`。
- ACT 和 Diffusion Policy 使用 [AM-Bench 原版依赖说明](https://ambench.github.io/docs/evaluation/)。
  可把 ACT 和 Diffusion Policy 的额外依赖分别安装到
  `external/native-policy-deps/act/` 和
  `external/native-policy-deps/diffusion_policy/`。LeRobot 0.4.4 使用独立的
  Transformers 4.57 系列依赖。训练权重由使用者提供。
- `manifest.json` 和 `episodes.csv` 记录策略名。逐回合的 `native/`
  保存作者评测器输出，统一报表记录成功判定、耗时和录像。原版策略的
  阶段表使用其原生判据，Harness 专用工具阶段会显示为不适用。
  `worker_wall_seconds` 包含仿真进程启动时间，和评测器记录的回合耗时分别保存。

## 两种 GPD 选择方式

完整任务默认使用 `--method grasp_pose=gpd`，迁移对照用 `--method grasp_pose=gpd_amg`。两者读取同一份 `backends.gpd`，支持 FA-Hexa 与 Quad Panda。初始腕视评测可选择一个或同时指定两个，未显式选择时默认列表只含一个 GPD。其余方法不受影响。见[选择与适配说明](GRASP_METHODS.md#默认-gpd-论文选择)。

```bash
export GPD_OPENRAVE_ROOT=/home/datasets/sjs-grasp-selection-1216
refs=/home/datasets/sjs-grasp-final-200-mNx2Ws/refs
./scripts/evaluate-grasps.sh --config configs/ambench-lemon-grasp.json \
  --methods gpd gpd_amg --cases configs/grasp-lemon-cases.json \
  --references-from "$refs/lemon" --duration 18 --video --output-dir runs/gpd-pair-lemon
./scripts/evaluate-grasps.sh --config configs/air-vla.json \
  --methods gpd gpd_amg --cases configs/grasp-meat-can-seeded.json \
  --references-from "$refs/meat-can" --duration 18 --video --output-dir runs/gpd-pair-meat
```

该变量指向独立编译目录，包含 source、build、env 和 bin。在已配置好的构建目录可用 `bash scripts/gpd-openrave/build.sh` 重新生成旋转求解器及碰撞进程。构建时使用系统 Python 3.10、SymPy、NumPy、G++、[OpenRAVE e76b0b2](https://github.com/rdiankov/openrave/tree/e76b0b2489a3ec2cf8fa044019a1975b446318a7) 的 IKFast、0.174 核心库及 oderave。服务器根目录的 build.sh 和 env.sh 保存该机 CMake 参数和依赖路径。编译时关闭不需要的插件，放宽第三方头文件的 shadow 警告，使用新版 RapidJSON。运行期仍依赖原 GPD、SciPy、USD 和 Coal 的本体几何加载代码。缺少本地二进制或碰撞插件应报错，禁止自动改用数值逆解。

未设置环境变量时使用 `external/gpd-openrave`。启用原生测试请设置上述变量，并执行 `python -m pytest -q tests/test_gpd*.py`。检查每轮 `diagnostics.gpd` 或 `diagnostics.gpd_amg` 的 selected 与 selected_grasp 中的原始索引、对称方向及下发位姿。未选出结果时保留失败原因，不替换为其他选择器。
