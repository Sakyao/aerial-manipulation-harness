# 在统一入口切换上层策略

两套基准都通过 `scripts/evaluate.sh --policy ...` 选择策略。`harness`
是默认策略，使用 VLM、Skills、Tools 和现有 MPC。加入的策略入口均使用
当前仓库的 Isaac Sim 6.1 / Isaac Lab 3 运行环境。

| 基准 | 策略 | 模型来源 | 执行与判分 |
| --- | --- | --- | --- |
| AM-Bench | `harness` | Qwen 检查点或已运行的 VLM 服务 | 环境配置的机器人和控制器，AM-Bench 判分 |
| AM-Bench | `act` | `--checkpoint` 指向 LeRobot 的 `pretrained_model` 或包含它的 checkpoint 目录 | 作者的 ACT 评测器，使用同一环境与判分 |
| AM-Bench | `diffusion_policy` | `--checkpoint` 指向训练权重文件 | 作者的 Diffusion Policy 评测器，使用同一环境与判分 |
| AM-Bench | `openpi` | `--policy-url` 指向兼容的 π₀ / π₀.₅ 服务 | 作者的 OpenPI 评测器，使用同一环境与判分 |
| AIR-VLA | `harness` | Qwen 或已运行的 VLM 服务 | 8 维末端目标、所选本体的 MPC、`airvla_amg_physical_v1` |
| AIR-VLA | `openpi` | `--policy-url` 指向 8 维 AIR-VLA 末端策略服务 | 与上一行共用本体、MPC、场景和物理判分 |
| AIR-VLA | `airvla_vla` | `--policy-url` 指向原版 12 维动作服务 | 原版动作执行方式和评分器，通过 6.1 兼容层运行 |

## AM-Bench 同环境对比

两组选择同一个环境配置、任务和种子。以下命令使用 FAHexa 和全身 MPC。
如果检查点训练时采用 `FAHexa-Abs-PID` 等其他配置，可以显式指定
`--env-profile`，并给对照组使用相同配置。

```bash
./scripts/evaluate.sh --benchmark ambench --env-profile FAHexa-Abs-MPC \
  --tasks PressButton --seeds 101 102 --policy harness --model Qwen3-VL-8B-Instruct
./scripts/evaluate.sh --benchmark ambench --env-profile FAHexa-Abs-MPC \
  --tasks PressButton --seeds 101 102 --policy openpi \
  --policy-url ws://127.0.0.1:8000 --policy-id pi05
```

换 ACT 或 Diffusion Policy 时，改成 `--policy act --checkpoint 路径`
或 `--policy diffusion_policy --checkpoint 路径`。检查点的状态、相机、
控制频率和动作语义都应与环境匹配。`--policy-id` 是记录名称，服务本身
决定加载的模型。OpenPI 的动作预测频率可在配置的
`policy_options.target_hz` 指定。

AM-Bench 的 `episode_length_s` 可在 JSON 实验配置中设置，两种策略都读取
该值。严格比较策略时，应同时记录每种策略实际使用的传感器。Harness
使用深度图而基线只接收 RGB 时，两组的感知输入也存在差异。

## AIR-VLA 两种 VLA 接法

需要固定本体和 MPC 时，选择 `--policy openpi`。模型服务使用这套仓库的
相机和 EE8 协议，可以和 `--policy harness` 对照。同样的选项适用于
`quad_panda` 和 `amg`。

```bash
./scripts/evaluate.sh --benchmark air-vla --robot quad_panda --policy harness \
  --model Qwen3-VL-8B-Instruct
./scripts/evaluate.sh --benchmark air-vla --robot quad_panda --policy openpi \
  --policy-url ws://127.0.0.1:8000 --policy-id panda-ee8
```

EE8 服务使用 OpenPI WebSocket 消息格式，可在服务元数据声明
`action_semantics=airvla_ee_absolute`。请求含 `prompt`、两路
`images.front` 和 `images.wrist`（CHW RGB）以及 8 维 `state`
（世界坐标下的工具点 XYZ、WXYZ、实测两指总开口，以米计）。
响应的 `actions` 为 `[H,8]`，每行是世界坐标下的工具点 XYZ、WXYZ
和 `[-1,1]` 夹爪请求。运行器以 10 Hz 消费动作序列。当前这一路向
OpenPI 发送 RGB，Harness 的几何工具还可以读取深度。

需要运行作者的 12 维控制链路时，选择 `--policy airvla_vla`。

```bash
./scripts/evaluate.sh --benchmark air-vla --robot quad_panda --policy airvla_vla \
  --policy-url ws://127.0.0.1:8000 --policy-id airvla-original
```

这个分支保留作者的 12 维协议、机体位姿更新、Panda 关节指令和评分器。
任务从同一张本地 AIR-VLA 任务表选取，场景从已链接的原始 USD 目录读取。
结果标为 `airvla_original`，与 MPC 路线的物理判分分别记录。原评分器
用抽屉位移检查开启，缺少关闭判据。因此 12 维路线的 `--all-tasks` 将一条
需要关抽屉的任务记录在 `unscored_tasks`，其余 29 条进入计划。物理判分
路线仍调度完整的 30 条。

## 依赖、预检与输出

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
