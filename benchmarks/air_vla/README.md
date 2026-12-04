# AIR-VLA / AMG 空中机械臂

本目录包含三个本地化场景、AMG 下挂机械臂适配，以及原 AIR-VLA 四旋翼 + Panda 的独立适配入口。两种本体使用共同任务配置与物理判定器，输出目录分开。

## 目录

| 路径 | 内容 |
| --- | --- |
| `scripts/amg_airvla/` | 运动学、两种本体的控制适配、专家、状态读取、稳定检查、录像 |
| `scripts/experts_30/` | 30 项公开任务的独立专家入口 |
| `scripts/amg_expert_tasks_30.json` | 30 项任务配置，统一初始姿态与同场景起点 |
| `scripts/amg_tasks.json` | 三场景基础验证配置 |
| `scripts/vla_evaluator_final.py` | 当前 AMG 调用的评分器，以及本地推理接口 |
| `scripts/vla_evaluator.py` | GitHub 原版评分标准的参考文件 |
| `environments/` | 三个原始场景，相对路径引用本地资产 |
| `isaac_assets/` | 场景依赖的本地模型、材质和纹理 |
| `amg_generated/` | 本地化场景、AMG 上下挂资产及原生四旋翼 + Panda 资产 |
| `third_party/amg/` | 保留的 AMG 原始核心代码 |
| `tests/` | 适配与控制回归检查 |
| `docs/` | 论文任务、场景对应、适配说明与使用指南 |
| `expert_videos_airvla_mpc_30/successful/` | 四旋翼 + Panda 全身 MPC 新示范，按实际物理验收收录 |
| `expert_videos_30/successful/` | 与这 30 段录像对齐的独立轨迹及验收结果，不依赖旧批次目录 |
| `.tools/model-cache/` | 原 AIR-VLA 模型推理需要的 tokenizer；安装缓存已移除 |

## 运行 AMG 专家

使用已经安装 Isaac Sim 6.1、Isaac Lab 3、CasADi、acados 的 Python 环境。该环境与原 AIR-VLA README 的 Isaac Sim 5 安装方式不同。下列命令均从仓库根目录执行：

```bash
source scripts/amg_env.sh
python scripts/run_amg.py --scene all --tasks-json scripts/amg_expert_tasks_30.json --check
python scripts/experts_30/object/open_the_top_drawer_of_the_cabinet.py --video --output expert_videos_30
```

已有成功记录默认跳过；显式加 `--force` 才重新执行。`amg_env.sh` 优先使用 `ACADOS_SOURCE_DIR`，也支持 `third_party/acados` 或相邻 `wrj/acados`。其他机器需先安装对应依赖；本目录不包含 Isaac Sim 或完整 Python 环境。

```bash
python scripts/collect_experts_30.py
python scripts/verify_expert_trajectories.py --report expert_videos_30/aligned_trajectory_validation.json
python scripts/collect_expert_videos_30.py --recheck
python -m pytest -q tests
```

[成功示范索引](expert_videos_30/TRAJECTORIES.md) · [视频索引](expert_videos_30/TRAJECTORIES.md) · [总体说明](docs/AIR_VLA_AMG_SUMMARY.md) · [附录 D 任务](docs/AIR_VLA_APPENDIX_D_TASKS.md) · [训练数据场景对应](docs/AIR_VLA_TASK_SCENE_MAPPING.md) · [AMG 运行说明](docs/AMG_ADAPTER.md)。

专家为固定布局的真值控制器，不是视觉策略成功率评测。动作是 AMG 世界坐标系末端 XYZ、WXYZ 四元数和夹爪组成的 8 维参考，不等同原 Panda 的 12 维动作。现有 AMG 成功集为 `expert_videos_30/successful/`：每项的视频与轨迹来自同一次执行。原生四旋翼使用独立输出目录。原始历史路径仅作为 provenance，不是运行依赖。

AMG 数据仅保留一套：30 项成功轨迹与录像均在 `expert_videos_30/successful/`。其他执行轨迹、额外复验数据和重复视频已删除；历史报告保留其原验收含义，不能当作当前执行的测量值。

首次使用请从 [文档导航](docs/README.md) 开始。

新运行的 `success` 和 `physical_verification.success` 来自统一任务判定器；原评分见 `legacy_success` 与 `legacy_scores`。详情见 [任务验收说明](docs/TASK_EVALUATION.md)。

原 AIR-VLA 四旋翼 + Panda 使用 `--robot airvla`，由统一全身 MPC 优化四个旋翼推力与七关节力矩；控制方法、仿真参数和运行方式见 [原生本体适配说明](docs/AIRVLA_NATIVE_ADAPTER.md)。30 项任务入口已接通，实际成功数量请以输出目录验收结果为准。
