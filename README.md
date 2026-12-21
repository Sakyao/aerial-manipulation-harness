# Aerial Manipulation Harness

[中文仓库结构与参数](docs/REPOSITORY_STRUCTURE.md) · [策略对照与阶段评测](docs/POLICY_EVALUATION.md) · [VLA 训练与服务](docs/VLA_TRAINING.md) · [Word 评测指南](docs/EVALUATION_GUIDE.zh-CN.docx)

This repository evaluates aerial manipulation in AM-Bench and AIR-VLA on
Isaac Sim 6.1 and Isaac Lab 3.0. Both benchmarks can run the shared Harness
with a VLM planner, Markdown Skills, and pluggable Tools. Each also exposes
its supported upstream policies and evaluation routes.

```text
scripts/                     Evaluation, paired grasp trials, VLA training and serving
src/ambench_harness/
├── skills/                  Skill descriptions and workflows
├── tools/                   Tool contracts, registration, and shared actions
│   └── backends/            Perception, depth, and grasp algorithm implementations
├── adapters/                Benchmark observations and OpenPI action conversion
├── cli.py                   Episode scheduling and evaluation
├── grasp_eval.py            Paired grasp evaluation
├── table2.py                AM-Bench Table II comparisons
├── report.py                Overall evaluation reports
└── stage_report.py          Stage-level metrics
benchmarks/                  AM-Bench and AIR-VLA tasks and simulation runtimes
platforms/amg/               AMG robot, control, and benchmark integration
training/vla/                OpenPI workflows and AIR-VLA normalization statistics
integrations/gpd/            GPD exporter build and integration
configs/                     Evaluation presets and grasp case specifications
docs/                        Repository, evaluation, and VLA training guides
tests/                       Harness regression tests
```

## Launch evaluations

Run from the checkout. Start with `--dry-run` to write the evaluation plan.
Omit it when the simulator and selected policy or model service are ready.

```bash
./scripts/evaluate.sh --benchmark ambench --platform fa_hexa --controller ik_pid --repeats 1 --dry-run
./scripts/evaluate.sh --benchmark ambench --platform amg --all-tasks --seeds 101 --dry-run
./scripts/evaluate.sh --benchmark air-vla --platform quad_panda --all-tasks --dry-run
./scripts/evaluate.sh --benchmark air-vla --platform amg --all-tasks --dry-run
```

### Choose an experiment

| Option | What it selects |
| --- | --- |
| `--benchmark` | `ambench` or `air-vla`. The full catalogues have 12 and 30 tasks, respectively. |
| `--platform` | The robot. AM-Bench offers `fa_hexa`, `ua_hexa`, `ua_quad`, `omni_hexa`, `ee_only`, and `amg`. AIR-VLA offers `quad_panda` and `amg`. |
| `--controller` | The controller for the selected platform. Standard defaults are `fa_hexa + mpc` and `quad_panda + mpc`. |
| `--high-level` | Defaults to `harness`. AM-Bench also offers `act`, `diffusion_policy`, and `openpi`. AIR-VLA also offers `openpi` and `airvla_vla`. |
| `--tasks`, `--repeats`, `--seeds` | Select tasks and runs. By default, the launcher uses the full catalogue and runs three trials per AM-Bench task or one per AIR-VLA task. AIR-VLA whole-task runs use seeds as repeat IDs for fixed scenes. The separate paired grasp evaluator can sample initial states from a seed list. |
| `--cameras`, `--depth-source` | Choose the observations where the policy supports overrides. Harness supports wrist and front RGB plus sensor or estimated metric depth. |
| `--method` | Select one tool backend per flag. Common keys are `search`, `detection`, `segmentation`, and `grasp_pose`. Use the same keys under `methods` in a JSON preset. |

See the [platform and controller matrix](docs/REPOSITORY_STRUCTURE.md#本体和控制器)
for supported combinations. To hold other factors fixed in a method comparison,
use the same tasks, seeds, platform, controller, observation profile, and policy.

For benchmark-specific policy adapters and optional method comparisons, see
[the evaluation guide](docs/POLICY_EVALUATION.md).

### Record a single AM-Bench trial

The video preset runs `PressButton` at seed 101 and records the front and wrist cameras.

```bash
./scripts/evaluate.sh --benchmark ambench --platform fa_hexa --video \
  --model Qwen3-VL-8B-Instruct
```

## Harness workflow and evaluation phases

The VLM selects a Skill and provides its arguments. The Skill workflow in
`workflow.yaml` schedules tool steps such as `locate`, `grasp`, and `place`.
The five phases below organize the recorded evidence in `stage_report.py`.
A workflow may return to a phase or use several tools in a phase. One tool may
contribute evidence to several phases.

| Evaluation phase | Examples of recorded evidence |
| --- | --- |
| Mapping and search | Requested views, views reached, and viewpoint choice |
| Recognition, segmentation, and 3D localization | Boxes, masks, and usable spatial candidates |
| Navigation, approach, and alignment | Grasp approach and post-release retreat waypoints |
| Grasp or contact manipulation | Grasp candidates, execution, extraction, placement, and contact |
| Verification and recovery | Measured jaw width and relocalization after an initial miss |

The mapping and search phase can include exploration and map construction
before a task, as well as search during execution. The current implementation
records local viewpoint changes. The current navigation evidence covers local
manipulation waypoints. The benchmark judge records whole-task success separately.

## Active wrist search

The acquire-and-place skill can recover from an initial localization miss for
either the object or the destination. Choose `search=none` (default),
`search=coverage` (cover the remaining wrist directions), or
`search=vlm_viewpoint` (prioritize a direction using the current wrist image and
the episode's viewpoint history). Use the same benchmark configuration and
change only `search` to compare them.

```bash
for method in none coverage vlm_viewpoint; do
  ./scripts/evaluate.sh --benchmark ambench --platform fa_hexa --controller mpc \
    --high-level harness --tasks LemonHarvesting --seeds 0 \
    --cameras wrist front --depth-source sensor --model Qwen3-VL-2B-Instruct \
    --method "search=$method" --output-dir "runs/compare-search-$method" --dry-run
done
```

Remove `--dry-run` to run these plans. The
[search evaluation report](docs/POLICY_EVALUATION.md#harness-五阶段与主动搜索)
defines the metrics and records the validation status.

Search requires the wrist camera. It tries up to four wrist directions around
the first missed pose per target, retains the jaw command, and repeats detection
in the same episode. It covers adjacent views at the current end-effector
position. Moving around an occluder or exploring another room requires a
navigation and mapping backend. `stage_results.json` keeps each view attempt and
each localization outcome. A new localization is evidence of a usable candidate.
Its target identity and task success require separate verification.

## Evaluation outputs

Read the plan and resolved experiment settings in `manifest.json`. Completed
runs also write `eval_summary.json` and `episodes.csv` for task results and timing,
and `stage_dashboard.md` and `stage_results.json` for tool-stage evidence such as
detection, segmentation, 3D localization, grasp-pose generation, and execution.
Logs and enabled recordings are saved alongside these files under `runs/` or
the supplied `--output-dir`.

## Paired first-grasp evaluation

[Planar batch timing](docs/POLICY_EVALUATION.md#平面抓取批量计时) covers scene reuse with frozen references, native MPC rates and per-trial recording metrics. The default batch size is one.
The [optional CPU parallelism test](docs/POLICY_EVALUATION.md#quad-panda-求解器并行测试) uses a private acados build. Standard runs keep the original solver.

[Final grasp results](docs/GRASP_FINAL.md) cover seven backends and 280 single-attempt trials.
The archived planar runs used a 0.10 N stop threshold. With `force_guarded` and `position_or_contact`, current runs use 2 N for GG-CNN and 8 N for GR-ConvNet v2. Check `contact_stop_n` in the run manifest before comparing results.
Each method starts from a fresh reset with the same reference wrist RGB-D and target mask for each seed.
The archived AMG row uses the original end-effector interface at `e4e99f3`.
Current `gpd_amg` also supplies [whole-body MPC references](docs/GRASP_METHODS.md#整机参考与对照).
Keep this execution ablation separate from the seven frozen rows. Use `gpd` for the default selector based on Eq. (1) of the GPD paper. Both require the
[GPD runtime](docs/POLICY_EVALUATION.md#两种-gpd-选择方式).

Preview one Lemon case with the two contact-guarded planar methods.

```bash
./scripts/evaluate-grasps.sh --config configs/ambench-lemon-grasp.json \
  --cases configs/grasp-lemon-cases.json --case-limit 1 \
  --methods ggcnn grconvnet_v2 --crop-mode target_center --planar-reference contact_center \
  --approach force_guarded --closure-check position_or_contact --dry-run
```

See [both scenes and all seven methods](docs/POLICY_EVALUATION.md#七个后端的完整评测计划)
and [sources, weights and adaptations](docs/GRASP_METHODS.md). The [M2T2 + GraspMolmo backend](docs/POLICY_EVALUATION.md#graspmolmo)
accepts `--methods graspmolmo` for grasp trials and `--method grasp_pose=graspmolmo` for a Harness task.

## Paired AM-Bench Table II evaluation

Run `./scripts/compare-table2.sh --dry-run` to inspect the two 360-rollout
plans. See [the comparison setup](docs/POLICY_EVALUATION.md#am-bench-table-ii-paired-evaluation)
for the checkpoint, observation contract, and launch command.

## Runtime and assets

- `ISAACLAB_PYTHON` selects the shared interpreter. The server default is
  `/home/ljf/miniconda3/envs/isaacsim/bin/python`. Both workers inherit it.
- `ACADOS_SOURCE_DIR` defaults to `/home/ljf/wrj/acados`.
- AM-Bench uses its included robot assets and the external Isaac asset
  catalogue. Set `AMBENCH_ASSET_CACHE` to the existing local cache when available.
- Run `./scripts/link-air-vla-assets.sh /home/datasets/AIR-VLA` after a fresh
  clone to link the shared AIR-VLA USD assets and generated PhysX scenes.
- Qwen checkpoints are read from `AMBENCH_MODELS_DIR`, default
  `/home/datasets/models`. Grounding DINO and SAM2 paths are in the presets.
  Set `HARNESS_VLM_URL` to use a running service with the configured backend.
- Optional tool backends declare their dependencies under `backends` in the
  evaluation preset. See the [grasp backend setup](docs/POLICY_EVALUATION.md#抓姿后端与依赖).

## Benchmarks and provenance

The AM-Bench Lab 3 source and AMG adapter derive from `amg-ambench-vlm`
commit `5c2d971`. The general geometry and Qwen helpers derive from
`ambench-vlm` commit `3e2ea9b`. The clean Harness starts from `31f81cc`.
AIR-VLA uses the local whole-body MPC snapshot at `1176e04`. Kindred AMG
files that were byte-identical are linked to `platforms/amg`; the distinct
config, asset, controller-loop, and MPC files retain their original variants.

The Harness receives images, robot observations, the language instruction,
and tool feedback. Skill Markdown describes when to use a workflow, and the
accompanying workflow declares the tool order. The benchmark's judge supplies
the task-level result.
