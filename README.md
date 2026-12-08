# Aerial Manipulation Harness

[中文仓库结构与参数](docs/REPOSITORY_STRUCTURE.md) · [策略对照与阶段评测](docs/POLICY_EVALUATION.md) · [Word 评测指南](docs/EVALUATION_GUIDE.zh-CN.docx)

This repository evaluates aerial manipulation in AM-Bench and AIR-VLA on
Isaac Sim 6.1 and Isaac Lab 3.0. Both benchmarks can run the shared Harness
with a VLM planner, Markdown Skills, and pluggable Tools. Each also exposes
its supported upstream policies and evaluation routes.

```text
benchmarks/ambench/    AM-Bench Lab 3 environment, robot profiles, metrics, and assets
benchmarks/air_vla/    AIR-VLA runtime, task catalogue, and physical judge
platforms/amg/        AMG platform, AM-Bench adapter, and robot asset
src/ambench_harness/ Shared VLM, Skills, Tools, backend adapters, and reporting
configs/             Evaluation presets
scripts/evaluate.sh  Common launcher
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
| `--tasks`, `--repeats`, `--seeds` | Select tasks and runs. By default, the launcher uses the full catalogue and runs three trials per AM-Bench task or one per AIR-VLA task. AIR-VLA uses seed values as repeat IDs for fixed scenes. |
| `--cameras`, `--depth-source` | Choose the observations where the policy supports overrides. Harness supports wrist and front RGB plus sensor or estimated metric depth. |
| `--method` | Select one tool backend per flag. Common keys are `search`, `detection`, `segmentation`, and `grasp_pose`. Use the same keys under `methods` in a JSON preset. |

See the [platform and controller matrix](docs/REPOSITORY_STRUCTURE.md#本体和控制器)
for supported combinations. To hold other factors fixed in a method comparison,
use the same tasks, seeds, platform, controller, observation profile, and policy.

### AIR-VLA on Quad Panda

Choose `quad_panda` for both execution routes. The MPC route takes an eight-value
end-effector target (`XYZ + WXYZ + gripper`). Use the same route with a compatible
EE8 `openpi` service for a Harness–VLA comparison with shared control and scoring.

```bash
./scripts/evaluate.sh --benchmark air-vla --platform quad_panda \
  --controller mpc --high-level harness --repeats 1 --dry-run
```

Choose `airvla_vla` to use the original 12-value policy interface, execution, and
scoring. Its action contains four body-motion values, seven Panda joint values,
and one gripper value. The original route selects its own controller, so omit
`--controller`. Its full-catalogue plan schedules 29 tasks and lists the drawer
closing task in `unscored_tasks` because the original judge has no closure criterion.

```bash
./scripts/evaluate.sh --benchmark air-vla --platform quad_panda \
  --high-level airvla_vla --policy-url ws://127.0.0.1:8000 \
  --repeats 1 --dry-run
```

### AIR-VLA paired grasp evaluation

Run one recorded test case with the three grasp-pose backends on the same Quad
Panda and MPC. Each backend gets a fresh physical reset and the identical
reference wrist RGB-D and simulation instance mask. It gets one chance to grip
and lift the target at least 10 cm and hold it for 0.5 s. All methods use the
same quintic end-effector reference interpolation at the native control tick.

```bash
./scripts/evaluate-grasps.sh --case-limit 1 --dry-run
./scripts/evaluate-grasps.sh --gpu 2 --case-limit 1 --video \
  --output-dir runs/paired-grasp-smoke
```

Omit `--case-limit` to use the 20 nominal and randomized tabletop cases in
`configs/grasp-cases.json`. Use `--cases FILE` for a different case specification
and `--methods geometry gpd ggcnn` to select the methods. Use
`--references-from RUN_DIR` to reuse an earlier run’s captured inputs with the
same case specification. GG-CNN uses one-shot
grasp generation from the author's Cornell checkpoint. Geometry and GG-CNN use
the wrist camera's approach axis. GPD samples 6D poses from the scene point
cloud. The launcher uses the backend paths in `configs/air-vla.json`.

See `report.md` for first-attempt success, stage counts and per-case results.
The case directory includes the target mask, the exact input shared by all
methods, the measured reset state, and the optional videos. Cases with invalid
reference data or a mismatched reset are identifiable in the report. Routine
algorithm failures such as no acceptable grasp remain in the paired denominator.

### Record a single AM-Bench trial

The video preset runs `PressButton` at seed 101 and records the front and wrist cameras.

```bash
./scripts/evaluate.sh --benchmark ambench --platform fa_hexa --video \
  --model Qwen3-VL-8B-Instruct
```

### LemonHarvesting with and without SAM2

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

## Harness workflow and evaluation phases

The VLM selects a Skill and provides its arguments. The Skill workflow in
`workflow.yaml` schedules tool steps such as `locate`, `grasp`, and `place`.
The five phases below organize the recorded evidence in `stage_report.py`.
A workflow may return to a phase or use several tools in a phase. One tool may
contribute evidence to several phases.

| Evaluation phase | Examples of recorded evidence |
| --- | --- |
| Search and viewpoint changes | Requested views, views reached, and viewpoint choice |
| Recognition, segmentation, and 3D localization | Boxes, masks, and usable spatial candidates |
| Navigation, approach, and alignment | Grasp approach and post-release retreat waypoints |
| Grasp or contact manipulation | Grasp candidates, execution, extraction, placement, and contact |
| Verification and recovery | Measured jaw width and relocalization after an initial miss |

The current navigation evidence covers local manipulation waypoints. The
benchmark judge records whole-task success separately.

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
- GPD binaries and weights are external and configured under `external/`.
  The server checkout has a local GPD exporter, classifier weights and runtime library.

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

## Build GPD

Use the [upstream GPD project](https://github.com/atenpas/gpd) and its
classifier weights. The exporter passes RGB-D points and target samples to
GPD and emits scores and poses.

```bash
git clone https://github.com/atenpas/gpd.git external/gpd
git -C external/gpd apply "$PWD/integrations/gpd/modern-toolchain.patch"
cmake -S integrations/gpd -B external/gpd-build -DGPD_SOURCE="$PWD/external/gpd"
cmake --build external/gpd-build --target ambench-gpd -j2
```
