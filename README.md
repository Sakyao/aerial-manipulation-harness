# Aerial Manipulation Harness

[中文仓库结构、执行流程和评测输出说明](docs/REPOSITORY_STRUCTURE.md) · [原版策略与 Harness 对照评测](docs/POLICY_EVALUATION.md)

One evaluation repository for AM-Bench and AIR-VLA. Both use Isaac Sim 6.1
and Isaac Lab 3.0, the same VLM planner, Markdown Skills, pluggable Tools,
and reporting. Each benchmark retains its own environment and success judge.

Choose the benchmark, platform, controller, and high-level policy independently.
The ordinary defaults are FA-Hexa + MPC for AM-Bench and quad–Panda + MPC for AIR-VLA.
The Table II preset selects FA-Hexa + IK–PID. See the
[complete options and compatibility matrix](docs/REPOSITORY_STRUCTURE.md#评测参数与可选组合).

```text
benchmarks/ambench/    AM-Bench Lab 3 environment, robot profiles, metrics, and assets
benchmarks/air_vla/    AIR-VLA runtime, task catalogue, and physical judge
platforms/amg/        AMG platform, AM-Bench adapter, and robot asset
src/ambench_harness/ Shared VLM, Skills, Tools, backend adapters, and reporting
configs/             Evaluation presets
scripts/evaluate.sh  Common launcher
```

## Launch evaluations

From the checkout, preview the task list before launching a GPU job.

```bash
./scripts/evaluate.sh --benchmark ambench --platform fa_hexa --controller ik_pid --repeats 1 --dry-run
./scripts/evaluate.sh --benchmark ambench --platform amg --all-tasks --seeds 101 --dry-run
./scripts/evaluate.sh --benchmark air-vla --platform quad_panda --all-tasks --dry-run
./scripts/evaluate.sh --benchmark air-vla --platform amg --all-tasks --dry-run
```

Run a single-task video with the local Qwen checkpoint.

```bash
./scripts/evaluate.sh --benchmark ambench --platform fa_hexa --video \
  --model Qwen3-VL-8B-Instruct
./scripts/evaluate.sh --benchmark air-vla --platform quad_panda \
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

The default schedules the selected benchmark's full task catalogue. Use
`--tasks` for a subset and `--repeats` or `--seeds` for rollout counts.
`--video` selects the AM-Bench PressButton video preset. AIR-VLA records
its native overview camera and uses repeat identifiers for a fixed scene. `--duration` is the AIR-VLA simulation
budget. The full lists contain 12 AM-Bench and 30 AIR-VLA tasks. Scheduling
a task does not establish that the current Skill catalogue can perform it.

The evaluator writes `manifest.json`, `eval_summary.json`, `episodes.csv`,
`stage_dashboard.md`, `stage_results.json`, and episode logs/video under
`runs/` or the chosen output directory. The manifest records the Isaac runtime
versions, benchmark profile, task instructions, configuration, and source
hashes. The stage report traces detection, masks, 3D localization, pose
generation and selection, and execution using the available tool events.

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

The policy receives images, robot observations, the language instruction,
and tool feedback. Skill Markdown defines the capability, and the accompanying
workflow declares tool order. The configured backend can be fixed for an
experiment. The environment supplies the official result: AM-Bench reports
task criteria and AIR-VLA reports its native physical verification. The
local AIR-VLA backend uses xyz, WXYZ tool orientation and a gripper scalar
through MPC. The original 12-value AIR-VLA action interface is available through `--policy airvla_vla` with the compatibility
runner described above.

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
