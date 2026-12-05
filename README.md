# Aerial Manipulation Harness

[中文仓库结构、执行流程和评测输出说明](docs/REPOSITORY_STRUCTURE.md) · [原版策略与 Harness 对照评测](docs/POLICY_EVALUATION.md)

One evaluation repository for AM-Bench and AIR-VLA. Both use Isaac Sim 6.1
and Isaac Lab 3.0, the same VLM planner, Markdown Skills, pluggable Tools,
and reporting. Each benchmark retains its own environment and success judge.

| Benchmark | `--robot` | Control and judgment |
| --- | --- | --- |
| AM-Bench | `fa_hexa` (default) | AM-Bench absolute end-effector whole-body MPC and task criteria |
| AM-Bench | `amg` | AMG whole-body MPC via the AM-Bench adapter, with the same AM-Bench task criteria |
| AIR-VLA | `quad_panda` (default) | Local AIR-VLA absolute end-effector MPC adaptation and physical verification |
| AIR-VLA | `amg` | Local AIR-VLA AMG MPC/control profile and physical verification |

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
./scripts/evaluate.sh --benchmark ambench --robot fa_hexa --all-tasks --seeds 101 --dry-run
./scripts/evaluate.sh --benchmark ambench --robot amg --all-tasks --seeds 101 --dry-run
./scripts/evaluate.sh --benchmark air-vla --robot quad_panda --all-tasks --dry-run
./scripts/evaluate.sh --benchmark air-vla --robot amg --all-tasks --dry-run
```

Run a single-task video or compare box-only perception with SAM2 while
keeping GPD fixed. Each run gets its own output directory.

```bash
./scripts/evaluate.sh --benchmark ambench --robot fa_hexa --video \
  --model Qwen3-VL-8B-Instruct
./scripts/evaluate.sh --benchmark air-vla --robot quad_panda \
  --model Qwen3-VL-8B-Instruct
./scripts/evaluate.sh --tasks LemonHarvesting --seeds 101 102 103 104 105 \
  --method grasp=gpd --model Qwen3-VL-8B-Instruct
./scripts/evaluate.sh --tasks LemonHarvesting --seeds 101 102 103 104 105 \
  --method segment=none --method grasp=gpd --model Qwen3-VL-8B-Instruct
```

The AM-Bench default schedules LemonHarvesting seeds 101–105 with all three
cameras and perception traces. `--video` selects the AM-Bench PressButton
video preset. AIR-VLA records its native overview camera. Its `--seeds` are
repeat identifiers for a fixed scene. `--duration` is the AIR-VLA simulation
budget. The full lists contain 12 AM-Bench and 30 AIR-VLA tasks. Scheduling
a task does not establish that the current Skill catalogue can perform it.

The evaluator writes `manifest.json`, `eval_summary.json`, `episodes.csv`,
`stage_dashboard.md`, `stage_results.json`, and episode logs/video under
`runs/` or the chosen output directory. The manifest records the Isaac runtime
versions, benchmark profile, task instructions, configuration, and source
hashes. The stage report traces detection, masks, 3D localization, pose
generation and selection, and execution using the available tool events.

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
