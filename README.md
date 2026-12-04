# Aerial Manipulation Harness

A standalone harness source repository for evaluating Grounding DINO, SAM2 and
upstream GPD. The AM-Bench environment, scoring, MPC and robot model come from
the AM-Bench checkout. Model weights, meshes and native dependencies live outside
this repository.

## AIR-VLA backend

```bash
./scripts/evaluate.sh --benchmark air-vla --dry-run
./scripts/evaluate.sh --benchmark air-vla --model Qwen3-VL-8B-Instruct
./scripts/evaluate.sh --benchmark air-vla --all-tasks --dry-run
```

Both benchmarks use the same VLM, Skill catalogue, RGB-D tools, and reports.
The AIR-VLA runner uses the local whole-body MPC adaptation and calls its
sensor-only `--policy` API at the native 10 Hz callback. It supplies world xyz,
WXYZ tool orientation, and gripper scalar. The original AIR-VLA paper instead
uses four UAV movement values, seven arm joint targets, and one gripper command.

Set `AIRVLA_ROOT`, `AIRVLA_PYTHON` or `AIRVLA_ACADOS_DIR` to override the
server defaults. The launcher uses the AM-Bench Python environment for the VLM
service and scheduler and the separate Isaac Lab 3 environment for AIR-VLA.
`--robot airvla|amg` selects the local robot profile. `--duration` sets the
episode budget in simulation seconds. AIR-VLA `--seeds` are repeat labels with
the native fixed layout, which the manifest records. The default run is one
single-object placement with the Panda profile. `--all-tasks` schedules all
30 AIR-VLA instructions; the present Skill catalogue covers single-object
placement and simple contact instructions. AIR-VLA requires clearance after
release, so this backend enables a shared vertical retreat stage. The native
physical judge determines success, and the legacy score is retained separately.

## Run

```bash
./scripts/evaluate.sh --dry-run
./scripts/evaluate.sh --model Qwen3-VL-8B-Instruct
```

The default schedules LemonHarvesting seeds 101–105 and records all three
cameras and perception traces. Use `--tasks`, `--seeds`, `--output-dir`, or
`--config` to select the experiment. The scheduler accepts all AM-Bench tasks.
The present skill catalogue covers acquisition and placement, short presses,
and guide-constrained slides. Other instructions may return unsupported.

The launcher defaults to the sibling `ambench-vlm` checkout and the installed
Isaac Lab runtime. The environment variables `AMBENCH_CHECKOUT`,
`ISAACLAB_ENV`, `AMBENCH_MODELS_DIR`, and `AMBENCH_ASSET_CACHE` override the
corresponding dependencies. Outputs are written under `runs/` by default,
including the schedule, source hashes, tool events, metrics and videos.

The launcher also writes `stage_dashboard.md` and `stage_results.json`.
The reports count camera detections, masks, 3D localization, grasp candidates,
grasp selection and execution, and the remaining workflow steps. Official
task completion is reported alongside these outputs. Tool events record the
selected GPD pose, commanded waypoints, waypoint completion, and measured
end-effector samples during extraction. A native contact uses the measured
landmark as its reference point. A GPD action directly proposes a pose.
Native placement ends with release. To summarize a saved
run again:

```bash
PYTHONPATH=src python3 -m ambench_harness.stage_report /absolute/path/to/eval
```

## Execution contract

The VLM gets the instruction and skill descriptions once. Its response contains
a skill identifier and language arguments. It cannot supply coordinates, tool
order or per-task parameters. The benchmark task name stays in the scheduler.
Skill Markdown declares the capability and `workflow.yaml` binds the order.
The acquire-and-place sequence is locate, grasp, detach if requested, locate
destination, and place. The release calls AM-Bench's ordinary `plan_motion("place")`
with the observed destination. Thus the native release waypoints and attitude
are used as supplied.

Grounding DINO supplies boxes in score order and SAM2 supplies the target mask.
Before grasping, the other already-available camera may be tried if a view
cannot produce measurable geometry. GPD gets visible scene points plus samples
from the mask and uses the upstream configuration. The adapter picks the
highest-scoring mechanically compatible pose, converts reference frames, and
executes a single approach and closure. An unsuccessful tool ends planning
for that episode. Only AM-Bench decides official success.

## GPD build

Use an upstream [atenpas/gpd](https://github.com/atenpas/gpd) checkout and its
classifier weights. The exporter passes RGB-D points and target samples to the
upstream detector and writes its scores and poses.

```bash
git clone https://github.com/atenpas/gpd.git external/gpd
git -C external/gpd apply "$PWD/integrations/gpd/modern-toolchain.patch"
cmake -S integrations/gpd -B external/gpd-build -DGPD_SOURCE="$PWD/external/gpd"
cmake --build external/gpd-build --target ambench-gpd -j2
```

If GPD is installed elsewhere, provide the exporter path, original classifier
configuration, and its working directory in `configs/default.json` or an
experiment config. The test suite uses the AM-Bench Python environment
and `PYTHONPATH=src:.../source/ambench:.../source/ambench_learn`.
