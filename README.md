# AM-Bench Harness Clean

A standalone harness source repository for evaluating Grounding DINO, SAM2 and
upstream GPD. The AM-Bench environment, scoring, MPC and robot model come from
the AM-Bench checkout. Model weights, meshes and native dependencies live outside
this repository.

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
