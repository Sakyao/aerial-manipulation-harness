"""Evaluate AIR-VLA grasp-pose backends on paired, physically reset cases."""

import argparse
import faulthandler
import os
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import random
from shutil import copyfile
import subprocess
import sys

from . import airvla

METHODS = ("geometry", "gpd", "ggcnn")
ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_cases(spec, task_file):
    catalogue = airvla.catalogue(task_file)
    tasks = dict(zip(catalogue, read_json(Path(task_file)), strict=True))
    seed = spec["seed"]
    variants = spec["variants"]
    xy_range = spec["xy_range_m"]
    yaw_range = spec["yaw_range_deg"]
    if type(seed) is not int or not 0 <= seed < 2**32 or type(variants) is not int or variants < 1:
        raise ValueError("Use a 32-bit nonnegative seed and a positive integer variants value")
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           for value in (xy_range, yaw_range)):
        raise ValueError("Case randomization ranges must be finite and nonnegative")
    if variants > 1 and xy_range == yaw_range == 0:
        raise ValueError("Use nonzero variation or choose one case per task")
    rng = random.Random(seed)
    cases = []
    seen = set()
    for row in spec["targets"]:
        name = row["task"]
        if name in seen or name not in catalogue:
            raise ValueError(f"Unknown or duplicate AIR-VLA task: {name}")
        seen.add(name)
        scene, task_index, _ = catalogue[name]
        task = tasks[name]
        steps = task.get("subtasks", [task])
        if len(steps) != 1 or steps[0]["type"] != "place":
            raise ValueError(f"Select a single-object AIR-VLA place task: {name}")
        target = steps[0]["target"]
        for variant in range(variants):
            offset = [0., 0., 0.] if variant == 0 else [
                rng.uniform(-xy_range, xy_range),
                rng.uniform(-xy_range, xy_range),
                rng.uniform(-yaw_range, yaw_range),
            ]
            cases.append({"id": f"{name}--{variant:03d}", "task": name, "seed": rng.getrandbits(32),
                          "scene": scene, "task_index": task_index, "target": target, "offset": offset})
    if not cases:
        raise ValueError("At least one grasp target is required")
    return cases


def worker(path):
    from .airvla_grasp import GraspTrial

    request = read_json(path)
    trial = GraspTrial(request)
    case = request["case"]
    config = request["config"]
    root = Path(config["air_vla"]["root"])
    for entry in (root / "scripts", root / "third_party/amg"):
        sys.path.insert(0, str(entry))
    cache = Path(os.environ.get("AIRVLA_GRASP_KIT_ROOT", Path.home() / ".cache/ambench-harness/grasp-kit"))
    cache.mkdir(parents=True, exist_ok=True)
    # Isaac Lab forwards portable Kit settings from argv, not SimulationApp extra_args.
    sys.argv[:] = [sys.argv[0], "--portable-root", str(cache)]
    from run_amg import main as run_native

    args = ["--robot", "airvla", "--scene", case["scene"], "--task-index", str(case["task_index"]),
            "--tasks-json", config["air_vla"]["task_file"], "--device", config["device"],
            "--duration", str(request["duration"]), "--output", str(trial.output)]
    if request["video"] and trial.method != "capture":
        args.append("--video")
    dump_interval = float(os.environ.get("AIRVLA_TRACE_AFTER_SECONDS", "0"))
    if dump_interval > 0:
        faulthandler.dump_traceback_later(dump_interval, repeat=True)
    try:
        return run_native(args, grasp_trial=trial)
    finally:
        if dump_interval > 0:
            faulthandler.cancel_dump_traceback_later()


def native_row(output, case, method, code):
    # In headless mode Kit can exit the worker from inside SimulationApp.close().
    # The native runtime writes result.json while Kit is still alive.
    native = read_json(output / "result.json")
    return {
        **native.get("grasp_trial", {
            "case_id": case["id"], "target": case["target"], "method": method, "success": False,
            "outcome": native.get("execution_reason", "runtime_failed"),
            "infrastructure_error": True, "error": native.get("error"),
        }),
        "sim_seconds": native.get("simulation_seconds"), "video": native.get("video"), "returncode": code,
    }


def reuse_reference(source, output, case):
    original = source / case["id"] / "reference"
    row = native_row(original, case, "capture", 0)
    if row["outcome"] != "reference_ready":
        raise ValueError(f"No valid reference data in {original}")
    output.mkdir()
    for name in ("observation.npz", "initial_rgb.png", "target_mask.png"):
        copyfile(original / name, output / name)
    row["result_dir"] = str(output)
    row["reference_source"] = str(original)
    write_json(output / "grasp.json", row)
    return row


def run_trial(output, reference, case, method, config, args):
    output.mkdir()
    request = output / "request.json"
    trial_config = {**config, "methods": {} if method == "capture" else {"grasp_pose": method}}
    write_json(request, {"output": str(output), "reference": str(reference), "case": case,
                         "config": trial_config, "method": method, "video": args.video,
                         "duration": args.duration})
    error = None
    code = None
    with (output / "worker.log").open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run([sys.executable, "-m", "ambench_harness.grasp_eval", "--_worker", str(request)],
                                    stdout=log, stderr=subprocess.STDOUT, timeout=args.worker_timeout)
        except subprocess.TimeoutExpired:
            error = "worker_timeout"
        else:
            code = result.returncode
    if (output / "result.json").is_file():
        row = native_row(output, case, method, code)
    else:
        row = {"case_id": case["id"], "method": method, "target": case["target"],
               "outcome": error or f"worker_exit_{code}", "success": False, "infrastructure_error": True}
    row["result_dir"] = str(output)
    write_json(output / "grasp.json", row)
    print(f'{case["id"]} {method}: {row["outcome"]}', flush=True)
    return row


def summarize(output, references, rows, methods):
    incomplete = {"reset_mismatch", "scene_not_settled", "startup_settling_failed", "simulation_stopped"}
    excluded = {row["case_id"] for row in rows if row["outcome"] in incomplete
                or row.get("infrastructure_error")}
    ready = {row["case_id"] for row in references if row["outcome"] == "reference_ready"}
    eligible = ready - excluded
    selected = {name: [r for r in rows if r["method"] == name and r["case_id"] in eligible]
                for name in methods}
    common = {key for key in eligible if all(any(r["case_id"] == key for r in group)
                                             for group in selected.values())}
    summary = {}
    for method, results in selected.items():
        paired = [r for r in results if r["case_id"] in common]
        times = [r["diagnostics"]["candidate_generation_wall_s"] for r in paired
                 if "candidate_generation_wall_s" in r.get("diagnostics", {})]
        summary[method] = {
            "successes": sum(row["success"] for row in paired), "paired_cases": len(paired),
            "with_candidates": sum(row.get("diagnostics", {}).get("candidate_count", 0) > 0 for row in paired),
            "close_commanded": sum(row.get("close_commanded", False) for row in paired),
            "lift_commanded": sum(row.get("lift_commanded", False) for row in paired),
            "candidate_generation_median_s": median(times) if times else None,
            "outcomes": dict(Counter(row["outcome"] for row in paired)),
        }
    write_json(output / "results.json", {"references": references, "trials": rows,
                                         "paired_case_ids": sorted(common), "methods": summary})
    lines = ["# AIR-VLA 同初态抓取评测", "", f"可见且稳定的参考案例 {len(ready)}/{len(references)}，"
             f"所有方法均有有效运行记录 {len(common)} 例。", "",
             "| 方法 | 首抓成功 / 配对案例 | 有候选 | 已下发闭爪 | 已下发抬升 | 候选生成中位数 s |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method, row in summary.items():
        latency = row['candidate_generation_median_s']
        latency_text = f'{latency:.3f}' if latency is not None else '—'
        lines.append(f'| {method} | {row["successes"]}/{row["paired_cases"]} | '
                     f'{row["with_candidates"]} | {row["close_commanded"]} | {row["lift_commanded"]} | {latency_text} |')
    lines.extend(("", "| 案例 | 方法 | 结果 | 抬升 m | 持续夹持 s |",
                  "| --- | --- | --- | ---: | ---: |"))
    for row in [*references, *rows]:
        link = Path(row["result_dir"]).relative_to(output) / "grasp.json"
        video = f' · [视频]({link.parent / row["video"]})' if row.get("video") else ""
        lines.append(f'| {row["case_id"]} | {row["method"]} | [{row["outcome"]}]({link}){video} | '
                     f'{row.get("max_lift_m", 0):.3f} | {row.get("continuous_hold_s", 0):.2f} |')
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return bool(common)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=ROOT / "configs/grasp-cases.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/air-vla.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--references-from", type=Path, help="Reuse the exact reference observations of an earlier run")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--case-limit", type=int)
    parser.add_argument("--duration", type=float, default=18.)
    parser.add_argument("--worker-timeout", type=float, default=900.)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._worker is not None:
        return worker(args._worker)
    if (len(set(args.methods)) != len(args.methods) or args.case_limit is not None and args.case_limit < 1
            or any(not math.isfinite(value) or value <= 0 for value in (args.duration, args.worker_timeout))):
        parser.error("Use unique methods, a positive case limit, and positive finite time limits")
    from .cli import _load_config

    config = _load_config(args.config.resolve(), None, None, platform="quad_panda", controller="mpc")
    if config["benchmark"] != "air-vla":
        parser.error("The grasp trial currently uses AIR-VLA's quad_panda and MPC")
    spec = read_json(args.cases)
    cases = build_cases(spec, config["air_vla"]["task_file"])[:args.case_limit]
    manifest = {"cases": cases, "methods": args.methods, "camera": "wrist", "depth": "sensor",
                "target": "simulator_instance_mask", "duration_s": args.duration,
                "video": args.video, "platform": "quad_panda", "controller": "mpc",
                "success_protocol": "grasp_lift_hold_v1", "motion_profile": "control_tick_quintic",
                "task_catalogue": airvla.provenance(config["air_vla"])["task_sha256"]}
    if args.references_from is not None:
        args.references_from = args.references_from.resolve()
        prior = read_json(args.references_from / "manifest.json")
        by_id = {case["id"]: case for case in prior["cases"]}
        task_hash = prior.get("task_catalogue") or prior.get("environment", {}).get("task_sha256")
        if (not all(by_id.get(case["id"]) == case for case in cases)
                or task_hash != manifest["task_catalogue"]):
            parser.error("Reference run and requested case definitions or task catalogue differ")
        manifest["references_from"] = str(args.references_from)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required for a simulation run")
    from .tools import make_episode_registry

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for method in args.methods:
        options = {**config, "methods": {"grasp_pose": method},
                   "backends": {**config.get("backends", {}),
                                "gpd": {**config.get("backends", {}).get("gpd", {}), "trace": False}}}
        make_episode_registry(options, output, spec["seed"])
    write_json(output / "manifest.json", manifest)
    references, trials = [], []
    complete = False
    for case in cases:
        directory = output / case["id"]
        directory.mkdir()
        reference = directory / "reference"
        row = (run_trial(reference, reference, case, "capture", config, args)
               if args.references_from is None else reuse_reference(args.references_from, reference, case))
        references.append(row)
        if row["outcome"] == "reference_ready":
            for method in args.methods:
                trials.append(run_trial(directory / method, reference, case, method, config, args))
                summarize(output, references, trials, args.methods)
        complete = summarize(output, references, trials, args.methods)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
