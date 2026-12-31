"""Evaluate grasp backends on paired, physically reset benchmark cases."""

import argparse
import faulthandler
import hashlib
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
from time import monotonic

from . import airvla, unified
from .airvla_grasp import (
    ALL_VLA_METHODS, DEFAULT_MEAT_CHECKPOINT_ID, FINETUNED, LEMON_VLA_METHODS, LEMON_VLA_PROMPT,
    MEAT_TRAINING_PROMPT, VLA_METHODS, ZERO_SHOT,
)
from .adapters.ambench_ee_policy import CONFIG as AMBENCH_OPENPI_CONFIG
from .adapters.ambench_ee_policy import FINETUNED as LEMON_FINETUNED, ZERO_SHOT as LEMON_ZERO_SHOT
from .tools.backends import DEFAULT_GEOMETRY_PROFILE, GEOMETRY_PROFILES, GRASP_POSE_BACKENDS, geometry_profile
from .tools.backends.planar_crop import CROP_MODES, PLANAR_BACKENDS, crop_mode
from .unified.experts import EXPERTS, SUPPORT
from .unified.missions import JOBS

DEFAULT_METHODS = ("geometry", "gpd", "ggcnn")
METHODS = GRASP_POSE_BACKENDS
FINETUNED_METHODS = (FINETUNED, LEMON_FINETUNED)
ZERO_SHOT_METHODS = (ZERO_SHOT, LEMON_ZERO_SHOT)
ROOT = Path(__file__).resolve().parents[2]
INCOMPLETE = {"stage_start_mismatch", "reset_mismatch", "scene_not_settled", "startup_settling_failed", "simulation_stopped",
              "pre_handoff_timeout", "scene_start_mismatch", "invalid_reference_already_detached"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_cases(spec, task_file):
    catalogue = airvla.catalogue(task_file)
    tasks = dict(zip(catalogue, read_json(Path(task_file)), strict=True))
    seeds = spec.get("seeds")
    approach = spec.get("approach_profile")
    scene_spawn = spec.get("scene_spawn")
    if scene_spawn is not None:
        if approach is not None or seeds is None:
            raise ValueError("Scene spawn requires seeded starts without scripted approach")
        required_spawn_fields = {"spawn_base_xyz_m", "spawn_arm_deg"}
        if (not required_spawn_fields <= scene_spawn.keys()
                or scene_spawn.keys() - required_spawn_fields - {"restore_after_settling"}
                or type(scene_spawn.get("restore_after_settling", False)) is not bool):
            raise ValueError("Scene spawn requires a base position and arm posture")
        for field, size in (("spawn_base_xyz_m", 3), ("spawn_arm_deg", 7)):
            values = scene_spawn[field]
            if len(values) != size or not all(math.isfinite(value) for value in values):
                raise ValueError(f"Invalid scene start {field}")
    if approach is not None:
        if seeds is None or len(spec["targets"]) != 1:
            raise ValueError("A recorded approach requires seeded cases for one task")
        if set(approach) != {"source", "spawn_base_xyz_m", "spawn_arm_deg", "waypoints"} or not approach["source"]:
            raise ValueError("An approach profile requires provenance, original spawn and EE waypoints")
        for values, size in ((approach["spawn_base_xyz_m"], 3), (approach["spawn_arm_deg"], 7)):
            if len(values) != size or not all(math.isfinite(x) for x in values):
                raise ValueError("Invalid recorded approach spawn")
        if (not approach["waypoints"]
                or any(len(p) != 7 or not all(math.isfinite(x) for x in p)
                       or sum(q*q for q in p[3:]) < 1e-8 for p in approach["waypoints"])):
            raise ValueError("Expected finite approach waypoints in XYZ and WXYZ")
    seed = spec["seed"] if seeds is None else 0
    variants = spec.get("variants", 1)
    xy_range = spec.get("xy_range_m", 0.)
    yaw_range = spec.get("yaw_range_deg", 0.)
    if type(seed) is not int or not 0 <= seed < 2**32 or type(variants) is not int or variants < 1:
        raise ValueError("Use a 32-bit nonnegative seed and a positive integer variants value")
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           for value in (xy_range, yaw_range)):
        raise ValueError("Case randomization ranges must be finite and nonnegative")
    if variants > 1 and xy_range == yaw_range == 0:
        raise ValueError("Use nonzero variation or choose one case per task")
    if seeds is not None:
        if ("seed" in spec or "variants" in spec or not isinstance(seeds, list) or not seeds
                or any(type(value) is not int or not 0 <= value < 2**32 for value in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("Use distinct 32-bit seeds without a grid seed or variant count")
        tool_range = spec.get("tool_xy_range_m", 0.)
        height_range = spec.get("tool_height_range_m", [.30, .30])
        if (type(tool_range) not in (int, float) or not math.isfinite(tool_range) or tool_range < 0
                or not isinstance(height_range, list) or len(height_range) != 2
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in height_range)
                or not 0 < height_range[0] <= height_range[1]):
            raise ValueError("Use a nonnegative tool offset range and positive ordered tool heights")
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
        if seeds is not None:
            if "object_positions_m" in row or "tool_positions_m" in row:
                raise ValueError("Explicit start positions and seeded starts cannot be combined")
            for case_seed in seeds:
                case_rng = random.Random(case_seed)
                x = case_rng.uniform(-xy_range, xy_range)
                y = case_rng.uniform(-xy_range, xy_range)
                yaw = case_rng.uniform(-yaw_range, yaw_range)
                if scene_spawn is not None:
                    cases.append({
                        "id": f"{name}--seed-{case_seed}", "task": name, "seed": case_seed,
                        "scene": scene, "task_index": task_index, "target": target,
                        "offset": [x, y, yaw], "scene_spawn": scene_spawn,
                    })
                    continue
                if approach is not None:
                    cases.append({
                        "id": f"{name}--seed-{case_seed}", "task": name, "seed": case_seed,
                        "scene": scene, "task_index": task_index, "target": target,
                        "offset": [x, y, yaw], "approach_profile": approach,
                    })
                    continue
                tool_offset = [x + case_rng.uniform(-tool_range, tool_range),
                               y + case_rng.uniform(-tool_range, tool_range),
                               case_rng.uniform(*height_range)]
                cases.append({
                    "id": f"{name}--seed-{case_seed}", "task": name, "seed": case_seed,
                    "scene": scene, "task_index": task_index, "target": target,
                    "offset": [x, y, yaw], "tool_offset_m": tool_offset,
                })
            continue
        if "object_positions_m" in row or "tool_positions_m" in row:
            objects = read_positions(row.get("object_positions_m"), 2)
            tools = read_positions(row.get("tool_positions_m"), 3)
            for object_name, object_xy in objects.items():
                for tool_name, coordinates in tools.items():
                    cases.append({
                        "id": f"{name}--{object_name}--{tool_name}", "task": name,
                        "seed": rng.getrandbits(32), "scene": scene, "task_index": task_index,
                        "target": target, "offset": [*object_xy, 0.], "tool_offset_m": coordinates,
                        "object_position": object_name, "robot_start": tool_name,
                    })
            continue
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


def read_positions(positions, dimensions):
    if not isinstance(positions, dict) or not positions:
        raise ValueError("Provide at least one named start position for both object and tool")
    used = set()
    for name, values in positions.items():
        if (not name or not name.isascii() or not name.replace("_", "").isalnum()
                or not isinstance(values, list) or len(values) != dimensions
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)):
            raise ValueError(f"Invalid named {dimensions}D start position: {name}")
        if tuple(values) in used:
            raise ValueError(f"Repeated start position: {name}")
        used.add(tuple(values))
    return positions


def worker(path):
    request = read_json(path)
    if isinstance(request, list):
        if not request:
            raise ValueError("Empty trial batch")
        request = [read_json(Path(item)) for item in request]
        first = request[0]
        if first["method"] not in PLANAR_BACKENDS or any(
                item["method"] != first["method"] or item["config"] != first["config"]
                or item["video"] != first["video"] for item in request):
            raise ValueError("A batch must share one backend and simulation configuration")
    else:
        first = request
    if first["config"]["benchmark"] == "ambench":
        from .ambench_grasp import worker as run_lemon

        return run_lemon(request)
    if first["config"]["benchmark"] == unified.NAME:
        if "recovery" in first:
            from .recovery.cli import cold_worker
            return cold_worker(first)
        from .unified.trial import run_station
        return run_station(first)
    root = Path(first["config"]["air_vla"]["root"])
    for entry in (root / "scripts", root / "third_party/amg"):
        sys.path.insert(0, str(entry))
    cache = Path(os.environ.get("AIRVLA_GRASP_KIT_ROOT", Path.home() / ".cache/ambench-harness/grasp-kit"))
    cache.mkdir(parents=True, exist_ok=True)
    # Isaac Lab forwards portable Kit settings from argv, not SimulationApp extra_args.
    sys.argv[:] = [sys.argv[0], "--portable-root", str(cache)]
    if isinstance(request, list):
        from amg_airvla.runtime import KitBatch
        with KitBatch() as kit:
            for item in request:
                code = air_worker(item, kit)
                if code:
                    return code
        return 0
    return air_worker(request)


def air_worker(request, kit=None):
    from .airvla_grasp import GraspTrial
    from run_amg import main as run_native

    trial = GraspTrial(request)
    case = request["case"]
    config = request["config"]
    args = ["--robot", "airvla", "--scene", case["scene"], "--task-index", str(case["task_index"]),
            "--tasks-json", config["air_vla"]["task_file"], "--device", config["device"],
            "--duration", str(request["duration"] + trial.approach_budget_s), "--output", str(trial.output)]
    if request["video"] and trial.method != "capture":
        args.append("--video")
    dump_interval = float(os.environ.get("AIRVLA_TRACE_AFTER_SECONDS", "0"))
    if dump_interval > 0:
        faulthandler.dump_traceback_later(dump_interval, repeat=True)
    try:
        return run_native(args, grasp_trial=trial, kit=kit)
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
        "sim_seconds": native.get("simulation_seconds"), "video": native.get("video"),
        "returncode": code, **({"videos": native["videos"]} if "videos" in native else {}),
    }


def reuse_reference(source, output, case):
    original = source / case["id"] / "reference"
    summary = original / "grasp.json"
    row = read_json(summary) if summary.is_file() else native_row(original, case, "capture", 0)
    if row["outcome"] != "reference_ready":
        raise ValueError(f"No valid reference data in {original}")
    output.mkdir()
    if "scene_spawn" not in case:
        for name in ("observation.npz", "initial_rgb.png", "target_mask.png"):
            copyfile(original / name, output / name)
    row["result_dir"] = str(output)
    row["reference_source"] = str(original)
    write_json(output / "grasp.json", row)
    return row


def prepare_trial(output, reference, case, method, config, args):
    output.mkdir()
    request = output / "request.json"
    trial_config = {**config, "methods": {"grasp_pose": method} if method in (*METHODS, SUPPORT) else {}}
    if config["benchmark"] == unified.NAME:
        trial_config["grasp_execution"] = unified.execution(method, historical=config.get("historical", False))
    write_json(request, {"output": str(output), "reference": str(reference), "case": case,
                         "config": trial_config, "method": method, "video": args.video,
                         "duration": args.duration,
                         "policy_url": args.finetuned_policy_url if method in FINETUNED_METHODS else args.policy_url,
                         **({"finetuned_checkpoint_id": args.finetuned_checkpoint_id} if method in FINETUNED_METHODS else {})})
    return request


def wait_for_worker(process, timeout, paths):
    """Restart the watchdog only when a trial writes its native result."""
    if not paths:
        return process.wait(timeout=timeout)
    deadline = monotonic() + timeout
    for path in paths:
        result = path.parent / "result.json"
        while not result.exists():
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, timeout)
            try:
                return process.wait(timeout=min(1., remaining))
            except subprocess.TimeoutExpired:
                pass
        deadline = monotonic() + timeout
    return process.wait(timeout=timeout)


def run_worker(request, timeout, paths=None):
    logfile = request.with_suffix(".log") if paths else request.parent / "worker.log"
    command = [sys.executable, "-m", "ambench_harness.grasp_eval", "--_worker", str(request)]
    with logfile.open("w", encoding="utf-8") as log, subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT) as process:
        try:
            return wait_for_worker(process, timeout, paths), None
        except subprocess.TimeoutExpired:
            process.kill()
            return None, "worker_timeout"
        except BaseException:
            process.kill()
            raise


def collect_trial(output, case, method, code, error):
    if (output / "result.json").is_file() and error not in {"renderer_error", "session_error"}:
        row = native_row(output, case, method, code)
    else:
        row = {"case_id": case["id"], "method": method, "target": case["target"],
               "outcome": error or f"worker_exit_{code}", "success": False, "infrastructure_error": True}
    if method == "quintic":
        row["motion_policy"] = read_json(output / "request.json")["config"]["stage_eval"].get("motion", {})
    row["result_dir"] = str(output)
    write_json(output / "grasp.json", row)
    print(f'{case["id"]} {method}: {row["outcome"]}', flush=True)
    return row


def run_trial(output, reference, case, method, config, args):
    request = prepare_trial(output, reference, case, method, config, args)
    if args.resident:
        from .gpu_session import submit
        try:
            code, error = submit(request, args.worker_timeout, args.session)
        except (ValueError, OSError, RuntimeError) as exc:
            print(f"V5 session failed: {exc}", file=sys.stderr, flush=True)
            code, error = None, "session_error"
    else:
        code, error = run_worker(request, args.worker_timeout)
        if config["benchmark"] == unified.NAME:
            from .gpu_session import check_renderer
            try:
                check_renderer(output / "worker.log")
            except RuntimeError as exc:
                print(exc, file=sys.stderr, flush=True)
                error = "renderer_error"
    return collect_trial(output, case, method, code, error)


def run_batches(output, cases, config, args):
    """Reuse a process within each group, preserving per-case requests and results."""
    method, = args.methods
    references, trials = [], []
    timings = []
    for i in range(0, len(cases), args.batch_size):
        group = cases[i:i+args.batch_size]
        paths = []
        for case in group:
            directory = output / case["id"]
            directory.mkdir()
            reference = directory / "reference"
            references.append(reuse_reference(args.references_from, reference, case))
            paths.append(prepare_trial(directory / method, reference, case, method, config, args))
        batch = output / f"batch-{i:04d}.json"
        write_json(batch, [str(p) for p in paths])
        started = monotonic()
        code, error = run_worker(batch, args.worker_timeout, paths)
        timings.append(dict(batch=batch.name, wall_s=monotonic() - started,
                            cases=[case["id"] for case in group], returncode=code, error=error))
        write_json(output / "batch-timings.json", timings)
        for case, request in zip(group, paths):
            trials.append(collect_trial(request.parent, case, method, code, error))
        summarize(output, references, trials, args.methods, cases=cases, benchmark=config["benchmark"])
        if error or any(row.get("infrastructure_error") or row["outcome"] in INCOMPLETE
                        for row in trials[i:]):
            return 1
    return 0 if trials else 1


def summarize(output, references, rows, methods, *, cases=None, benchmark="air-vla"):
    lemon = benchmark == "ambench"
    motion_key = "withdrawal_commanded" if lemon else "lift_commanded"
    distance_key = "max_withdrawal_m" if lemon else "max_lift_m"
    motion_label = "撤离" if lemon else "抬升"
    custom = benchmark == unified.NAME
    if custom:
        motion_key, distance_key, motion_label = "extraction_commanded", "max_extraction_m", "取出"
    excluded = {row["case_id"] for row in rows if row["outcome"] in INCOMPLETE
                or row.get("infrastructure_error")}
    ready = {row["case_id"] for row in references if row["outcome"] == "reference_ready"}
    eligible = ready - excluded
    selected = {name: [r for r in rows if r["method"] == name and r["case_id"] in eligible]
                for name in methods}
    common = {key for key in eligible if methods and all(any(r["case_id"] == key for r in group)
                                             for group in selected.values())}
    if custom:
        from .unified import recovery
        from .unified.stages import STAGES
        manifest = read_json(output / "manifest.json") if (output / "manifest.json").is_file() else {}
        run_type = manifest.get("run_type", "single_attempt")
        span = manifest.get("stage_eval", {}).get("stages") or next(
            (r["evaluated_stages"] for r in rows if "evaluated_stages" in r), list(STAGES))
        stage_names = list(span)
        if "place" in stage_names:
            stage_names.insert(stage_names.index("place"), "release")
        if span[0] in ("grasp", "approach") and any(c["job"] == "K3" for c in cases or []):
            stage_names.insert(0, "access")
    summary = {}
    for method, results in selected.items():
        paired = [r for r in results if r["case_id"] in common]
        times = [r["diagnostics"]["candidate_generation_wall_s"] for r in paired
                 if "candidate_generation_wall_s" in r.get("diagnostics", {})]
        summary[method] = {
            "successes": sum(row["success"] for row in paired), "paired_cases": len(paired),
            "with_candidates": None if method in ALL_VLA_METHODS else sum(
                row.get("diagnostics", {}).get("candidate_count", 0) > 0 for row in paired),
            "close_commanded": sum(row.get("close_commanded", False) for row in paired),
            motion_key: sum(row.get(motion_key, False) for row in paired),
            "candidate_generation_median_s": median(times) if times else None,
            "outcomes": dict(Counter(row["outcome"] for row in paired)),
        }
        if custom:
            summary[method]["stages"] = {
                stage: sum(row.get("stages", {}).get(stage) is True for row in paired)
                for stage in stage_names}
            summary[method]["entered"] = {
                stage: sum(row.get("stages", {}).get(stage) is not None for row in paired)
                for stage in stage_names}
            if run_type == "live_retry":
                summary[method]["grasp_scores"] = recovery.totals(paired)
        if method in PLANAR_BACKENDS:
            predictions = [row.get("diagnostics", {}).get("planar_grasp", {}) for row in paired]
            summary[method].update(
                first_candidates=sum(p.get("first_candidate", False) for p in predictions),
                first_target_owned=sum(p.get("first_target_owned", False) for p in predictions),
                no_grasp=sum(row["outcome"] == "no_grasp" for row in paired),
            )
    groups = {}
    dimensions = (("family", "场景类别"), ("zone", "作业区"), ("task", "目标")) if custom else (
        ("object_position", "罐体位置"), ("robot_start", "机器人起始位置"))
    if custom:
        dimensions = (("condition", "任务与配置"), ("level", "设计等级"), ("mode", "配置"),
                      ("operation", "操作目的"), *dimensions)
    if cases and methods:
        for dimension, _ in dimensions:
            groups[dimension] = {}
            for case in cases:
                if dimension in case:
                    groups[dimension].setdefault(case[dimension], set()).add(case["id"])
            groups[dimension] = {
                label: {method: {"paired_cases": len(ids & common), "successes": sum(
                    row["success"] for row in selected[method] if row["case_id"] in ids & common)}
                        for method in methods}
                for label, ids in groups[dimension].items()
            }
    write_json(output / "results.json", {"references": references, "trials": rows, "groups": groups,
                                         "paired_case_ids": sorted(common), "methods": summary,
                                         **({"run_type": run_type} if custom else {})})
    counts = f"有效参考案例 {len(ready)}/{len(references)}。"
    if lemon and cases:
        counts += f"已检查初态 {len(references)}/{len(cases)}，已返回方法记录 {len(rows)}/{len(cases) * len(methods)}。"
    if methods:
        counts += f"所有方法均有有效运行记录 {len(common)} 例。"
    title = "Unified" if custom else ("AM-Bench LemonHarvesting" if lemon else "AIR-VLA")
    task_name, metric = "同初态抓取", "首抓成功"
    if custom:
        task_name = " → ".join(span)
        metric = "最终交付" if span == list(STAGES) else "所选阶段通过"
        if run_type == "expert_demo":
            counts += "指定种子与抓取策略的专家演示，单独记录，不计入方法基线。"
        if run_type == "live_retry":
            counts += "允许现场重试，阶段表按首个目标的最后一次尝试统计。首试与重试另表列出。"
    lines = [f"# {title} {task_name}评测", "", counts, "",
             f"| 方法 | {metric} / 配对案例 | 有候选 | 已下发闭爪 | 已下发{motion_label} | 候选生成中位数 s |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method, row in summary.items():
        latency = row['candidate_generation_median_s']
        latency_text = f'{latency:.3f}' if latency is not None else '—'
        candidate_count = row["with_candidates"] if row["with_candidates"] is not None else "—"
        if method == "quintic":
            lines.append(f'| {method} | {row["successes"]}/{row["paired_cases"]} | — | — | — | — |')
            continue
        lines.append(f'| {method} | {row["successes"]}/{row["paired_cases"]} | '
                     f'{candidate_count} | {row["close_commanded"]} | {row[motion_key]} | {latency_text} |')
    if custom and run_type == "live_retry":
        def ratio(count, total):
            return f"{count}/{total}" if total else "—"

        lines.extend(("", "## 现场重试", "",
                      "按实际尝试的目标计抓取。额外时间包括返回观察位、重新观察和再次抓取。"
                      "最后两列按案例计算，成功指通过所选阶段。没有尝试时比率显示为横线。", "",
                      "| 方法 | 首抓成功 / 首试 | 重抓成功 / 重试 | 从首抓失败恢复 | 额外仿真 s | 无重试成功 | 重试后成功 / 发生重试 |",
                      "|---|---:|---:|---:|---:|---:|---:|"))
        for method, row in summary.items():
            stats = row["grasp_scores"]
            lines.append(f'| {method} | {ratio(stats["first_grasp_successes"], stats["first_attempts"])} | '
                         f'{ratio(stats["retry_grasp_successes"], stats["retries"])} | {stats["recovered_grasps"]} | '
                         f'{stats["extra_s"]:.3f} | {stats["successes_without_retry"]} | '
                         f'{ratio(stats["successes_with_retry"], stats["cases_with_retry"])} |')
        lines.extend(("", "| 案例 | 方法 | 目标 | 尝试 | 抓稳 | 抓取结束 s | 本次结果 |",
                      "|---|---|---|---:|---:|---:|---|"))
        for row in rows:
            for attempt in row.get("attempts", []):
                link = Path(row["result_dir"]).relative_to(output) / attempt["directory"] / "attempt.json"
                lines.append(f'| {row["case_id"]} | {row["method"]} | {attempt["target"]} | '
                             f'{attempt["attempt"]} | {"是" if attempt["grasp_success"] else "否"} | '
                             f'{attempt["grasp_end_s"]:.3f} | [{attempt["outcome"]}]({link}) |')
    if custom and cases:
        lines.extend(("", "## 任务终点", "",
                      "全任务按配置计。"
                      "K3 先推门再观察。完整交付要求 A3 三果入筐、I3 放置工件并插销。独立阶段只测首果或工件。", "",
                      "| 任务与配置 | 目标 | 操作 | 接收装置 | 指令 |", "|---|---|---|---|---|"))
        for c in {c["condition"]: c for c in cases}.values():
            lines.append(f"| {c['condition']} | {c['task']} | {c['operation']} | {c['receiver']} | {c['instruction']} |")
    if custom:
        policies = {k: v for item in rows for k, v in item.get("motion_policy", {}).items()}
        if policies:
            lines.extend(("", "自定义阶段方法 " + "、".join(f"{k} = {v}" for k, v in policies)))
        lines.extend(("", "## 通过数 / 有判分的案例数", "",
                      "未测试或未满足前置条件显示为横线。制备轨迹不计入方法成绩。", "",
                      "| 方法 | " + " | ".join(stage_names) + " |",
                      "|---|" + "---:|" * len(stage_names)))
        for method, row in summary.items():
            cells = [f"{row['stages'][k]}/{row['entered'][k]}" if row["entered"][k] else "—"
                     for k in stage_names]
            lines.append(f'| {method} | ' + ' | '.join(cells) + ' |')
        lines.extend(("", "| 案例 | 方法 | 重放耗时 s | 计分时长 s |", "|---|---|---:|---:|"))
        for row in rows:
            if "scored_s" in row:
                lines.append(f"| {row['case_id']} | {row['method']} | "
                             f"{row['warmup_s']:.3f} | {row['scored_s']:.3f} |")
    if any(method in PLANAR_BACKENDS for method in summary):
        lines.extend(("", "| 平面方法 | 首选属于目标 / 配对案例 | 产生首选 / 配对案例 | 无抓姿 / 配对案例 |",
                      "| --- | ---: | ---: | ---: |"))
        for method in summary.keys() & set(PLANAR_BACKENDS):
            row = summary[method]
            n = row["paired_cases"]
            lines.append(f'| {method} | {row["first_target_owned"]}/{n} | '
                         f'{row["first_candidates"]}/{n} | {row["no_grasp"]}/{n} |')
    for dimension, title in dimensions:
        if not groups.get(dimension):
            continue
        lines.extend(("", f"## 按{title}汇总", "", "| 初态 | " + " | ".join(methods) + " |",
                      "| --- | " + " | ".join("---:" for _ in methods) + " |"))
        for label, methods_for_group in groups[dimension].items():
            counts = [f'{r["successes"]}/{r["paired_cases"]}' for r in methods_for_group.values()]
            lines.append(f"| {label} | " + " | ".join(counts) + " |")
    lines.extend(("", f"| 案例 | 方法 | 结果 | 仿真 s | {motion_label} m | 持续夹持 s |",
                  "| --- | --- | --- | ---: | ---: | ---: |"))
    for row in [*references, *rows]:
        link = Path(row["result_dir"]).relative_to(output) / "grasp.json"

        def artifact(path):
            # Isaac Lab writes absolute paths. Keep links usable when a run is copied.
            file = Path(path)
            return file.relative_to(output) if file.is_relative_to(output) else link.parent / file

        videos = row.get("videos", {})
        camera_names = {"base_camera": "前视", "ee_camera": "腕视",
                        "overview": "全景", "front": "前视", "wrist": "腕视"}
        video = "".join(f" · [{camera_names.get(name, name)}]({artifact(path)})"
                        for name, path in videos.items())
        if not video and row.get("video"):
            video = f' · [视频]({artifact(row["video"])})'
        duration = row.get("sim_seconds")
        duration_text = f"{duration:.2f}" if duration is not None else "—"
        diagnostics = row.get("diagnostics", {})
        artifacts = diagnostics.get("planar_grasp", {}).get("artifacts")
        if artifacts:
            video += f' · [裁剪与首选姿态]({link.parent / artifacts / "crop_and_first_grasp.png"})'
        rejection = ""
        if row["outcome"] == "no_grasp" and diagnostics.get("rejected_width_range_m"):
            smallest, largest = (1_000 * width for width in diagnostics["rejected_width_range_m"])
            closed, opened = (1_000 * width for width in diagnostics["gripper_width_limits_m"])
            predicted = f"{smallest:.1f}" if smallest == largest else f"{smallest:.1f}–{largest:.1f}"
            rejection = f" · 候选夹宽超限（预测 {predicted} mm，夹爪 {closed:.1f}–{opened:.1f} mm）"
        lines.append(f'| {row["case_id"]} | {row["method"]} | '
                     f'[{row["outcome"]}]({link}){rejection}{video} | {duration_text} | '
                     f'{row.get(distance_key, 0):.3f} | {row.get("continuous_hold_s", 0):.2f} |')
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(common) == len(cases) if custom and cases else bool(common)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["session"]:
        from .gpu_session import main as session
        return session(argv[1:])
    if argv[:1] == ["recovery"]:
        from .recovery.cli import main as recovery
        return recovery(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unified", action="store_true", help="Use the multi-scene FA-Hexa benchmark")
    parser.add_argument("--resident", action="store_true",
                        help="Run V5 in the selected GPU's existing Isaac session (session --help)")
    parser.add_argument("--jobs", nargs="+", choices=JOBS, help="Select V5 native work orders")
    parser.add_argument("--seeds", nargs="+", type=int, help="Select V5 native reset seeds")
    parser.add_argument("--expert", choices=EXPERTS, help="Record a fixed full-task demonstration")
    parser.add_argument("--grasp-retries", type=int, choices=(0, 1), default=0,
                        help="Separate scripted re-grasp baseline, disabled by default. Not a recovery test")
    parser.add_argument("--geometry-profile", choices=GEOMETRY_PROFILES,
                        help="V5 Geometry Search defaults to observed. Other profiles replay historical rules.")
    parser.add_argument("--stages", nargs="+", help="detection segmentation localization, approach, access (K3), or grasp transport place retreat")
    parser.add_argument("--motion-policy", action="append", default=[], metavar="STAGE=MODULE:PLANNER",
                        help="Replace one transfer planner using a local ToolRegistry-compatible function")
    parser.add_argument("--starts-from", type=Path, help="Replay a validated work-order trajectory")
    parser.add_argument("--cases", type=Path, help="Case JSON. Use a seeds list to select seeded starts.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--graspmolmo-choices", type=Path, help="Replay frozen selections with --references-from")
    parser.add_argument("--references-from", type=Path, help="Reuse the exact reference observations of an earlier run")
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, *ALL_VLA_METHODS), default=None,
                        help="Ordered grasp backends (V5: geometry, native benchmarks: geometry gpd ggcnn)")
    from .tools.execution import MODES, settings
    for key, choices in MODES.items():
        parser.add_argument("--" + key.replace("_", "-"), choices=choices)
    parser.add_argument("--crop-mode", choices=CROP_MODES,
                        help="Override the crop mode of each selected planar grasp backend")
    parser.add_argument("--crop-artifacts", action=argparse.BooleanOptionalAction, default=None,
                        help="Save crop and first-candidate visualizations (enabled by default for paired grasps)")
    parser.add_argument("--policy-url", help="OpenPI WebSocket endpoint for the official pi05_base")
    parser.add_argument("--finetuned-policy-url", help="OpenPI WebSocket endpoint for the benchmark fine-tuned checkpoint")
    parser.add_argument("--finetuned-checkpoint-id", help="Expected fine-tuned checkpoint identity")
    parser.add_argument("--references-only", action="store_true", help="Capture and validate starts before evaluating methods")
    parser.add_argument("--case-limit", type=int, help="Use the first N cases in specification order")
    parser.add_argument("--duration", type=float, default=18.)
    parser.add_argument("--worker-timeout", type=float)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Trials per simulator process for one planar method with frozen references")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._worker is not None:
        return worker(args._worker)
    if (args.jobs or args.seeds or args.grasp_retries or args.expert or args.resident) and not args.unified:
        parser.error("V5 work order settings require --unified")
    if args.resident and (args.motion_policy or args.config or
                          args.stages and args.stages[0] in ("detection", "segmentation", "localization")):
        parser.error("Resident simulations require built-in V5 settings and physical stages")
    if (args.jobs or args.seeds) and args.cases:
        parser.error("Use --cases or --jobs/--seeds")
    if args.expert:
        if (args.jobs or args.seeds or args.cases or args.methods or args.stages or args.grasp_retries
                or args.references_only or args.references_from or args.starts_from or args.config):
            parser.error("Expert demos fix the job, seed, backend and complete single-attempt protocol")
        method, seed = EXPERTS[args.expert]
        args.jobs, args.seeds, args.methods = [args.expert], [seed], [method]
        args.video = True
    if args.worker_timeout is None:
        args.worker_timeout = 3600. if args.unified and args.video else 900.
    if args.grasp_retries and (args.references_only or args.starts_from or
                               args.stages and args.stages[0] != "grasp"):
        parser.error("Live retries require an evaluation starting with grasp")
    if args.motion_policy and not args.starts_from:
        parser.error("Custom motion policies require an independent --starts-from run")
    if args.stages and args.stages[0] in ("detection", "segmentation", "localization"):
        if args.jobs or args.seeds:
            parser.error("Perception stages use the cases in --references-from")
        from .perception_eval import run
        return run(args, parser, ROOT)
    if args.starts_from:
        if args.methods or args.references_only or args.references_from:
            parser.error("--starts-from provides the method and references for stage replay")
        args.references_from = args.starts_from.resolve()
    args.methods = args.methods or (["geometry"] if args.unified else list(DEFAULT_METHODS))
    if args.geometry_profile and (not args.unified or "geometry" not in args.methods or args.expert
                                  or args.references_only or args.starts_from):
        parser.error("--geometry-profile requires a V5 geometry run outside fixed demos or replay")
    if args.resident and set(args.methods).intersection({"graspgen", "graspmolmo"}):
        parser.error("These backends launch their own GPU process and cannot reuse the resident allocator")
    if (len(set(args.methods)) != len(args.methods) or args.case_limit is not None and args.case_limit < 1
            or any(not math.isfinite(value) or value <= 0 for value in (args.duration, args.worker_timeout))):
        parser.error("Use unique methods, a positive case limit, and positive finite time limits")
    if args.references_only and args.references_from is not None:
        parser.error("--references-only captures fresh starts and cannot be combined with --references-from")
    chosen = set(args.methods)
    if args.grasp_retries and "gpd_amg" in chosen:
        parser.error("Live retries require end-effector control without a posture override")
    if args.batch_size < 1 or (args.batch_size > 1 and (args.references_from is None or
            len(chosen) != 1 or not chosen <= set(PLANAR_BACKENDS))):
        parser.error("Use a positive batch size. Batching requires one planar method and --references-from")
    if not args.references_only:
        if chosen.intersection(ZERO_SHOT_METHODS) and not args.policy_url:
            parser.error("--policy-url is required for zero-shot evaluation")
        if chosen.intersection(FINETUNED_METHODS) and not args.finetuned_policy_url:
            parser.error("--finetuned-policy-url is required for fine-tuned evaluation")
        if LEMON_FINETUNED in chosen and not args.finetuned_checkpoint_id:
            parser.error("--finetuned-checkpoint-id is required for the AM-Bench fine-tuned checkpoint")
    if args.finetuned_checkpoint_id is None and FINETUNED in chosen:
        args.finetuned_checkpoint_id = DEFAULT_MEAT_CHECKPOINT_ID
    from .cli import _load_config

    default_config = "ambench-lemon-grasp.json" if args.unified else "air-vla.json"
    config = _load_config((args.config or ROOT / "configs" / default_config).resolve(), None, None, controller="mpc")
    config["grasp_execution"].update({k: getattr(args, k) for k in MODES if getattr(args, k) is not None})
    if config["grasp_execution"]["closure_check"] == "position_or_contact":
        if not chosen <= set(PLANAR_BACKENDS) or config["grasp_execution"]["approach"] != "force_guarded":
            parser.error("position_or_contact requires planar backends and --approach force_guarded")
    if config["grasp_execution"] != settings({}) and (chosen - set(GRASP_POSE_BACKENDS)):
        parser.error("Execution-layer options require pose backends only")
    crop_modes = {}
    for method in args.methods:
        if method in PLANAR_BACKENDS:
            options = config["backends"].setdefault(method, {})
            options["crop_mode"] = args.crop_mode or crop_mode(options)
            enabled = options.get("save_crop_artifacts", True) if args.crop_artifacts is None else args.crop_artifacts
            options["save_crop_artifacts"] = enabled
            crop_modes[method] = {key: options[key] for key in ("crop_mode", "save_crop_artifacts")}
    benchmark = config["benchmark"]
    lemon = benchmark == "ambench"
    default_cases = "configs/grasp-cases.json"
    if args.unified:
        if any(item["crop_mode"] != "target_center" for item in crop_modes.values()):
            parser.error("Unified work orders uses the target-centred planar crop")
        if (benchmark != "ambench" or config["platform"] != "fa_hexa" or chosen - {*METHODS, SUPPORT}
                or config["env_profile"] != "FAHexa-Abs-MPC"
                or config["observations"] != {"cameras": ["wrist"], "depth_source": "sensor"}
                or args.batch_size != 1 or args.graspmolmo_choices or args.duration != 18.):
            parser.error("Unified work orders requires FA-Hexa, grasp backends, live selection, 18 s and batch size 1")
        if config["grasp_execution"] != settings({}) or args.crop_mode:
            parser.error("Unified work orders fixes execution and crop settings per backend")
        lemon = False
        benchmark = config["benchmark"] = unified.NAME
        if SUPPORT in chosen:
            config["plugins"] = ["ambench_harness.unified.experts:register"]
        default_cases = "configs/work-orders.json"
    elif lemon:
        default_cases = "configs/grasp-lemon-cases.json"
    elif chosen and chosen <= set(VLA_METHODS):
        default_cases = "configs/grasp-meat-can-vla-scene-reset.json"
    spec_path = args.cases or ROOT / default_cases
    spec = read_json(spec_path)
    try:
        if args.unified:
            if args.jobs:
                spec["jobs"] = args.jobs
            if args.seeds:
                spec["seeds"] = args.seeds
            cases = unified.build_cases(spec)[:args.case_limit]
            task_hash = unified.fingerprint()
        elif lemon:
            from .ambench_grasp import START_DISTANCE_M, TASK, WITHDRAWAL_M, build_cases as build_lemon_cases

            if config["platform"] != "fa_hexa" or config["env_profile"] != "FAHexa-Abs-MPC":
                parser.error("LemonHarvesting grasp trials use the native FA-Hexa absolute end-effector MPC")
            if set(VLA_METHODS) & set(args.methods):
                parser.error("The AIR-VLA pi0.5 policies require Panda joints and cannot use FA-Hexa")
            if config["observations"] != {"cameras": ["wrist"], "depth_source": "sensor"}:
                parser.error("LemonHarvesting grasp trials require wrist RGB-D")
            cases = build_lemon_cases(spec)[:args.case_limit]
            task_dir = ROOT / "benchmarks/ambench/source/ambench/ambench/tasks/lemon_harvesting"
            task_hash = hashlib.sha256(b"".join(file.read_bytes() for file in sorted(task_dir.glob("*.py")))).hexdigest()
        else:
            if config["platform"] != "quad_panda":
                parser.error("AIR-VLA grasp trials use Quad Panda and MPC")
            if set(LEMON_VLA_METHODS) & set(args.methods):
                parser.error("The Lemon VLA baselines require LemonHarvesting")
            cases = build_cases(spec, config["air_vla"]["task_file"])[:args.case_limit]
            task_hash = airvla.provenance(config["air_vla"])["task_sha256"]
    except (KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    if (args.stages or args.starts_from) and not args.unified:
        parser.error("Stage selection requires --unified")
    if args.unified:
        from .unified.stages import START_PHASE, selection
        try:
            if args.stages == ["access"] and all(c.get("job") == "K3" for c in cases):
                selected = args.stages
            else:
                selected = selection(args.stages)
        except ValueError as exc:
            parser.error(str(exc))
        if (selected[0] in START_PHASE) != bool(args.starts_from):
            parser.error("Starting at transport, place or retreat requires --starts-from and vice versa")
        if args.starts_from:
            args.methods = ["quintic"]
            chosen = set(args.methods)
            crop_modes = {}
        motion = {}
        for option in args.motion_policy:
            key, _, planner = option.partition("=")
            module, _, name = planner.partition(":")
            if (key not in selected or key in motion or not name.isidentifier()
                    or not all(part.isidentifier() for part in module.split("."))):
                parser.error("Use one STAGE=MODULE:PLANNER per selected motion stage")
            motion[key] = planner
        config["stage_eval"] = dict(stages=selected, motion=motion, grasp_retries=args.grasp_retries,
                                    source=str(args.starts_from.resolve()) if args.starts_from else None)
    manifest = {"benchmark": benchmark, "cases": cases, "methods": args.methods,
                "camera": "wrist", "depth": "sensor", "target": "simulator_instance_mask",
                "duration_s": args.duration, "video": args.video, "platform": config["platform"],
                "controller": "mpc", "success_protocol": "grasp_lift_hold_v1",
                "motion_profile": "control_tick_quintic", "task_catalogue": task_hash}
    historical = bool(args.expert)
    if "geometry" in chosen:
        options = config["backends"]["geometry"]
        profile = "legacy" if args.expert else args.geometry_profile or geometry_profile(options)
        options["profile"] = manifest["geometry_profile"] = profile
        historical = profile != DEFAULT_GEOMETRY_PROFILE
        manifest["historical_geometry"] = historical
    if historical:
        # The entire cohort, including its references, uses one execution protocol.
        config["historical"] = True
        manifest.update(historical=True, baseline=False)
        if not args.unified:
            execution = config["grasp_execution"]
            execution.update(historical=True)
            if execution["self_filter"] == "auto":
                execution["self_filter"] = "legacy"
    elif config.get("historical") or config["grasp_execution"].get("historical"):
        parser.error("Historical settings require an explicit historical Geometry Search profile")
    if args.unified:
        from .tools.contact_guard import contact_thresholds
        manifest["run_type"] = ("expert_demo" if args.expert else "live_retry" if args.grasp_retries
                                else "stage_replay" if args.starts_from else "single_attempt")
        if args.expert:
            manifest.update(expert=args.expert, baseline=False)
        if args.grasp_retries:
            from .unified.recovery import policy
            manifest.update(retry_policy=policy(), baseline=False, policy_kind="scripted_regrasp")
        executions = {m: unified.execution(m, historical=historical) for m in args.methods}
        manifest["contact_stop_n"] = {k: value for m, opts in executions.items()
                                      for k, value in contact_thresholds([m], opts).items()}
        manifest.update(physics_hz=unified.HZ, grasp_mpc_hz=unified.HZ,
                        scene="seeded_usd", status="pilot", env_profile=config["env_profile"],
                        workspace_m=[unified.POS_MIN, unified.POS_MAX],
                        extraction_m=.10, hold_s=.50,
                        execution_by_method=executions)
        from .unified.missions import PROTOCOL as ORDER_PROTOCOL, duration
        manifest.update(success_protocol=ORDER_PROTOCOL, grasp_budget_s=args.duration,
                        stage_eval=config["stage_eval"], mpc_initial_guess="level_hover_at_reset",
                        duration_s=max(duration(c, args.duration) for c in cases),
                        budget_by_case_s={c["id"]: duration(c, args.duration) for c in cases},
                        arm_reference_deg={c["condition"]: c["arm_init_deg"] for c in cases},
                        jobs=sorted({c["job"] for c in cases}),
                        operation_types=sorted({c["operation"] for c in cases}))
    if os.environ.get("ACADOS_SOURCE_DIR"):
        acados = Path(os.environ["ACADOS_SOURCE_DIR"]).resolve()
        threads = acados / "solver-threads"
        if threads.is_file():
            manifest["parallel_acados"] = {
                "path": str(acados),
                "compiled_threads": int(threads.read_text()),
                "library_sha256": hashlib.sha256((acados / "lib/libacados.so").read_bytes()).hexdigest(),
            }
    if not lemon and spec.get("scene_spawn") is not None:
        if not args.references_only and not chosen <= set(VLA_METHODS):
            parser.error("Scene-reset grasp evaluation uses the full-trajectory AIR-VLA policy")
        manifest.update(start_protocol="scene_reset_policy_from_step_zero",
                        restore_robot_after_settling=spec["scene_spawn"].get("restore_after_settling", False),
                        camera="four_training_rgb_views", depth=None, target="language_instruction")
    if not lemon and spec.get("approach_profile") is not None:
        if chosen.intersection(VLA_METHODS) and not args.references_only:
            parser.error("The full-trajectory AIR-VLA checkpoint must start at scene reset. "
                         "Use the native AIR-VLA policy evaluator or the VLA scene-reset case specification.")
        manifest["start_protocol"] = "scene_reset_then_recorded_approach"
        manifest["approach_alignment"] = ("historical_simulator_translation" if historical
                                          else "recorded_waypoints")
    if lemon:
        manifest.update(task=TASK, success_protocol="official_lemon_grasp_detach_then_hold_0.5s",
                        wrist_start_wall_offset_m=START_DISTANCE_M, withdrawal_m=WITHDRAWAL_M,
                        graspgen="Panda checkpoint; source TCP retargeted to FA-Hexa",
                        unavailable_methods={name: "checkpoint requires seven Panda joints" for name in VLA_METHODS})
    pose_protocols = {
        "geometry": "observed_cloud_gripper_insertion_search",
        "ggcnn": "author_kinova_open_loop_perception",
        "grconvnet_v2": "author_baxter_grasp_generator",
        "gpd": "GPD 15-channel, positive class, IKFast Rotation3D, OpenRAVE points and Eq. (1)",
        "gpd_amg": "GPD 15-channel, AMG select_live, symmetric turn then arm and base travel",
        "graspgen": "author_object_demo_diffusion",
        "graspmolmo": "M2T2 + GraspMolmo",
    }
    selected_protocols = {method: pose_protocols[method] for method in args.methods if method in pose_protocols}
    if selected_protocols:
        manifest["grasp_pose_protocols"] = selected_protocols
    if crop_modes:
        manifest["planar_grasp_crops"] = crop_modes
    if set(chosen) & {"gpd", "gpd_amg"}:
        manifest["gpd_hand_geometry"] = config["backends"].get("gpd", {}).get("hand_geometry", "robot")
    if args.graspmolmo_choices is not None:
        if ("graspmolmo" not in chosen or args.references_from is None
                or args.references_only or not args.graspmolmo_choices.is_dir()):
            parser.error("--graspmolmo-choices requires a choices directory, graspmolmo and --references-from")
        config["backends"].setdefault("graspmolmo", {})["_choices"] = str(args.graspmolmo_choices.resolve())
    if "graspmolmo" in chosen:
        manifest["graspmolmo"] = {
            "mode": "replay" if args.graspmolmo_choices else "live",
            "choices": str(args.graspmolmo_choices.resolve()) if args.graspmolmo_choices else None,
            "task_instruction": True, "mask_filters_candidates": False,
        }
    if "graspgen" in chosen:
        manifest["graspgen_filter_collisions"] = config["backends"].get("graspgen", {}).get("filter_collisions", False)
    if "geometry" in chosen:
        manifest["geometry_insertion_ranking"] = config["backends"]["geometry"]["insertion_ranking"]
    if "grconvnet_v2" in chosen:
        manifest["grconvnet_v2_projection_depth"] = config["backends"]["grconvnet_v2"]["projection_depth"]
    if not args.unified:
        manifest["grasp_execution"] = config["grasp_execution"]
    if not args.references_only and config["grasp_execution"]["approach"] == "force_guarded":
        from .tools.contact_guard import contact_thresholds
        manifest["contact_stop_n"] = contact_thresholds(args.methods, config["grasp_execution"])
    manifest["references_only"] = args.references_only
    if args.batch_size > 1:
        manifest.update(batch_size=args.batch_size, grasp_mpc_hz=120 if lemon else 50,
                        render_hz=120 if lemon else "on_demand")
    if chosen.intersection(VLA_METHODS) and any(case["target"] != "/World/meat_can" for case in cases):
        parser.error("Paired AIR-VLA policies currently support the meat-can task")
    for method in args.methods:
        if method not in ALL_VLA_METHODS:
            continue
        fine_tuned = method in FINETUNED_METHODS
        policy = {
            "checkpoint": args.finetuned_checkpoint_id if fine_tuned else "pi05_base",
            "policy_url": args.finetuned_policy_url if fine_tuned else args.policy_url,
        }
        if lemon:
            policy.update(fine_tuned_on_ambench=fine_tuned, openpi_config=AMBENCH_OPENPI_CONFIG,
                          observations=["wrist_rgb", "measured_ee_pose", "measured_gripper_width"],
                          prompt=LEMON_VLA_PROMPT, motion_profile="official_ee_local_relative_20hz_8_steps_per_chunk",
                          first_frame="reference_wrist_rgb")
        else:
            policy.update(fine_tuned_on_air_vla=fine_tuned, observations=["four_training_rgb_views", "joint_state"],
                          prompt=MEAT_TRAINING_PROMPT, action_adapter="airvla_hybrid_12d_to_ee8",
                          motion_profile="native_policy_20hz")
        manifest[method] = policy
    if args.references_from is not None:
        args.references_from = args.references_from.resolve()
        prior = read_json(args.references_from / "manifest.json")
        if ("approach_alignment" in manifest and prior.get(
                "approach_alignment", "historical_simulator_translation") != manifest["approach_alignment"]):
            parser.error("Recorded approach alignment differs from the reference run")
        if args.unified and prior.get("success_protocol") != manifest["success_protocol"]:
            parser.error("Stage source must match the task protocol and contain verified starts")
        by_id = {case["id"]: case for case in prior["cases"]}
        task_hash = prior.get("task_catalogue") or prior.get("environment", {}).get("task_sha256")
        if (not all(by_id.get(case["id"]) == case for case in cases)
                or task_hash != manifest["task_catalogue"]):
            parser.error("Reference run and requested case definitions or task catalogue differ")
        if args.unified and not args.dry_run:
            for case in cases:
                folder = args.references_from / case["id"]
                if not (folder / "reference/grasp.json").is_file():
                    parser.error(f"Incomplete reference at {folder}")
                if args.starts_from:
                    from .unified.stages import Prefix
                    try:
                        Prefix(args.starts_from, case, selected[0])
                    except (ValueError, KeyError, OSError) as error:
                        parser.error(f"Invalid stage source at {folder}: {error}")
        manifest["references_from"] = str(args.references_from)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required for a simulation run")
    if args.resident:
        from .gpu_session import ready
        try:
            args.session = manifest["session"] = ready()
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
    from .tools import make_episode_registry

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.unified:
        from .unified.scene import build
        room = build(Path(os.environ.get("AIRVLA_ROOT", ROOT / "benchmarks/air_vla")).resolve(), output, cases)
        config["unified_root"] = str(output)
        manifest["room"] = room
        if args.references_from is not None:
            previous = prior.get("room", {})
            if any(previous.get(key, {}).get(k) != v for key, items in room.items() for k, v in items.items()):
                parser.error("Unified scene or source assets differ from the reference run")
    # Validation can itself load a network on CUDA. In resident mode the
    # registry is built at inference time, inside the process that owns the pool.
    for method in (() if args.references_only or args.resident else args.methods):
        if method in ALL_VLA_METHODS or method == "quintic":
            continue
        options = {**config, "methods": {"grasp_pose": method},
                   "backends": {**config.get("backends", {}),
                                "gpd": {**config.get("backends", {}).get("gpd", {}), "trace": False}}}
        make_episode_registry(options, output, cases[0]["seed"])
    write_json(output / "manifest.json", manifest)
    if args.batch_size > 1:
        return run_batches(output, cases, config, args)
    references, trials = [], []
    complete = False
    for case in cases:
        directory = output / case["id"]
        directory.mkdir()
        reference = directory / "reference"
        row = (run_trial(reference, reference, case, "capture", config, args)
               if args.references_from is None else reuse_reference(args.references_from, reference, case))
        references.append(row)
        if lemon:
            summarize(output, references, trials, () if args.references_only else args.methods,
                      cases=cases, benchmark=benchmark)
        if row["outcome"] == "reference_ready" and not args.references_only:
            for method in args.methods:
                trials.append(run_trial(directory / method, reference, case, method, config, args))
                summarize(output, references, trials, args.methods, cases=cases, benchmark=benchmark)
                if args.resident and trials[-1].get("infrastructure_error"):
                    return 1
        complete = summarize(output, references, trials, () if args.references_only else args.methods,
                             cases=cases, benchmark=benchmark)
        if args.resident and row.get("infrastructure_error"):
            return 1
    if args.references_only:
        complete = all(row["outcome"] == "reference_ready" for row in references)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
