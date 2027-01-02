"""Sensor-only X650 tabletop experiment. No expert masks, routes or placement points."""
import argparse
from collections import Counter
import fcntl
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys
from scripts import x650_rgb_service as service

from ambench_harness.x650 import tabletop_policy as skills, tabletop_trial as trial, tabletop_wire as wire
from ambench_harness.x650 import physics_device, ros_control, workcell
from ambench_harness.x650.evaluation.plan import RECOVERY_BUDGETS
from scripts import x650_benchmark as batch, x650_parallel as parallel
from ambench_harness.x650 import tabletop_choice as choice

MODULE = "scripts.x650_tabletop"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load(path):
    return json.loads(path.read_text())


def _assert(test, reason):
    if not test:
        raise ValueError(reason)


def _axes(modes, responses, conditions, jobs, seeds):
    for selected, allowed in ((modes, RECOVERY_BUDGETS), (responses, skills.RESPONSES),
                              (conditions, trial.CONDITIONS), (jobs, trial.JOBS)):
        _assert(selected and set(selected) <= set(allowed) and len(selected) == len(set(selected)), "Bad run axes")
    _assert(seeds and len(seeds) == len(set(seeds)) and
            all(type(s) is int and s >= 0 for s in seeds), "Bad seed list")
    return [["-".join((mode, response, condition)), job, seed]
            for seed, condition, mode, response, job in product(seeds, conditions, modes, responses, jobs)]


def stage_sources():
    """Keep stage modules distinct from older files with the same basename."""
    from ambench_harness.x650 import stages
    folder = Path(stages.__file__).parent
    return {"stages/"+name+".py": digest(folder/(name+".py")) for name in ("__init__", *stages.STAGES)}


def _sources():
    folder = Path(trial.__file__).parent
    paths = [folder/(s+".py") for s in (
        "physics_device", "isaac_plant", "tabletop_policy", "tabletop_trial", "tabletop_choice", "tabletop_wire", "rgbd", "l1", "cloud_grasp",
        "cloud_execution", "cloud_strips", "grasp_safety", "point_region", "workcell", "flight", "wrist_geometry")]
    paths.extend([folder.parent/"unified"/"interiors.py", folder.parent/"unified"/"missions.py",
                  Path(parallel.__file__), Path(__file__), Path(service.__file__), Path(service.process.__file__)])
    paths.extend(folder/(s+".py") for s in ("ros_control", "ros_wire", "ros_solver", "mpc", "arc_nmpc",
                 "arc_native", "arc_ocp", "fast_control", "model", "allocation", "agent_tools", "side_motion"))
    paths.extend([folder.parent/"agent"/"harness.py", folder/"arc_native.c",
                  ros_control.INTEGRATION/"arc_x650"/"lockstep.py", ros_control.INTEGRATION/"arc_x650"/"endpoint.py"])
    return {f.name:digest(f) for f in paths} | stage_sources()


def _runtime(modes, transport):
    if "dynamic" in modes:
        from scripts import x650_visual_harness as visual
        return visual._sources(), visual.planner_id("dynamic", transport)
    return _sources(), None


def _budget(cells):
    counts = [RECOVERY_BUDGETS[arm.split("-")[0]] for arm, _, _ in cells]
    return max(counts), sum(counts)


def _selector(plan, folder, cell, live):
    arm, job, seed = cell
    if not arm.startswith("dynamic-"):
        return None
    from scripts import x650_visual_harness as visual
    instruction = workcell.make_case(seed, job)["instruction"]
    if not live:
        _assert(_load(folder/"case.json")["instruction"] == instruction, "Wrong public order")
    return visual.selection(folder, instruction, live, "dynamic", arc=bool(plan["arc_planner_sha256"]))


def _files(folder):
    return {p.name:digest(p) for p in sorted(folder.iterdir())
            if p.is_file() and p.name != "exit.json"}


def _command(mode, root, cell, kit):
    return [sys.executable, "-uB", "-m", MODULE, mode, str(root), *map(str, cell), str(kit)]


def _worker(args):
    root, cell = args.root, [args.arm, args.job, args.seed]
    plan = _load(root/"plan.json")
    _assert(cell in plan["cells"] and _runtime(plan["modes"], plan["transport"])
            == (plan["sources"], plan["arc_planner_sha256"]), "Unexpected worker or source change")
    out = parallel.folder(root, cell)
    if args.cmd == "_flight":
        with ros_control.session(plan["transport"], plan["solver"]):
            return trial.run(args.job, args.seed, out, args.arm.split("-"), args.kit, plan["solver"],
                             lambda rgb, instruction:service.question(skills.ground_prompt(instruction), rgb), plan["video"],
                             paired_language=plan["protocol"] == choice.PROTOCOL, device=physics_device.planned(plan),
                             select_skill=_selector(plan, out, cell, True))
    with (args.kit/".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = digest(root/"plan.json")
        child = subprocess.run(_command("_flight", root, cell, args.kit), pass_fds=(lock.fileno(),))
        if out.is_dir():
            batch._save(out/"exit.json", dict(returncode=child.returncode, plan_sha256=receipt, files=_files(out)))
        return child.returncode


def inspect(root, cell, track=None):
    folder = parallel.folder(root, cell)
    receipt = _load(folder/"exit.json")
    _assert(type(receipt["returncode"]) is int and receipt["returncode"] == 0 and
            receipt["plan_sha256"] == digest(root/"plan.json") and receipt["files"] == _files(folder)
            and not (folder/"failure.txt").exists(), "Changed flight files or abnormal worker exit")
    plan = _load(root/"plan.json")
    physics_device.verify(_load(folder/"result.json"), physics_device.planned(plan))
    ros_control.verify(folder, plan["transport"])
    arm, job, seed = cell
    if arm.startswith("vlm-"):
        meta = _load(folder/"grounding.json")
        _assert(meta["config_sha256"] == plan["model_config_sha256"] and
                meta["checkpoint"] == Path(plan["model"]).name and meta["dtype"] == "bfloat16",
                "Different model checkpoint")
    row = trial.verify(folder, arm.split("-"), job, seed, video=plan["video"],
                       paired_language=plan["protocol"] == choice.PROTOCOL, require_rgb_hash="calls_per_cell" in plan,
                       select_skill=_selector(plan, folder, cell, False))
    if arm.startswith("depth-"):
        count = len(list(folder.glob("*_reply.json"))) + int((folder/"grounding.json").is_file())
    else:
        count = len(list(service.model_records(folder, plan)))
    _assert(count == row["model_calls"] and count <= RECOVERY_BUDGETS[arm.split("-")[0]], "Invalid model calls")
    return dict(json.loads(wire._json(row)), method=arm)


def report(root):
    plan = _load(root/"plan.json")
    expected = _axes(*(plan[k] for k in ("modes", "responses", "conditions", "jobs", "seeds")))
    _assert(expected == plan["cells"] and _runtime(plan["modes"], plan["transport"])
            == (plan["sources"], plan["arc_planner_sha256"])
            and plan["protocol"] in (trial.PROTOCOL, choice.PROTOCOL), "Mismatched protocol or schedule")
    rows = [inspect(root, c) for c in expected]
    limit, budget = _budget(expected)
    if budget:
        _assert(plan["calls_per_cell"] == limit and plan["model_budget"] == budget, "Wrong model budget")
        _assert(service.audit_calls(root, plan) == sum(row["model_calls"] for row in rows),
                "Unaccounted model calls")
    summary = {}
    for arm in sorted(set(c[0] for c in expected)):
        for job in plan["jobs"]:
            group = [r for r in rows if r["job"] == job and r["method"] == arm]
            summary[arm+"/"+job] = dict(
                planned=len(group), completed=sum(r["success"] for r in group),
                grasped=sum(r["stages"]["grasp"] is True for r in group),
                replanned=sum(r["replans"] > 0 for r in group),
                attempted=sum(r["manipulation_attempts"] for r in group),
                reasons=dict(Counter(r.get("detail") or r["outcome"] for r in group)),
                decisions=sum(r["model_calls"] for r in group))
    result = dict(protocol=plan["protocol"], verified=len(rows), rows=rows, summary=summary,
                  **physics_device.options(physics_device.planned(plan)))
    if plan["protocol"] == choice.PROTOCOL:
        _assert(set(plan["jobs"]) == set(trial.JOBS), "Missing second language instruction")
        result["pairs"] = []
        for arm in sorted({c[0] for c in expected}):
            for seed in plan["seeds"]:
                folders = [parallel.folder(root, [arm, job, seed]) for job in trial.JOBS]
                pair = choice.compare(*folders)
                group = [r for r in rows if r["seed"] == seed and r["method"] == arm]
                pair.update(method=arm, selected=sum(r["choice"]["selected"] == "target" for r in group),
                            protected=sum(r["choice"]["protected"] for r in group),
                            delivered=sum(r["success"] for r in group))
                result["pairs"].append(pair)
    return result


def compare_summary(fresh, saved):
    """Allow roundoff in the recomputed geometric clearance only, in metres."""
    if set(fresh) != set(saved) or not isinstance(saved.get("rows"), list):
        raise ValueError("Invalid summary fields")
    cleaned = []
    for observed, archived in zip(fresh["rows"], saved["rows"], strict=True):
        row = dict(archived)
        if "clearance_m" in observed and "clearance_m" in archived:
            a, b = observed["clearance_m"], archived["clearance_m"]
            if type(a) is type(b) is float and math.isfinite(a) and math.isfinite(b) and abs(a-b) <= 1e-12:
                row["clearance_m"] = a
        cleaned.append(row)
    _assert(wire._json(fresh) == wire._json(dict(saved, rows=cleaned)), "Stored summary differs from replay")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="cmd", required=True)
    for name in ("_launch", "_flight"):
        worker = commands.add_parser(name)
        worker.add_argument("root", type=Path)
        worker.add_argument("arm")
        worker.add_argument("job")
        worker.add_argument("seed", type=int)
        worker.add_argument("kit", type=Path)
    commands.add_parser("verify").add_argument("--input", required=True, type=Path)
    run = commands.add_parser("run")
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--jobs", choices=trial.JOBS, nargs="+", default=list(trial.JOBS))
    run.add_argument("--seed", type=int, nargs="+", required=True)
    run.add_argument("--modes", choices=RECOVERY_BUDGETS, nargs="+", default=["depth"])
    run.add_argument("--responses", choices=skills.RESPONSES, nargs="+", default=["feedback"])
    run.add_argument("--conditions", choices=trial.CONDITIONS, nargs="+", default=["nominal"])
    run.add_argument("--transport", choices=ros_control.MODES, default="direct")
    run.add_argument("--physics-device", choices=physics_device.WORKER_DEVICES, default=physics_device.DEFAULT)
    run.add_argument("--gpu", type=int, nargs="+", required=True)
    run.add_argument("--min-disk-gib", type=float, default=8.)
    run.add_argument("--per-gpu", type=int, default=2)
    run.add_argument("--kit-roots", type=Path, nargs="+", required=True)
    run.add_argument("--arc-solver", type=Path, required=True)
    run.add_argument("--model", type=Path)
    run.add_argument("--model-gpu", type=int)
    run.add_argument("--video", action="store_true")
    run.add_argument("--paired-language", action="store_true",
                     help="Both articles in one scene. Counterbalance positions and change only the instruction.")
    run.add_argument("--dry-run", action="store_true")
    args = cli.parse_args(argv)
    if args.cmd.startswith("_"):
        return _worker(args)
    if args.cmd == "verify":
        fresh = report(args.input)
        compare_summary(fresh, _load(args.input/"summary.json"))
        print(json.dumps(fresh["summary"], indent=2))
        return 0

    cells = _axes(args.modes, args.responses, args.conditions, args.jobs, args.seed)
    args.output = root = args.output.resolve()
    args.kit_roots = [p.resolve() for p in args.kit_roots]
    if (len(set(args.kit_roots)) != len(args.kit_roots) or len(set(args.gpu)) != len(args.gpu)
            or min(args.gpu) < 0 or args.per_gpu < 1 or not 0 < args.min_disk_gib < float("inf")
            or any(k.is_relative_to(root) or root.is_relative_to(k) for k in args.kit_roots)):
        cli.error("Use distinct GPU IDs and independent Kit caches")
    if args.paired_language and set(args.jobs) != set(trial.JOBS):
        cli.error("Paired language experiments require both instructions for every layout")
    if args.paired_language and "dynamic" in args.modes:
        cli.error("Dynamic recovery requires a single public order")
    protocol = choice.PROTOCOL if args.paired_language else trial.PROTOCOL
    sources, planner = _runtime(args.modes, args.transport)
    plan = dict(protocol=protocol, transport=args.transport, cells=cells, jobs=args.jobs, seeds=args.seed,
                modes=args.modes, responses=args.responses, conditions=args.conditions,
                video=args.video, solver=str(args.arc_solver.resolve()),
                min_disk_gib=args.min_disk_gib, sources=sources, arc_planner_sha256=planner,
                **physics_device.options(args.physics_device))
    limit, budget = _budget(cells)
    if budget:
        if (args.model is None or args.model_gpu is None or args.model_gpu in args.gpu
                or args.model_gpu < 0):
            cli.error("VLM requires a local checkpoint and a separate GPU")
        if budget > service.MAX_BATCH:
            cli.error("Split VLM studies into at most 512 model requests")
        plan.update(model=str(args.model.resolve()), model_gpu=args.model_gpu,
                    calls_per_cell=limit, model_budget=budget,
                    model_config_sha256=digest(args.model/"config.json"))
    if args.dry_run:
        print(json.dumps(plan))
        return 0
    _assert(args.arc_solver.is_dir() and set(args.gpu) <= set(parallel.resources(root.parent)[3]),
            "Unavailable solver or GPU")
    root.mkdir(exist_ok=False)
    batch._save(root/"plan.json", plan)
    for folder in [*args.kit_roots, *(root/arm for arm in set(c[0] for c in cells))]:
        folder.mkdir(exist_ok=True, parents=True)
    with service.session(root, plan):
        status = parallel.schedule(args, cells, launch_command=lambda a,c,k:_command("_launch", root, c, k),
                                   inspect_result=inspect)
    if status:
        return status
    verified = report(root)
    batch._save(root/"summary.json", verified)
    print(json.dumps(verified["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
