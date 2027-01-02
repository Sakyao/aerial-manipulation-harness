"""Internal worker of scripts/x650_eval.py for the two local view stages."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys

from scripts import (x650_parallel as parallel, x650_rgb_service as service, x650_tabletop as recovery,
                     x650_visual_harness as visual)
from .. import arc_planning, physics_device, ros_control
from . import inspection, phases, plan, results

MODULE = "ambench_harness.x650.evaluation.inspection_runner"
require, read = plan.require, results.read


def sources():
    base = Path(__file__).resolve().parent
    files = [Path(__file__), base/"inspection.py", base/"phases.py", base/"plan.py",
             base.parent.parent/"agent"/"observation.py"]
    files.extend(base.parent/name for name in ("view_tools.py", "expert_view.py", "entry_bank.py",
                 "wall_keyframes.json", "grasp_stage.py", "benchmark.py"))
    return {**visual._sources(), **{p.name: results.digest(p) for p in files}}


def grid(phase, methods, jobs, seeds):
    require(plan.unique(jobs, plan.JOBS) and plan.unique(seeds)
            and all(type(i) is int and i >= 0 for i in seeds)
            and phase in plan.VIEW_METHODS and plan.unique(methods, plan.VIEW_METHODS[phase]),
            "Invalid independent observation matrix")
    return [[f"{method}-{i}", j, s] for s in seeds for j in jobs
            for i in range(1, plan.targets(j)+1) for method in methods]


def parse(name):
    label, index = name.rsplit("-", 1)
    method, _, error = label.partition("@")
    if error == "mirror":
        return label, int(index), 0
    return method, int(index), int(error or 0)


def registration(methods, transport):
    if plan.uses_arc_planner(methods):
        require(transport == "ros2", "Native ARC planning requires ROS 2")
        return arc_planning.fingerprint()
    if transport == "ros2" and any(map(plan.dynamic_view, methods)) and arc_planning.configured():
        return arc_planning.fingerprint()
    return None


def model_budget(cells):
    return sum(plan.dynamic_view(parse(label)[0]) for label, _, _ in cells)


def check(root):
    meta = read(root/"plan.json")
    budget = model_budget(meta["cells"])
    require(("model" in meta) == bool(budget) and meta.get("model_budget", 0) == budget <= service.MAX_BATCH
            and (not budget or meta["calls_per_cell"] == 1), "Wrong decision budget")
    require(meta["protocol"] == inspection.PROTOCOL and meta["sources"] == sources()
            and meta["arc_planner_sha256"] == registration(meta["methods"], meta["transport"])
            and meta["cells"] == grid(meta["phase"], meta["methods"], meta["jobs"], meta["seeds"])
            and meta["transport"] in ros_control.MODES and meta["layout"] in ("fixed", "seeded"),
            "Unregistered inspection or changed sources")
    return meta


def inspect(root, cell, track=None):
    meta = check(root)
    require(list(cell) in meta["cells"], "Unknown station")
    folder = parallel.folder(root, cell)
    receipt = read(folder/"exit.json")
    require(receipt["plan_sha256"] == results.digest(root/"plan.json") and receipt["returncode"] == 0
            and not (folder/"failure.txt").exists() and receipt["files"] == recovery._files(folder),
            "Different evidence or unscored station")
    label, job, seed = cell
    dynamic = plan.dynamic_view(parse(label)[0])
    replies = {f.name for f in folder.glob("*_reply.json")}
    require(replies == ({"tool_1_reply.json"} if dynamic else set()) and not (folder/"grounding.json").exists(),
            "Unaccounted inspection reply")
    if dynamic:
        require(len(list(service.model_records(folder, meta))) == 1, "Missing inspection decision")
    fresh = inspection.replay(folder, job, seed, meta, *parse(label))
    require(sum(len(r.get("tools", ())) for r in fresh["trace"]) == int(dynamic), "Changed tool call count")
    return dict(fresh, method=label.rsplit("-", 1)[0], receipt_sha256=results.digest(folder/"exit.json"))


def command(action, root, cell, kit):
    return [sys.executable, "-uB", "-m", MODULE, action, str(root), *map(str, cell), str(kit)]


def worker(args):
    root, kit, cell = args.root, args.kit, [args.group, args.job, args.seed]
    meta = check(root)
    require(cell in meta["cells"], "Unknown cell")
    folder = parallel.folder(root, cell)
    if args.action == "_flight":
        return inspection.fly(args.job, args.seed, folder, kit, meta, *parse(args.group))
    with (kit/".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fingerprint = results.digest(root/"plan.json")
        p = subprocess.run(command("_flight", root, cell, kit), pass_fds=(lock.fileno(),))
        if folder.is_dir():
            recovery.batch._save(folder/"exit.json", dict(plan_sha256=fingerprint, returncode=p.returncode,
                                                         files=recovery._files(folder)))
        return p.returncode


def report(root):
    meta = check(root)
    rows = [inspect(root, c) for c in meta["cells"]]
    if "model" in meta:
        require(service.audit_calls(root, meta) == meta["model_budget"], "Unaccounted method choices")
    return dict(protocol=inspection.PROTOCOL, phase=meta["phase"], verified=len(rows), rows=rows,
                **physics_device.options(physics_device.planned(meta)))


def run(args):
    cells = grid(args.phase, args.methods, args.jobs, args.seed)
    root = args.output = args.output.resolve()
    args.kit_roots = [p.resolve() for p in args.kit_roots]
    require(not root.exists() and args.arc_solver.is_dir() and plan.unique(args.kit_roots)
            and all(not k.is_relative_to(root) and not root.is_relative_to(k)
                    for k in [*args.kit_roots, args.arc_solver.resolve()])
            and plan.unique(args.gpu) and min(args.gpu) >= 0 and args.per_gpu > 0
            and 0 < args.min_disk_gib < math.inf, "Invalid storage or resources")
    if args.transport == "ros2":
        ros_control.settings()
    meta = dict(protocol=inspection.PROTOCOL, phase=args.phase, jobs=args.jobs, seeds=args.seed,
                cells=cells, methods=args.methods, layout=args.industrial_layout, transport=args.transport,
                arc_planner_sha256=registration(args.methods, args.transport),
                solver=str(args.arc_solver.resolve()), sources=sources(), **physics_device.options(args.physics_device))
    budget = model_budget(cells)
    if budget:
        require(args.model and (args.model/"config.json").is_file() and args.model_gpu is not None
                and args.model_gpu >= 0 and args.model_gpu not in args.gpu and budget <= service.MAX_BATCH,
                "Dynamic inspection requires a checkpoint, a separate GPU and a bounded plan")
        meta.update(model=str(args.model.resolve()), model_gpu=args.model_gpu, min_disk_gib=args.min_disk_gib,
                    calls_per_cell=1, model_budget=budget, model_config_sha256=results.digest(args.model/"config.json"))
    root.mkdir()
    recovery.batch._save(root/"plan.json", meta)
    for kit in args.kit_roots:
        kit.mkdir(exist_ok=True, parents=True)
    for group in set(c[0] for c in cells):
        (root/group).mkdir()
    with service.session(root, meta):
        status = parallel.schedule(args, cells, launch_command=lambda a, c, k: command("_launch", root, c, k),
                                   inspect_result=inspect)
    require(not status, "At least one independent flight was not scored")
    data = report(root)
    recovery.batch._save(root/"summary.json", data)
    print("Verified", data["verified"], "successful", sum(r["success"] for r in data["rows"]))
    return 0


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(dest="action", required=True)
    for action in ("_launch","_flight"):
        group = sub.add_parser(action)
        group.add_argument("root", type=Path)
        group.add_argument("group")
        group.add_argument("job")
        group.add_argument("seed", type=int)
        group.add_argument("kit", type=Path)
    launch = sub.add_parser("run")
    launch.add_argument("--phase", required=True, choices=plan.VIEW_METHODS)
    launch.add_argument("--methods", nargs="+", required=True)
    launch.add_argument("--jobs", nargs="+", required=True)
    launch.add_argument("--seed", type=int, nargs="+", required=True)
    launch.add_argument("--model", type=Path)
    launch.add_argument("--model-gpu", type=int)
    launch.add_argument("--gpu", type=int, nargs="+", required=True)
    launch.add_argument("--kit-roots", type=Path, nargs="+", required=True)
    launch.add_argument("--arc-solver", type=Path, required=True)
    launch.add_argument("--physics-device", choices=physics_device.WORKER_DEVICES, required=True)
    launch.add_argument("--transport", choices=ros_control.MODES, default="direct")
    launch.add_argument("--industrial-layout", choices=("fixed","seeded"), required=True)
    launch.add_argument("--per-gpu", type=int, required=True)
    launch.add_argument("--min-disk-gib", type=float, required=True)
    launch.add_argument("--output", type=Path, required=True)
    sub.add_parser("verify").add_argument("--input", type=Path, required=True)
    args = cli.parse_args(argv)
    if args.action == "verify":
        fresh = report(args.input)
        require(fresh == read(args.input/"summary.json"), "Independent station summary changed")
        print("Verified", fresh["verified"], "stations")
        return 0
    if args.action == "run":
        return run(args)
    return worker(args)


if __name__ == "__main__":
    sys.exit(main())
