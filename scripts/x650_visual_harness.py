"""One public agent across the nine X650 work orders, with a bounded local model.

Only the simulator adapter and post-flight judge know the scene. The local
model receives one original wrist image and a public prompt per invocation.
"""
import argparse
from collections import Counter
import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys

from scripts import x650_rgb_service as service
from scripts.x650_rgb_service import Handler, _image, question, model_records, audit_calls

from ambench_harness.agent import harness
from ambench_harness.x650 import (
    agent_tools, arc_planning, check_l1, high_layout, horizontal_trial as front, tabletop_trial as overhead,
    tabletop_wire as wire, visual_harness as agent, visual_roles, workcell,
)
from ambench_harness.x650.model import X650Model
from scripts import x650_horizontal as side, x650_motion_model as process
from ambench_harness.x650 import physics_device, ros_control
from scripts import x650_parallel as parallel, x650_tabletop as surface
from scripts.x650_tabletop import _assert, _files, digest

MODULE = "scripts.x650_visual_harness"
JOBS = ("K1", "K2", "K3", "A1", "A2", "A3", "I1", "I2", "I3")
TOP = ("vlm", "feedback", "nominal")
MODE = "surface"
read = process.read
save = process.save


def _sources():
    paths = [Path(p) for p in (__file__, process.__file__, service.__file__, parallel.__file__, agent.__file__,
                               visual_roles.__file__, front.coupling_policy.__file__, check_l1.__file__,
                               agent_tools.__file__, harness.__file__)]
    source = Path(agent.__file__).parent
    paths.extend((source/"arc_planning.py", source/"view_tools.py", source.parent/"agent"/"observation.py", ros_control.INTEGRATION/"arc_x650"/"planning.py",
                  ros_control.INTEGRATION.parent/"arc_x650_planning"/"src"/"arc_local.cpp"))
    return {**side.sources(), **surface._sources(), **{p.name:digest(p) for p in paths}}


def cells(jobs, seeds, grounding="joint"):
    _assert(jobs and len(set(jobs)) == len(jobs) and set(jobs) <= set(JOBS)
            and seeds and len(set(seeds)) == len(seeds) and all(type(s) is int and s >= 0 for s in seeds)
            and len(jobs)*len(seeds)*agent.budget(grounding) <= service.MAX_BATCH,
            "Invalid or oversized experiment")
    return [[MODE, j, s] for s in seeds for j in jobs]


def planner_id(grounding, transport):
    if grounding == "dynamic" and transport == "ros2" and arc_planning.configured():
        return arc_planning.fingerprint()
    return None


def selection(folder, instruction, live, grounding="joint", *, arc=False):
    """Bind an overhead adapter to the same public request used by forward cameras."""
    model = X650Model("tilt")
    def ask(label, prompt, rgb):
        _assert(label == "selection" or grounding in ("roles", "dynamic") and
                label in ("overhead_item", "overhead_landing") or
                grounding == "dynamic" and label.startswith("tool_") and label[5:].isdigit(), "Unexpected selection call")
        path = folder/(label+"_reply.json")
        if live:
            item = question(prompt, rgb)
            save(path, item)
        else:
            item = read(path)
            _assert(item["prompt"] == prompt and item["rgb_sha256"] == _image(prompt, rgb),
                    "Mismatched work order or selection exposure")
        return item["raw"]
    def decide(sensor):
        selected = agent.select(model, instruction, sensor, ask)
        if selected["skill"] == "overhead_transfer":
            def roles():
                return visual_roles.bind(instruction, "overhead", sensor["rgb"], ask)
            if grounding == "roles":
                selected["resolution"] = roles()
            elif grounding == "dynamic":
                decide.router = agent_tools.Router(selected["skill"], instruction, ask, arc=arc)
                selected["tools"] = decide.router.trace
        return selected

    def locate(sensor, selected):
        rgb = sensor["rgb"]
        try:
            result = decide.router.localize(rgb, lambda: None,
                lambda: visual_roles.bind(instruction, "overhead", rgb, ask))
        except agent_tools.Declined as exc:
            selected.update(skill="stop", reason=str(exc))
        else:
            if result is not None:
                selected["resolution"] = result

    decide.locate, decide.model = locate, model
    return decide


def _unused(*args):
    raise ValueError("Unregistered model")


def run_flight(folder, job, seed, kit, plan):
    # Physical adapters set different reset poses and record different actors.
    # Neither can supply the skill name or an object coordinate to select().
    if job in overhead.JOBS:
        order = workcell.make_case(seed, job)["instruction"]
        return overhead.run(job, seed, folder, list(TOP), kit, plan["solver"],
                            lambda rgb, text: question(overhead.skills.ground_prompt(text), rgb),
                            plan["video"], select_skill=selection(folder, order, True, plan["grounding"], arc=bool(plan["arc_planner_sha256"])),
                            device=physics_device.planned(plan))
    return front.run(job, seed, folder, MODE, kit, plan["solver"], question, _unused,
                     plan["video"], shared=True, grounding=plan["grounding"], device=physics_device.planned(plan),
                     industrial_layout=plan["industrial_layout"], arc=bool(plan["arc_planner_sha256"]))


def _launch(action, root, cell, kit):
    return [sys.executable, "-uB", "-m", MODULE, action, str(root), *map(str, cell), str(kit)]


def worker(args):
    root = args.root
    plan = read(root/"plan.json")
    cell = [args.mode, args.job, args.seed]
    _assert(plan["protocol"] == agent.PROTOCOL and cell in plan["cells"] and plan["sources"] == _sources()
            and plan["arc_planner_sha256"] == planner_id(plan["grounding"], plan["transport"]),
            "Unregistered cell or changed source")
    folder = parallel.folder(root, cell)
    if args.action == "_flight":
        with ros_control.session(plan["transport"], plan["solver"]):
            return run_flight(folder, args.job, args.seed, args.kit, plan)
    with (args.kit/".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fingerprint = digest(root/"plan.json")
        child = subprocess.run(_launch("_flight", root, cell, args.kit), pass_fds=(lock.fileno(),))
        if folder.is_dir():
            save(folder/"exit.json", dict(returncode=child.returncode,
                 plan_sha256=fingerprint, files=_files(folder)))
        return child.returncode


def verify_flight(folder, job, seed, plan):
    if job in overhead.JOBS:
        order = workcell.make_case(seed, job)["instruction"]
        _assert(read(folder/"case.json")["instruction"] == order, "Wrong work order")
        result = overhead.verify(folder, list(TOP), job, seed, video=plan["video"],
                                 select_skill=selection(folder, order, False, plan["grounding"], arc=bool(plan["arc_planner_sha256"])))
        selected = read(folder/"events.json")[0]["selection"]
        return dict(result, selection=selected, required=1, entered=int("inspect" in result["selected_actions"]),
                    attempts=result["manipulation_attempts"], held=int(result["stages"]["grasp"] is True),
                    placed=int(result["success"]), stop_reason=selected.get("reason") or result.get("detail"))
    result = front.verify(folder, MODE, job, seed, plan)
    return dict(result, held=len(result["grasped"]), placed=len(result["delivered"]))


def inspect(root, cell, _track=None):
    folder = parallel.folder(root, cell)
    plan = read(root/"plan.json")
    exit_record = read(folder/"exit.json")
    _assert(type(exit_record["returncode"]) is int and exit_record["returncode"] == 0
            and exit_record["plan_sha256"] == digest(root/"plan.json")
            and exit_record["files"] == _files(folder) and not (folder/"failure.txt").exists(),
            "Changed evidence or unscored flight")
    physics_device.verify(read(folder/"result.json"), physics_device.planned(plan))
    ros_control.verify(folder, plan["transport"])
    result = verify_flight(folder, cell[1], cell[2], plan)
    calls = list(model_records(folder, plan))
    _assert(len(calls) == result["model_calls"], "Unaccounted model calls")
    return dict(json.loads(wire._json(result)), inference_s=sum(r["inference_s"] for r in calls),
                method=agent.PROTOCOL, receipt_sha256=digest(folder/"exit.json"))


def check_assignment(plan):
    """Accept only the requested allocation or one declared pre-launch exchange."""
    preferred, selected = plan.get("requested_model_gpu"), plan.get("model_gpu")
    original, actual = plan.get("requested_simulation_gpus"), plan.get("simulation_gpus")
    _assert(type(original) is list and type(actual) is list and original
            and all(type(i) is int and i >= 0 for i in [preferred, selected, *original, *actual])
            and len(set([preferred, *original])) == len(original)+1
            and type(plan.get("allow_model_swap")) is bool
            and (preferred == selected or plan["allow_model_swap"] and selected in original)
            and actual == [preferred if i == selected else i for i in original],
            "Unregistered GPU assignment")


def report(root):
    plan = read(root/"plan.json")
    check_assignment(plan)
    expected = cells(plan["jobs"], plan["seeds"], plan["grounding"])
    limit = agent.budget(plan["grounding"])
    _assert(plan["protocol"] == agent.PROTOCOL and plan["sources"] == _sources()
            and plan["arc_planner_sha256"] == planner_id(plan["grounding"], plan["transport"])
            and plan.get("industrial_layout") in high_layout.PROFILES
            and plan["cells"] == expected and plan["model_budget"] == len(expected)*limit
            and plan["calls_per_cell"] == limit,
            "Unexpected experiment plan or sources")
    rows = [inspect(root, c) for c in expected]
    count = audit_calls(root, plan)
    totals = {}
    for key in [*plan["jobs"], "all"]:
        group = [row for row in rows if key in ("all", row["job"])]
        totals[key] = dict(planned=len(group), completed=sum(r["success"] for r in group),
            **{k:sum(r[k] for r in group) for k in ("required", "entered", "attempts", "held", "placed",
                                                     "model_calls", "inference_s")},
            choices=dict(Counter(r["selection"]["skill"] for r in group)),
            failures=dict(Counter(r.get("stop_reason") or r["outcome"] for r in group if not r["success"])))
    _assert(count == totals["all"]["model_calls"], "Missing model receipts")
    return dict(protocol=agent.PROTOCOL, grounding=plan["grounding"], industrial_layout=plan["industrial_layout"],
                verified=len(rows), summary=totals, rows=rows,
                **physics_device.options(physics_device.planned(plan)))


def run(args):
    root = args.output = args.output.resolve()
    kits = args.kit_roots = [k.resolve() for k in args.kit_roots]
    grid = cells(args.jobs, args.seed, args.grounding)
    _assert(not root.exists() and len(set(kits)) == len(kits) and min(args.gpu) >= 0
            and len(args.gpu) == len(set(args.gpu)) and args.model_gpu >= 0
            and args.model_gpu not in args.gpu and args.per_gpu >= 1 and 0 < args.min_disk_gib < math.inf
            and 0 <= args.resource_wait_s < math.inf
            and all(not (root.is_relative_to(k) or k.is_relative_to(root))
                    for k in [*kits, args.arc_solver.resolve(), args.model.resolve()]),
            "Use independent storage, dedicated Kit paths, separate GPUs and a finite nonnegative wait")
    if args.transport == "ros2" and not args.dry_run:
        ros_control.settings()
    plan = dict(protocol=agent.PROTOCOL, transport=args.transport, jobs=args.jobs, seeds=args.seed, cells=grid,
                industrial_layout=args.industrial_layout,
                arc_planner_sha256=planner_id(args.grounding, args.transport),
                model=str(args.model.resolve()), model_gpu=args.model_gpu,
                requested_model_gpu=args.model_gpu, requested_simulation_gpus=list(args.gpu),
                allow_model_swap=args.allow_model_swap, simulation_gpus=list(args.gpu),
                model_config_sha256=digest(args.model/"config.json"),
                grounding=args.grounding, calls_per_cell=agent.budget(args.grounding),
                model_budget=len(grid)*agent.budget(args.grounding), solver=str(args.arc_solver.resolve()),
                video=args.video, sources=_sources(), **physics_device.options(args.physics_device))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    _assert(args.arc_solver.is_dir(), "Missing ARC solver directory")
    with parallel.model_slot(root.parent, args.model_gpu, args.gpu, min_free_mib=19500,
                             min_ram_gib=30, min_disk_gib=args.min_disk_gib,
                             allow_swap=args.allow_model_swap, wait_s=args.resource_wait_s) as slot:
        selected, device, workers = slot
        plan.update(model_gpu=selected, simulation_gpus=workers)
        check_assignment(plan)
        print("Model GPU", selected, "simulation GPUs", workers, flush=True)
        root.mkdir()
        save(root/"plan.json", plan)
        for p in [*kits, root/MODE]:
            p.mkdir(parents=True, exist_ok=True)
        with process.model_process(args.model, device) as ask, process.broker(
                root, ask, plan["model_budget"], parent="/dev/shm", handler=Handler):
            actual = argparse.Namespace(**dict(vars(args), gpu=workers, model_gpu=selected))
            status = parallel.schedule(actual, grid, launch_command=lambda a, c, k: _launch("_launch", root, c, k),
                                       inspect_result=inspect)
            _assert(not status, "At least one cell lacks valid evidence")
    data = report(root)
    save(root/"summary.json", data)
    print(json.dumps(data["summary"], indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("_launch", "_flight"):
        cli = sub.add_parser(action)
        cli.add_argument("root", type=Path)
        cli.add_argument("mode")
        cli.add_argument("job")
        cli.add_argument("seed", type=int)
        cli.add_argument("kit", type=Path)
    sub.add_parser("verify").add_argument("--input", type=Path, required=True)
    launch = sub.add_parser("run")
    launch.add_argument("--seed", type=int, required=True, nargs="+")
    launch.add_argument("--jobs", choices=JOBS, nargs="+", default=list(JOBS))
    launch.add_argument("--industrial-layout", choices=high_layout.PROFILES, default="fixed",
                        help="Register fixed fixtures or vary the trolley and mounting site by scene seed")
    launch.add_argument("--grounding", choices=("joint", "roles", "dynamic"), default="joint",
                        help="Fixed joint/role localization or decisions at each tool boundary")
    for option in ("arc-solver", "output", "model"):
        launch.add_argument("--"+option, type=Path, required=True)
    launch.add_argument("--transport", choices=ros_control.MODES, default="direct")
    launch.add_argument("--physics-device", choices=physics_device.WORKER_DEVICES, default=physics_device.DEFAULT)
    launch.add_argument("--gpu", type=int, nargs="+", required=True)
    launch.add_argument("--kit-roots", type=Path, nargs="+", required=True)
    launch.add_argument("--model-gpu", type=int, required=True)
    launch.add_argument("--allow-model-swap", action="store_true",
                        help="Before launch only, swap a busy model GPU with an available card from --gpu")
    launch.add_argument("--resource-wait-s", type=float, default=0.,
                        help="Maximum wait for model resources before any run files or flights are created")
    launch.add_argument("--per-gpu", type=int, default=1)
    launch.add_argument("--min-disk-gib", type=float, default=8.)
    launch.add_argument("--video", action="store_true")
    launch.add_argument("--dry-run", action="store_true")
    a = parser.parse_args(argv)
    if a.action == "run":
        return run(a)
    if a.action == "verify":
        data = report(a.input)
        check_l1._match("summary", read(a.input/"summary.json"), data)
        print(json.dumps(data["summary"], indent=2))
        return 0
    return worker(a)


if __name__ == "__main__":
    sys.exit(main())
