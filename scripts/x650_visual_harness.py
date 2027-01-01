"""One public agent across the nine X650 work orders, with a bounded local model.

Only the simulator adapter and post-flight judge know the scene. The local
model receives one original wrist image and a public prompt per invocation.
"""
import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import socket
import socketserver
import subprocess
import sys

import numpy as np

from ambench_harness.x650 import (
    check_l1, horizontal_trial as front, tabletop_trial as overhead,
    tabletop_wire as wire, visual_harness as agent, workcell,
)
from ambench_harness.x650.model import X650Model
from scripts import x650_horizontal as side, x650_motion_model as process
from ambench_harness.x650 import physics_device
from scripts import x650_parallel as parallel, x650_tabletop as surface
from scripts.x650_tabletop import _assert, _files, digest

MODULE = "scripts.x650_visual_harness"
JOBS = ("K1", "K2", "K3", "A1", "A2", "A3", "I1", "I2", "I3")
TOP = ("vlm", "feedback", "nominal")
MODE = "surface"
MAX_PACKET = 1_000_000
read = process.read
save = process.save


def _image(prompt, rgb):
    _assert(type(prompt) is str and 1 <= len(prompt) <= 2000
            and isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8
            and rgb.shape == (384, 384, 3), "Expected a public instruction and original wrist RGB")
    return sha256(rgb.tobytes()).hexdigest()


class Handler(socketserver.StreamRequestHandler):
    """Each request has exactly two fields and uses one fresh conversation."""

    def handle(self):
        try:
            self.connection.settimeout(25)
            size = self.rfile.read(4)
            n = int.from_bytes(size, "big")
            _assert(len(size) == 4 and 0 < n < MAX_PACKET
                    and self.server.count < self.server.limit, "Invalid question or exhausted budget")
            raw = self.rfile.read(n)
            _assert(len(raw) == n, "Truncated request")
            meta, data = wire._unpack(raw)
            _assert(set(meta) == {"prompt"} and set(data) == {"rgb"}, "Private field in model packet")
            prompt, rgb = meta["prompt"], data["rgb"]
            rgb_hash = _image(prompt, rgb)
            answer = dict(self.server.ask(prompt, rgb), prompt=prompt, rgb_sha256=rgb_hash)
            save(self.server.root/f"reply-{self.server.count:04d}.json", answer)
            self.server.count += 1
            self.wfile.write((wire._json(answer)+"\n").encode())
        except Exception as exc:
            self.server.errors.append(str(exc))
            print("Unscored inference error", repr(exc), flush=True)


def question(prompt, rgb):
    requested = _image(prompt, rgb)
    packet = wire._pack(dict(prompt=prompt), dict(rgb=rgb))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(120)
        conn.connect(os.environ[process.CHANNEL])
        conn.sendall(len(packet).to_bytes(4, "big")+packet)
        with conn.makefile("rb") as incoming:
            raw = incoming.readline(16384)
        _assert(raw.endswith(b"\n"), "Missing live answer")
        answer = json.loads(raw)
    _assert(answer["prompt"] == prompt and answer["rgb_sha256"] == requested,
            "Question or observation changed in transit")
    return answer


def _sources():
    paths = [Path(p) for p in (__file__, process.__file__, parallel.__file__, agent.__file__,
                               front.coupling_policy.__file__, check_l1.__file__)]
    return {**side.sources(), **surface._sources(), **{p.name:digest(p) for p in paths}}


def cells(jobs, seeds):
    _assert(jobs and len(set(jobs)) == len(jobs) and set(jobs) <= set(JOBS)
            and seeds and len(set(seeds)) == len(seeds) and all(type(s) is int and s >= 0 for s in seeds)
            and len(jobs)*len(seeds)*agent.MAX_CALLS <= 512, "Invalid or oversized experiment")
    return [[MODE, j, s] for s in seeds for j in jobs]


def selection(folder, instruction, live):
    """Bind an overhead adapter to the same public request used by forward cameras."""
    model = X650Model("tilt")
    def ask(label, prompt, rgb):
        _assert(label == "selection", "Unexpected selection call")
        path = folder/"selection_reply.json"
        if live:
            item = question(prompt, rgb)
            save(path, item)
        else:
            item = read(path)
            _assert(item["prompt"] == prompt and item["rgb_sha256"] == _image(prompt, rgb),
                    "Mismatched work order or selection exposure")
        return item["raw"]
    return lambda sensor: agent.select(model, instruction, sensor, ask)


def _unused(*args):
    raise ValueError("Unregistered model")


def run_flight(folder, job, seed, kit, plan):
    # Physical adapters set different reset poses and record different actors.
    # Neither can supply the skill name or an object coordinate to select().
    if job in overhead.JOBS:
        order = workcell.make_case(seed, job)["instruction"]
        return overhead.run(job, seed, folder, list(TOP), kit, plan["solver"],
                            lambda rgb, text: question(overhead.skills.ground_prompt(text), rgb),
                            plan["video"], select_skill=selection(folder, order, True),
                            device=physics_device.planned(plan))
    return front.run(job, seed, folder, MODE, kit, plan["solver"], question, _unused,
                     plan["video"], shared=True, device=physics_device.planned(plan))


def _launch(action, root, cell, kit):
    return [sys.executable, "-uB", "-m", MODULE, action, str(root), *map(str, cell), str(kit)]


def worker(args):
    root = args.root
    plan = read(root/"plan.json")
    cell = [args.mode, args.job, args.seed]
    _assert(plan["protocol"] == agent.PROTOCOL and cell in plan["cells"] and plan["sources"] == _sources(),
            "Unregistered cell or changed source")
    folder = parallel.folder(root, cell)
    if args.action == "_flight":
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
                                 select_skill=selection(folder, order, False))
        selected = read(folder/"events.json")[0]["selection"]
        return dict(result, selection=selected, required=1, entered=int(result["observations"] == 2),
                    attempts=result["manipulation_attempts"], held=int(result["stages"]["grasp"] is True),
                    placed=int(result["success"]), stop_reason=selected.get("reason") or result.get("detail"))
    result = front.verify(folder, MODE, job, seed, plan)
    return dict(result, held=len(result["grasped"]), placed=len(result["delivered"]))


def model_records(folder, plan):
    files = sorted(folder.glob("*_reply.json"))
    if (folder/"grounding.json").is_file():
        files.append(folder/"grounding.json")
    _assert(1 <= len(files) <= agent.MAX_CALLS and (folder/"selection_reply.json").is_file(),
            "Missing choice or unaccounted inference")
    for f in files:
        r = read(f)
        _assert(r["config_sha256"] == plan["model_config_sha256"] and
                r["checkpoint"] == Path(plan["model"]).name and r["dtype"] == "bfloat16" and
                r["decoding"] == "greedy" and r["max_tokens"] == 56 and
                type(r["raw"]) is str and type(r["inference_s"]) in (float, int)
                and math.isfinite(r["inference_s"]) and r["inference_s"] > 0,
                "Unexpected model or response record")
        yield r


def inspect(root, cell, _track=None):
    folder = parallel.folder(root, cell)
    plan = read(root/"plan.json")
    exit_record = read(folder/"exit.json")
    _assert(type(exit_record["returncode"]) is int and exit_record["returncode"] == 0
            and exit_record["plan_sha256"] == digest(root/"plan.json")
            and exit_record["files"] == _files(folder) and not (folder/"failure.txt").exists(),
            "Changed evidence or unscored flight")
    physics_device.verify(read(folder/"result.json"), physics_device.planned(plan))
    result = verify_flight(folder, cell[1], cell[2], plan)
    calls = list(model_records(folder, plan))
    _assert(len(calls) == result["model_calls"], "Unaccounted model calls")
    return dict(json.loads(wire._json(result)), inference_s=sum(r["inference_s"] for r in calls),
                method=agent.PROTOCOL, receipt_sha256=digest(folder/"exit.json"))


def audit_calls(root, plan):
    """Compare a multiset: identical images or repeated raw strings still cost one call each."""
    observed = sorted(root.glob("reply-*.json"))
    _assert(0 < len(observed) <= plan["model_budget"] and
            all(f.name == f"reply-{i:04d}.json" for i, f in enumerate(observed)), "Bad reply inventory")
    expected = Counter(wire._json(item) for c in plan["cells"]
                       for item in model_records(parallel.folder(root, c), plan))
    _assert(Counter(wire._json(read(p)) for p in observed) == expected,
            "Mission records differ from model-side evidence")
    return len(observed)


def report(root):
    plan = read(root/"plan.json")
    expected = cells(plan["jobs"], plan["seeds"])
    _assert(plan["protocol"] == agent.PROTOCOL and plan["sources"] == _sources()
            and plan["cells"] == expected and plan["model_budget"] == len(expected)*agent.MAX_CALLS,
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
    return dict(protocol=agent.PROTOCOL, verified=len(rows), summary=totals, rows=rows,
                **physics_device.options(physics_device.planned(plan)))


def run(args):
    root = args.output = args.output.resolve()
    kits = args.kit_roots = [k.resolve() for k in args.kit_roots]
    grid = cells(args.jobs, args.seed)
    _assert(not root.exists() and len(set(kits)) == len(kits) and min(args.gpu) >= 0
            and len(args.gpu) == len(set(args.gpu)) and args.model_gpu >= 0
            and args.model_gpu not in args.gpu and args.per_gpu >= 1 and 0 < args.min_disk_gib < math.inf
            and all(not (root.is_relative_to(k) or k.is_relative_to(root))
                    for k in [*kits, args.arc_solver.resolve(), args.model.resolve()]),
            "Use independent storage, dedicated Kit paths, and separate graphics and inference cards")
    plan = dict(protocol=agent.PROTOCOL, jobs=args.jobs, seeds=args.seed, cells=grid,
                model=str(args.model.resolve()), model_gpu=args.model_gpu,
                model_config_sha256=digest(args.model/"config.json"),
                model_budget=len(grid)*agent.MAX_CALLS, solver=str(args.arc_solver.resolve()),
                video=args.video, sources=_sources(), **physics_device.options(args.physics_device))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    ram, _, disk, cards = parallel.resources(root.parent)
    device, free = cards[args.model_gpu]
    _assert(args.arc_solver.is_dir() and free >= 19500 and ram >= 30 and disk >= args.min_disk_gib
            and set(args.gpu) <= set(cards), "Insufficient model, simulator or storage resources")
    root.mkdir()
    save(root/"plan.json", plan)
    for p in [*kits, root/MODE]:
        p.mkdir(parents=True, exist_ok=True)
    with process.model_process(args.model, device) as ask, process.broker(
            root, ask, plan["model_budget"], parent="/dev/shm", handler=Handler):
        status = parallel.schedule(args, grid, launch_command=lambda a, c, k: _launch("_launch", root, c, k),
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
    for option in ("arc-solver", "output", "model"):
        launch.add_argument("--"+option, type=Path, required=True)
    launch.add_argument("--physics-device", choices=physics_device.WORKER_DEVICES, default=physics_device.DEFAULT)
    launch.add_argument("--gpu", type=int, nargs="+", required=True)
    launch.add_argument("--kit-roots", type=Path, nargs="+", required=True)
    launch.add_argument("--model-gpu", type=int, required=True)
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
