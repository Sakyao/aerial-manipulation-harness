"""Integrated X650 L1 trial. RGB grounding, depth proposals, live carry and skill choice.

The two model calls have different public-input contracts. In particular the
policy never gets the outcome of grounding, the episode ID, or a fault flag.
The physical runner and scorekeeper are reused unchanged in isolated children.
"""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import fcntl
import itertools
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import x650_point_trial as point
from ambench_harness.unified import missions
from ambench_harness.x650 import (benchmark_v2, carry_limits, check_l1, observation_v4, recover_isolated as ipc,
    recover_protocol as protocol, recover_run as runner, recover_vlm as vlm, transfer_recovery as transfer)
from ambench_harness.x650.l1 import save_json
from ambench_harness.x650.recover_vlm_worker import MODEL, Worker

VERSION = "x650-rgb-agent-v2"
AGENTS = ("continue", "preview", "compact")
JOBS = point.JOBS
_require = point._require
_read = point._read


def _items(jobs, seeds):
    _require(jobs and seeds and len(set(jobs)) == len(jobs) and set(jobs) <= set(JOBS)
             and all(type(v) is int and v >= 0 for v in seeds) and len(set(seeds)) == len(seeds),
             "Expected distinct L1 jobs and nonnegative seeds")
    result = [dict(job=j, seed=s, condition=c, agent=a)
              for j,s in itertools.product(jobs,seeds)
              for c,a in itertools.product(protocol.CONDITIONS if j == "K1" else transfer.CONDITIONS, AGENTS)]
    random.Random(910).shuffle(result)
    return result


@contextmanager
def _context(job):
    _require(job in JOBS, "Unknown work order")
    adapter = nullcontext() if job == "K1" else transfer._adapt(job)
    with adapter, patch.object(runner.protocol, "path", carry_limits.path), \
            patch.object(runner, "observation", observation_v4), missions.mesh_receiver():
        yield


def _request(public, agent):
    """Reuse the exact C4 action estimates and image. Only change presentation."""
    _require(agent in ("preview", "compact"), "Unknown skill selector")
    request, shift, size = vlm._request(public, "preview")
    if agent == "compact":
        # Retain both choices in canonical order. No sorting, ranking or Boolean
        # comparison with the 50 mm preference is performed by this tool.
        prompt = request["prompt"]
        prefix = prompt.split("Measurements oldest to newest.", 1)[0]
        label = "Skill preview."
        _require(prompt.count(label) == 1 and prefix != prompt, "Unexpected preview format")
        request = dict(request, prompt=prefix+label+prompt.split(label, 1)[1])
    return request, shift, size


def _decision(public, agent, info, *, worker=None, record=None):
    _require((worker is None) != (record is None), "Choose exactly one inference or replay")
    req, shift, size = _request(public, agent)
    if worker is not None:
        _require(worker.info == info, "Unexpected live checkpoint")
        response = worker.ask(req)
    else:
        response = record["response"]
    receipt = vlm._receipt(info, agent, public, req, shift, size, response)
    receipt["protocol"] = VERSION
    if record is not None:
        _require(receipt == record, "Inconsistent public packet, decision or skill")
    return receipt["action"], receipt


class Replay:
    def __init__(self, info):
        self.info = info

    def replay(self, public, agent, record):
        action, receipt = _decision(public, agent, self.info, record=record)
        return action, {k:receipt[k] for k in ("choice", "valid", "invalid_reason", "response")}


def _signature():
    import inspect
    from ambench_harness.x650 import point_region
    parts = (point, point.pointing, observation_v4, benchmark_v2, missions, point_region, carry_limits,
             check_l1, runner.rgbd, runner.workcell, runner.delivery)
    return transfer._signature([Path(__file__), *[Path(inspect.getfile(m)) for m in parts]] + [
        Path(transfer.__file__).with_name(name+".py") for name in (
            "transfer_recovery", "recover_isolated", "recover_protocol", "recover_run", "recover_vlm",
            "recover_vlm_worker", "observation", "flight", "l1", "arc_native")])


def _config(info, checkpoint, build):
    _require(point._is_digest(build), "Missing solver digest")
    perception = point._protocol(point._identity(info), checkpoint)
    _require(perception["version"] == point.VERSION, "Missing checkpoint identity")
    cfg = runner._config("cpu", True, True)
    del cfg["short_m"], cfg["job"]
    return dict(cfg, protocol=VERSION, carry_profile=carry_limits.VERSION,
                execution="fresh_kit_per_episode", observation_policy=observation_v4.POLICY,
                method="point_region_geometry", skill_selectors=list(AGENTS), model=info,
                perception=perception, solver_sha256=build, sources_sha256=_signature(),
                offset_m={"K1":[0., -protocol.SHORT_M], "A1":[transfer.OFFSET,0.], "I1":[transfer.OFFSET,0.]})


def _plan(root):
    data = _read(root/"schedule.json")
    cfg = data["config"]
    _require(set(data) == {"config","jobs","seeds","episodes"}
             and data["episodes"] == _items(data["jobs"], data["seeds"])
             and _config(cfg["model"], cfg["perception"]["checkpoint"], cfg["solver_sha256"]) == cfg,
             "Schedule, local sources or model identity changed")
    return data


@contextmanager
def _capture_context(channel, job, folder):
    """Use point decisions only at observation and at an approved second view."""
    frame, fly = runner._frame, runner._fly
    records = []

    def capture(*args, **kwargs):
        if (folder/"first.json").exists():
            raw = frame(*args, **kwargs)
            return {k:v for k,v in raw.items() if k != "mask"}
        return point._capture(frame, channel, job, folder, records, *args, **kwargs)

    def save(*args, **kwargs):
        result = fly(*args, **kwargs)
        _require(len(records) in (1,2), "Missing RGB grounding decision")
        save_json(folder/"points.json", records)
        return result

    with patch.object(runner, "_frame", capture), patch.object(runner, "_fly", save):
        yield


def _child(args):
    plan = _plan(args.input)
    cfg, items, i = plan["config"], plan["episodes"], args.index
    _require(0 <= i < len(items) and transfer._build(args.arc_solver) == cfg["solver_sha256"],
             "Wrong trial or solver")
    item = items[i]
    folder = args.input/f"item_{i:04d}"
    _require(not folder.exists(), "Refusing to replace a physical run")
    if item["job"] == "A1":
        benchmark_v2._assets()
    with socket.socket(fileno=args.fd) as channel, _context(item["job"]), \
            _capture_context(channel, item["job"], folder):
        remote = None if item["agent"] == "continue" else ipc.RemoteDecision(channel)
        runner._physics(args.input, args.kit_root, args.arc_solver, cfg, items, experiment=remote, index=i)


def _serve(channel, job, agent, worker):
    n = 0
    chosen = False
    while (packet := ipc._receive(channel)) is not None:
        _require(not chosen, "No request allowed after skill selection")
        if set(packet) == {"rgb"}:
            _require(n < 2, "Too many grounding calls")
            ipc._send(channel, point._decision(worker, job, packet))
            n += 1
        else:
            _require(n and agent != "continue", "Unscheduled skill choice")
            with _context(job):
                action, receipt = _decision(packet, agent, worker.info, worker=worker)
            ipc._send(channel, dict(action=action, receipt=receipt))
            chosen = True
    return n, chosen


def _launch(root, cache, solver, worker, i, item):
    parent, child = socket.socketpair()
    with parent, child:
        fd = child.fileno()
        cmd = [sys.executable, "-Bu", str(Path(__file__).resolve()), "_child",
               str(root), str(cache), str(solver), str(i), str(fd)]
        process = subprocess.Popen(cmd, pass_fds=(fd,))
        child.close()
        try:
            n, chosen = _serve(parent, item["job"], item["agent"], worker)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, cmd)
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
    folder = root/f"item_{i:04d}"
    row = _read(folder/"recovery.json")
    identity = _read(folder/"process.json")
    _require(identity == dict(pid=process.pid, parent_pid=os.getpid())
             and n == len(_read(folder/"points.json"))
             and chosen == (item["agent"] != "continue" and row["excluded"] is None),
             "Process identity or decision count mismatch")
    save_json(root/f"exit_{i:04d}.json", dict(**identity, code=process.returncode, grounding_calls=n,
                                            selected=chosen, sha256=runner.digest(folder/"recovery.json")))

def _views(folder, item, info):
    """Recompute masks from RGB, point and depth before inspecting the hidden labels."""
    answers = _read(folder/"points.json")
    names = [name for name in ("wrist_initial.npz","wrist.npz") if (folder/name).is_file()]
    _require(len(names) == len(answers) and len(names) in (1,2)
             and {p.name for p in folder.glob("judge_*.npy")} == {f"judge_{i+1}.npy" for i in range(len(names))},
             "Unexpected number of views")
    stats = []
    for i, (row, name) in enumerate(zip(answers, names)):
        _require(row["response"]["model"] == info and set(row) == {"response","reference_sha256"},
                 "Unexpected pointing checkpoint or metadata")
        with np.load(folder/name, allow_pickle=False) as raw:
            mask, report = point._predict(item["job"], {k:raw[k] for k in ("rgb","depth","K")}, row["response"])
            _require(np.array_equal(raw["mask"], mask), "Wrong policy mask")
        path = folder/f"judge_{i+1}.npy"
        _require(not path.is_symlink(), "Linked reference")
        truth = np.load(path, allow_pickle=False)
        _require(truth.dtype == bool and truth.shape == mask.shape
                 and point._digest(truth.tobytes()) == row["reference_sha256"], "Wrong scoring mask")
        pixel = report["pixel"]
        stats.append(dict(report, hit=bool(pixel and truth[pixel[1],pixel[0]])))
    return stats


def _read_episode(root, i, item, cfg, model, *, info=None):
    folder = root/f"item_{i:04d}"
    _require(folder.is_dir() and not folder.is_symlink() and all(not p.is_symlink() for p in folder.iterdir()),
             "Missing episode or linked input")
    marker = _read(root/f"exit_{i:04d}.json")
    info = cfg["model"] if info is None else info
    base = None if item["agent"] == "continue" else Replay(info)
    with _context(item["job"]):
        row, trace = runner._read_episode(folder, item, cfg, model, experiment=base)
    views = _views(folder, item, info)
    _require(marker == dict(**_read(folder/"process.json"), code=0, grounding_calls=len(views),
                            selected=base is not None and row["excluded"] is None,
                            sha256=runner.digest(folder/"recovery.json")),
             "Incomplete or inconsistent exit evidence")
    scene = benchmark_v2._evidence(folder, item["job"], item["seed"], "geometry")
    summary = dict(item=item, views=views, reached=row["excluded"] is None, excluded=row["excluded"],
                   outcome=row.get("final",{}).get("outcome"), success=bool(row.get("final",{}).get("success")),
                   intervened=bool(row.get("final",{}).get("intervened")),
                   valid=bool(row["excluded"] is None and (base is None or row["decision"]["valid"])),
                   decision_s=row.get("decision_wall_s"), source=marker["sha256"], scene=scene["layer_sha256"])
    return row, trace, folder, summary


def _statistics(rows):
    """All scheduled flights remain in the denominators. Matched sets are additional."""
    result = {}
    for agent in AGENTS:
        for stage in ("nominal","offset"):
            group = [r for r in rows if r["item"]["agent"] == agent
                     and (r["item"]["condition"] == "nominal") == (stage == "nominal")]
            reached = [r for r in group if r["reached"]]
            matched = [r for r in reached if r["matched"]]
            def count(data):
                return dict(n=len(data), completed=sum(r["success"] for r in data),
                            interventions=sum(r["intervened"] for r in data),
                            valid_completed=sum(r["valid"] and r["success"] for r in data),
                            expected_skill=sum(r["valid"] and r["intervened"] == (stage == "offset") for r in data))
            result[f"{stage}/{agent}"] = dict(scheduled=len(group),
                    first_rgb_hit=sum(r["views"][0]["hit"] for r in group),
                    unconfirmed=len(group)-len(reached), completed=sum(r["success"] for r in group),
                    reached=count(reached), matched=count(matched))
    return result


def _boundary(root, i, parent_pid, startup_s):
    return dict(parent_pid=parent_pid, startup_s=startup_s, schedule_sha256=runner.digest(root/"schedule.json"),
                previous_exit_sha256=runner.digest(root/f"exit_{i-1:04d}.json") if i else None)


def _prefix(root, plan):
    """A new coordinator is valid only at a recorded, hash-linked restart."""
    count = len(list(root.glob("item_*")))
    _require(count <= len(plan["episodes"])
             and {p.name for p in root.glob("item_*")} == {f"item_{i:04d}" for i in range(count)}
             and {p.name for p in root.glob("exit_*")} == {f"exit_{i:04d}.json" for i in range(count)}
             and {p.name for p in root.glob("usd_*")} <= {f"usd_{i:04d}" for i in range(count)}
             and {p.name for p in root.glob("resume_*")} <= {f"resume_{i:04d}.json" for i in range(count)},
             "Incomplete or noncontiguous episode evidence. Preserve this batch without overwriting it")
    infos, children = [], set()
    parent, info = None, plan["config"]["model"]
    for i in range(count):
        folder = root/f"item_{i:04d}"
        _require(folder.is_dir() and not folder.is_symlink(), "Missing or linked episode")
        process = _read(folder/"process.json")
        _require(set(process) == {"parent_pid", "pid"}
                 and all(type(n) is int and n > 0 for n in process.values())
                 and process["pid"] != process["parent_pid"] and process["pid"] not in children,
                 "Expected separate Isaac processes")
        children.add(process["pid"])
        boundary = root/f"resume_{i:04d}.json"
        if boundary.exists() or boundary.is_symlink():
            mark = _read(boundary)
            parent = process["parent_pid"]
            startup = mark.get("startup_s")
            _require(type(startup) in (int, float) and 0 < startup < float("inf")
                     and mark == _boundary(root, i, parent, startup), "Invalid restart boundary")
            info = dict(info, startup_s=startup)
        if parent is None:
            parent = process["parent_pid"]
        _require(parent == process["parent_pid"], "Coordinator changed without a restart boundary")
        infos.append(info)
    return infos


def verify(root):
    plan = _plan(root)
    items, config = plan["episodes"], plan["config"]
    infos = _prefix(root, plan)
    _require(len(infos) == len(items), "Incomplete episodes")
    model = runner.X650Model("tilt")
    rows, matches = [], []
    for job, seed in itertools.product(plan["jobs"], plan["seeds"]):
        data = {}
        for i, item in enumerate(items):
            if (job,seed) == (item["job"],item["seed"]):
                # Only the matching code uses the common alias. The actual
                # schedule, classifier and flight retain their signed X/Y axis.
                key = ("nominal" if item["condition"] == "nominal" else "lateral", item["agent"])
                data[key] = _read_episode(root, i, item, config, model, info=infos[i])
        check = transfer._match(*[{k:v[i] for k,v in data.items()} for i in range(3)], AGENTS)
        matches.append(dict(job=job, seed=seed, **check))
        rows.extend(dict(v[3], matched=check["matched"]) for v in data.values())
    return dict(version=VERSION, schedule_sha256=runner.digest(root/"schedule.json"), rows=rows,
                matches=matches, metrics=_statistics(rows),
                by_job={j:_statistics([r for r in rows if r["item"]["job"] == j]) for j in plan["jobs"]})


def _lock(stack, path, mode):
    _require(not path.is_symlink(), "Cannot lock a linked file")
    stream = stack.enter_context(path.open(mode))
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return stream


def run(args):
    resume = getattr(args, "resume", False)
    root, cache, solver = [p.resolve() for p in (args.output,args.kit_root,args.arc_solver)]
    schedule = _items(args.jobs, args.seed)
    _require(args.threads > 0 and root.exists() == resume and not args.output.is_symlink()
             and cache != root, "Use positive threads and a fresh output, or --resume with the original batch")
    if resume:
        _require(root.is_dir(), "Missing batch directory")
    cache.mkdir(exist_ok=True,parents=True)
    with ExitStack() as locks:
        _lock(locks, cache/".x650-benchmark.lock", "a")
        if resume:
            _lock(locks, root/"schedule.json", "r")
        _run_locked(args, root, cache, solver, schedule, resume, locks)


def _run_locked(args, root, cache, solver, schedule, resume, locks):
    build = transfer._build(solver)
    start = 0
    if resume:
        plan = _plan(root)
        cfg = plan["config"]
        _require(plan["jobs"] == args.jobs and plan["seeds"] == args.seed and plan["episodes"] == schedule
                 and cfg["solver_sha256"] == build and cfg["model"]["threads"] == args.threads,
                 "Resume requires the original jobs, seeds, solver and thread count")
        infos = _prefix(root, plan)
        start = len(infos)
        if start == len(schedule):
            return _finish(root)
        _require(not (root/"agent.json").exists() and not (root/"agent.json").is_symlink(),
                 "Unexpected aggregate in unfinished batch")
        model = runner.X650Model("tilt")
        for i, info in enumerate(infos):
            # Includes valid no-grasp and missed-handoff outcomes. A failed
            # physical outcome is a measurement and can never trigger a rerun.
            _read_episode(root, i, schedule[i], cfg, model, info=info)
        print("Verified agent prefix", start, "/", len(schedule), flush=True)
    lock = point._checkpoint_files(args.model)
    fingerprint = point._checkpoint(args.model, lock)
    if resume:
        _require(cfg["perception"]["checkpoint"] == fingerprint, "Checkpoint changed since original batch")
    with Worker(args.model_python, args.model, args.threads) as worker:
        _require(point._checkpoint_files(args.model) == lock, "Checkpoint changed during initialization")
        config = _config(worker.info, fingerprint, build)
        if resume:
            _require(dict(config, model=cfg["model"]) == cfg
                     and point._identity(worker.info) == point._identity(cfg["model"]),
                     "Worker or protocol changed since original batch")
        else:
            root.mkdir(parents=True, exist_ok=False)
            stream = _lock(locks, root/"schedule.json", "x")
            json.dump(dict(config=config, jobs=args.jobs, seeds=args.seed, episodes=schedule), stream,
                      indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
        for i in range(start, len(schedule)):
            item = schedule[i]
            _require(point._checkpoint_files(args.model) == lock, "Checkpoint changed during run")
            worker.ensure_alive()
            if resume and i == start:
                mark = _boundary(root, i, os.getpid(), worker.info["startup_s"])
                with (root/f"resume_{i:04d}.json").open("x") as stream:
                    json.dump(mark, stream, indent=2, allow_nan=False)
            _launch(root, cache, solver, worker, i, item)
            print("Agent", i+1, "/", len(schedule), item["job"], flush=True)
        _require(point._checkpoint_files(args.model) == lock, "Checkpoint changed during run")
    _finish(root)


def _finish(root):
    report = verify(root)
    dest = root/"agent.json"
    if dest.exists() or dest.is_symlink():
        _require(_read(dest) == report, "Changed aggregate")
    else:
        save_json(dest, report)
    print(json.dumps(report["metrics"],indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    live = sub.add_parser("run")
    live.add_argument("--jobs", nargs="+", choices=JOBS, default=list(JOBS))
    live.add_argument("--seed", nargs="+", type=int, required=True)
    for name in ("--kit-root", "--arc-solver", "--output"):
        live.add_argument(name, type=Path, required=True)
    live.add_argument("--threads", type=int, default=10)
    live.add_argument("--model", type=Path, default=MODEL)
    live.add_argument("--model-python", default=sys.executable)
    live.add_argument("--resume", action="store_true",
                      help="Verify and skip a contiguous completed prefix. Refuse any partial episode")
    replay = sub.add_parser("verify")
    replay.add_argument("--input", type=Path, required=True)
    replay.add_argument("--output", type=Path)
    child = sub.add_parser("_child")
    for name in ("input","kit_root","arc_solver"):
        child.add_argument(name,type=Path)
    child.add_argument("index",type=int)
    child.add_argument("fd",type=int)
    args = parser.parse_args(argv)
    if args.mode == "run":
        run(args)
    elif args.mode == "_child":
        _child(args)
    else:
        report = verify(args.input)
        if (args.input/"agent.json").exists():
            _require(_read(args.input/"agent.json") == report, "Changed aggregate")
        if args.output:
            _require(not args.output.exists(), "Output already exists")
            save_json(args.output, report)
        print(json.dumps(report["metrics"],indent=2))


if __name__ == "__main__":
    main()
