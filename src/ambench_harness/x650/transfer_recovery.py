"""Independent A1/I1 test of the frozen K1 carry-recovery skills."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import itertools
import json
from pathlib import Path
import secrets
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import delivery, recover_isolated as isolated, recover_protocol as p
from . import recover_run as runner, recover_vlm as vlm, workcell
from ..unified.stages import digest

VERSION = "x650-l1-transfer-recovery-v1"
JOBS = ("A1", "I1")
CONDITIONS = ("nominal", "lateral")
ARMS = {"rules": p.AGENTS, "preview": ("preview",)}
GOAL = "Place the carried object in the green tray, release and withdraw."
OFFSET = .260  # world +X, towards the centre of the bench


def path(plan, condition, delta=(0., 0.)):
    """Use K1's retiming and correction. Only change the pre-handoff carry."""
    if condition not in CONDITIONS:
        raise ValueError("Unknown transfer condition")
    refs = p.path(plan, "nominal", delta)
    seconds, _, pos, velocity, _, _ = refs
    if condition == "lateral":
        pos[:, 0] += OFFSET * delivery._blend(seconds, p.START/p.HZ, 31.75)
        slot = slice(p.START, p.HANDOFF+p.EXTRA)
        velocity[slot] = np.gradient(pos, 1/p.HZ, axis=0)[slot]
    speed = np.linalg.norm(velocity[p.START:p.HANDOFF+p.EXTRA], axis=1)
    if not np.all(speed <= .15):
        raise ValueError("Carry or correction exceeds 150 mm/s")
    return refs


def classify(case, report, states, condition):
    """Require a measured +X displacement throughout the last 100 ms."""
    if case["job"] not in JOBS or condition not in CONDITIONS:
        raise ValueError("Unexpected transfer case")
    first = p.classify(case, report, states, "nominal")
    if condition == "lateral":
        pos = np.asarray([workcell.measured_center(report, case["target"], row[1:8])
                          for row in states[-13:]])
        x, y = (pos[:, :2]-case["destination"][:2]).T
        first["verified"] = bool(first["held"] and first["transport"] is False
                                 and np.all((x > .20) & (x < .32) & (abs(y) < .05)))
    return first


def observation(states, wrist, destination):
    return dict(p.observation(states, wrist, destination), instruction=GOAL)


class Preview(vlm.PreviewExperiment):
    agents = ARMS["preview"]
    version = VERSION + "-preview"


@contextmanager
def _adapt(job):
    """Bind the two K1 case factories and protocol hooks for one serial process.

    Neither workcell nor recover_protocol is modified. Both the physical child
    and the offline verifier call exactly the same runner and adapter.
    """
    if job not in JOBS:
        raise ValueError("Expected A1 or I1")
    def make_case(seed, legacy_job):
        if legacy_job != "K1":
            raise ValueError("Unexpected base runner")
        return workcell.make_case(seed, job)

    request = vlm._request
    def prompt(packet, agent):
        query, shift, size = request(packet, agent)
        query["prompt"] = query["prompt"].replace("the carried can", "the carried object")
        return query, shift, size

    def progress(*args, **kwargs):
        if args and args[0] == "K1 recovery":
            args = (job + " transfer", *args[1:])
        print(*args, **kwargs)

    cell = SimpleNamespace(**dict(vars(workcell), make_case=make_case))
    protocol = SimpleNamespace(**dict(vars(p), path=path, classify=classify, observation=observation))
    with (patch.object(runner, "workcell", cell), patch.object(runner, "protocol", protocol),
          patch.object(runner, "print", progress, create=True),
          patch.object(vlm, "GOAL", GOAL), patch.object(vlm, "_request", prompt)):
        yield


def _signature(files):
    return hashlib.sha256("".join(digest(f) for f in files).encode()).hexdigest()


def _build(directory):
    from .arc_native import _LIB
    return _signature([directory/"x650_arc.json", directory/_LIB,
                       directory/"c_generated_code"/("libacados_ocp_solver_x650_arc"+Path(_LIB).suffix)])


def _sources():
    names = ("transfer_recovery", "recover_isolated", "recover_protocol", "recover_run", "recover_vlm",
             "recover_vlm_worker", "delivery", "observation", "flight", "l1", "workcell", "arc_native")
    return _signature(Path(__file__).with_name(name+".py") for name in names)


def _config(arm, video, build, sources, model=None):
    if (arm not in ARMS or (arm == "preview") != (model is not None) or type(video) is not bool
            or any(len(s) != 64 or any(c not in "0123456789abcdef" for c in s) for s in (build, sources))):
        raise ValueError("Unexpected transfer configuration")
    cfg = runner._config("cpu", True, video)
    del cfg["job"], cfg["short_m"]
    cfg.update(protocol=VERSION, base_protocol=p.PROTOCOL, execution="fresh_kit_per_episode",
               arm=arm, offset_xy_m=[OFFSET, 0.], solver_sha256=build, sources_sha256=sources)
    if model is not None:
        cfg["model"] = vlm.validate_info(model)
    return cfg


def _items(jobs, seeds, arm):
    if (not jobs or not seeds or not set(jobs) <= set(JOBS) or len(set(jobs)) != len(jobs)
            or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("Use unique A1/I1 jobs and unique nonnegative seeds")
    return [dict(job=j, seed=s, condition=c, agent=a)
            for j, s, c, a in itertools.product(jobs, seeds, CONDITIONS, ARMS[arm])]


def _load_plan(root):
    plan = runner.load(root/"schedule.json")
    cfg = plan["config"]
    expected = _config(cfg["arm"], cfg["video"], cfg["solver_sha256"], cfg["sources_sha256"], cfg.get("model"))
    items = _items(plan["jobs"], plan["seeds"], cfg["arm"])
    key = lambda item: json.dumps(item, sort_keys=True)
    if cfg != expected or sorted(plan["episodes"], key=key) != sorted(items, key=key):
        raise ValueError("Incomplete, duplicate or altered transfer schedule")
    return plan


def _command(root, cache, solver, index):
    return [sys.executable, "-u", "-m", "ambench_harness.x650.transfer_recovery", "_child",
            str(root), str(cache), str(solver), str(index)]


def _child(argv):
    plan = _load_plan(Path(argv[0]))
    cfg = plan["config"]
    if cfg["solver_sha256"] != _build(Path(argv[2])) or cfg["sources_sha256"] != _sources():
        raise ValueError("Physics child does not match the scheduled build")
    with _adapt(plan["episodes"][int(argv[3])]["job"]):
        isolated.main(argv)


def run(args):
    items = _items(args.jobs, args.seed, args.arm)
    secrets.SystemRandom().shuffle(items)
    root, solver = args.output.resolve(), args.arc_solver.resolve()
    if root.exists():
        raise FileExistsError(root)
    cache = args.kit_root.resolve() if args.kit_root else root/"kit"
    build, sources = _build(solver), _sources()
    worker = nullcontext()
    if args.arm == "preview":
        if not (args.model/"config.json").is_file() or args.threads < 1:
            raise ValueError("Expected a local Qwen checkpoint and positive CPU thread count")
        worker = vlm.Worker(args.model_python, args.model, args.threads)
    root.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=True)
    with worker as session, patch.object(isolated, "_command", _command):
        experiment = Preview(session.info, session) if session is not None else None
        cfg = _config(args.arm, args.video, build, sources, session.info if session is not None else None)
        runner.save_json(root/"schedule.json", dict(config=cfg, jobs=args.jobs, seeds=args.seed, episodes=items))
        for i, item in enumerate(items):
            with _adapt(item["job"]):
                isolated.launch(root, cache, solver, i, item["agent"], experiment)
    report = verify([root])
    runner.save_json(root/"transfer_summary.json", report)
    return report


def _match(records, traces, folders, agents):
    reasons = [f"{c}/{a}: {r['excluded']}" for (c, a), r in records.items() if r["excluded"]]
    checks = {}
    scenes = {(r["mass_kg"], r["files"]["case.json"],
               r["files"][f"{r['item']['job']}_native_{r['item']['seed']}.json"]) for r in records.values()}
    if len(scenes) != 1:
        reasons.append("scene_mismatch")
    if not reasons:
        for a in agents:
            checks[a] = p.compare(traces["nominal", a], traces["lateral", a], p.START)
        for c in CONDITIONS:
            for a, b in itertools.combinations(agents, 2):
                left, right = (c, a), (c, b)
                check = p.compare(traces[left], traces[right], p.HANDOFF)
                with (np.load(folders[left]/"wrist_handoff.npz", allow_pickle=False) as x,
                      np.load(folders[right]/"wrist_handoff.npz", allow_pickle=False) as y):
                    rgb = np.abs(x["rgb"].astype(float)-y["rgb"])
                    check.update(rgb_mae=float(rgb.mean()), rgb_max=int(rgb.max()),
                                 depth_identical=np.array_equal(x["depth"], y["depth"], equal_nan=True))
                checks[f"{c}/{a}/{b}"] = check
        reasons.extend(key for key, test in checks.items() if not test["passed"])
    return dict(matched=not reasons, excluded=reasons, checks=checks)


def _metrics(groups, agents):
    matched = [g for g in groups if g["matched"]]
    table = {}
    for condition in CONDITIONS:
        rows = [g["cases"][condition] for g in matched]
        result = dict(n=len(rows))
        for agent in agents:
            data = [r[agent] for r in rows]
            valid = [r.get("decision", {}).get("valid", True) for r in data]
            success = [v and r["final"]["success"] for v, r in zip(valid, data)]
            entry = dict(physical_completed=sum(r["final"]["success"] for r in data),
                         valid_completed=sum(success), invalid=len(data)-sum(valid),
                         correct_skill=sum(v and r["final"]["intervened"] == (condition == "lateral")
                                           for v, r in zip(valid, data)),
                         interventions=sum(r["final"]["intervened"] for r in data),
                         intervened_but_failed=sum(r["final"]["intervened"] and not r["final"]["success"]
                                                   for r in data))
            if agent != "continue" and "continue" in agents:
                baseline = [r["continue"]["final"]["success"] for r in rows]
                gained = sum(b and not a for a, b in zip(baseline, success))
                lost = sum(a and not b for a, b in zip(baseline, success))
                entry["vs_continue"] = dict(gained=gained, lost=lost,
                                            net_gain=(gained-lost)/len(rows) if rows else None,
                                            physical_net_gain=(entry["physical_completed"]-sum(baseline))/len(rows)
                                            if rows else None)
            result[agent] = entry
        table[condition] = result
    return dict(planned_seeds=len(groups), matched_seeds=len(matched), by_condition=table,
                excluded_seeds=[g["seed"] for g in groups if not g["matched"]])


def verify(roots):
    """Rebuild all episodes before matching. No Isaac, solver or model needed."""
    if not 1 <= len(roots) <= 2:
        raise ValueError("Use one run or one rules/preview pair")
    plans = [_load_plan(Path(r)) for r in roots]
    jobs, seeds = plans[0]["jobs"], plans[0]["seeds"]
    configs = {plan["config"]["arm"]: plan["config"] for plan in plans}
    comparable = [{k: v for k, v in plan["config"].items() if k not in ("arm", "model")} for plan in plans]
    if (len(configs) != len(plans) or comparable[0] != comparable[-1]
            or any(set(x["jobs"]) != set(jobs) or set(x["seeds"]) != set(seeds) for x in plans)):
        raise ValueError("Expected matching jobs, seeds and physics with unique arms")
    agents = tuple(a for arm in ARMS if arm in configs for a in ARMS[arm])
    model = runner.X650Model("tilt")
    index = {}
    for root, plan in zip(map(Path, roots), plans):
        cfg = plan["config"]
        exp = Preview(cfg["model"]) if "model" in cfg else None
        isolated.check_processes(root, len(plan["episodes"]))
        for i, item in enumerate(plan["episodes"]):
            key = item["job"], item["seed"], item["condition"], item["agent"]
            index[key] = (root/f"item_{i:04d}", item, cfg, exp)

    groups, metrics = {}, {}
    for job in jobs:
        groups[job] = []
        with _adapt(job):
            for seed in seeds:
                records, traces, folders = {}, {}, {}
                cases = {c: {} for c in CONDITIONS}
                for c, a in itertools.product(CONDITIONS, agents):
                    folder, item, cfg, exp = index[job, seed, c, a]
                    record, trace = runner._read_episode(folder, item, cfg, model, experiment=exp)
                    records[c, a], traces[c, a], folders[c, a] = record, trace, folder
                    cases[c][a] = dict(record, directory=folder.name)
                match = _match(records, traces, folders, agents)
                groups[job].append(dict(seed=seed, cases=cases, **match))
        metrics[job] = _metrics(groups[job], agents)
    return dict(protocol=VERSION, configs=configs, sources_match_local=_sources() == comparable[0]["sources_sha256"],
                metrics=metrics, groups=groups)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_child"]:
        return _child(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("run")
    live.add_argument("--arm", choices=ARMS, required=True)
    live.add_argument("--jobs", nargs="+", choices=JOBS, default=list(JOBS))
    live.add_argument("--seed", nargs="+", type=int, default=list(range(701, 706)))
    live.add_argument("--arc-solver", type=Path, required=True)
    live.add_argument("--kit-root", type=Path)
    live.add_argument("--output", type=Path, required=True)
    live.add_argument("--model", type=Path, default=vlm.MODEL)
    live.add_argument("--model-python", default=sys.executable)
    live.add_argument("--threads", type=int, default=10)
    live.add_argument("--video", action="store_true")
    audit = commands.add_parser("verify")
    audit.add_argument("--input", nargs="+", type=Path, required=True)
    audit.add_argument("--output", type=Path, help="New JSON file for full audit")
    args = parser.parse_args(argv)
    if args.command == "run":
        report = run(args)
    else:
        report = verify(args.input)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report["metrics"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
