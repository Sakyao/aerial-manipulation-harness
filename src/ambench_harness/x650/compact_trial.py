"""Independent X650 L1 feedback physical flights. Keep this experiment outside benchmark scoring."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import scipy

from . import arc_native, check_l1, compact_replay, flight, l1, feedback_observation
from .compact_control import CompactCompensation, CompactFlightControl
from .control_replay import unpack
from .fast_control import FastFlightControl
from .fast_replay import _stats
from .flight import HZ
from .mpc import LoadCompensation
from .timing import StepTiming


PROTOCOL = "x650-compact-l1-physical-v1"
JOBS = ("K1", "A1", "I1")
PATHS = {"fast": (FastFlightControl, LoadCompensation),
         "compact": (CompactFlightControl, CompactCompensation),
         "linear": (flight.FlightControl, LoadCompensation)}
MODULE = "ambench_harness.x650.compact_trial"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_text())


def _save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _runtime(directory):
    ext = Path(arc_native._LIB).suffix
    files = ("x650_arc.json", arc_native._LIB, "c_generated_code/libacados_ocp_solver_x650_arc"+ext)
    sources = ("l1", "flight", "delivery", "feedback_observation", "compact_control", "fast_control",
               "mpc", "arc_nmpc", "arc_native", "compact_trial")
    return dict(build={f: _hash(directory/f) for f in files},
                sources={f: _hash(Path(__file__).with_name(f+".py")) for f in sources},
                numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version(),
                machine=platform.machine(), threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")})


def _schedule(jobs, seeds, linear):
    _require(jobs and len(set(jobs)) == len(jobs) and set(jobs) <= set(JOBS), "Invalid jobs")
    _require(seeds and len(set(seeds)) == len(seeds) and all(type(s) is int and s >= 0 for s in seeds),
             "Invalid seeds")
    arms = list(PATHS)[:3 if linear else 2]
    rows = []
    for i, seed in enumerate(seeds):
        for j, job in enumerate(jobs):
            k = (i+j) % len(arms)
            rows.extend(dict(job=job, seed=seed, backend=name) for name in arms[k:]+arms[:k])
    return rows


def _folder(root, row):
    return root / f"{row['job']}-{row['seed']}" / row["backend"]


def _args(plan, row, out):
    args = ["--job", row["job"], "--seed", str(row["seed"]), "--output", str(out),
            "--kit-root", plan["kit_root"], "--device", "cpu", "--timing", "--observation-policy", "feedback",
            "--slew-reference", "--compensation-limit-n", "6", "--active-view"]
    if row["backend"] != "linear":
        args.extend(["--arc-native", "--arc-solver", plan["arc_solver"]])
    if row["backend"] == "fast":
        args.append("--fast-control")
    return args


def _values(control, command, arm, finger):
    parts = [command.thrust, command.tilt, arm, [finger]]
    if control.nonlinear:
        parts.append(control.controller.actuation[-1])
    return np.concatenate([*parts, control.compensation.bias])


class _Tap:
    """Observe the command at plant entry, after the original control timer has stopped."""

    def __init__(self, plant):
        self.plant = plant
        self.outputs = []

    def step(self, command, arm, finger):
        self.outputs.append(_values(self.control, command, arm, finger))
        self.plant.step(command, arm, finger)


def _label(name):
    controller, compensation = PATHS[name]
    return dict(control_class=controller.__name__, compensation_class=compensation.__name__)


@contextmanager
def _installed(name, identity):
    """Child only. All actual simulation, visual planning and verdicts stay in l1."""
    original = l1.run
    controller, compensation = PATHS[name]
    taps = []

    def make(plant, model, bias, *, slew_reference, arc_solver, fast_control):
        _require(not taps and type(bias) is compensation and slew_reference
                 and fast_control == (name == "fast") and (arc_solver is None) == (name == "linear"),
                 "Unexpected controller settings")
        tap = _Tap(plant)
        knobs = dict(slew_reference=slew_reference, arc_solver=arc_solver)
        if name == "compact":
            ctl = CompactFlightControl(tap, model, bias, **knobs)
        else:
            ctl = flight.make_control(tap, model, bias, fast_control=fast_control, **knobs)
        _require(type(ctl) is controller and type(ctl.compensation) is compensation, "Wrong controller")
        tap.control = ctl
        taps.append(tap)
        return ctl

    def run(plant, model, case, home, out, video, **options):
        result = original(plant, model, case, home, out, video, **options)
        np.savez_compressed(out/"trial_outputs.npz", data=np.asarray(taps[0].outputs, dtype=float))
        return dict(result, trial=dict(**identity, **_label(name)))

    with patch.object(l1, "make_control", make), patch.object(l1, "LoadCompensation", compensation), \
            patch.object(l1, "run", run):
        yield


def _child(root, index):
    plan = _read(root/"plan.json")
    row = plan["schedule"][index]
    _require(plan["protocol"] == PROTOCOL and _runtime(Path(plan["arc_solver"])) == plan["runtime"],
             "Source, solver or environment changed")
    identity = dict(protocol=PROTOCOL, run_id=plan["run_id"], index=index, pid=os.getpid(), **row)
    args = _args(plan, row, _folder(root, row))
    with _installed(row["backend"], identity), patch.object(sys, "argv", ["l1", *args]):
        l1.main()


def _timing(out, raw, n, nonlinear):
    if not n:
        _require(not (out/"timing.csv").exists() and "timing" not in raw, "Unexpected motion timing")
        return {}
    header = ",".join(k+"_ns" for k in StepTiming.fields)
    a = check_l1._csv(out/"timing.csv", header, n)
    _require(np.all(a == np.floor(a)) and np.all((0 <= a) & (a < 2**53)), "Invalid nanoseconds")
    axis, mpc, alloc, control, physics, ros, tick = a.astype(np.int64).T
    _require(np.all((mpc > 0) & (mpc >= axis) & (alloc > 0) & (physics > 0) & (ros == 0)
                    & (control >= mpc+alloc) & (tick >= control+physics)), "Invalid nested timing")
    stats = {}
    for key, col in zip(StepTiming.fields, a.T):
        ms = col/1e6
        stats[key] = dict(zip(("p50", "p95", "p99"), np.percentile(ms, [50, 95, 99]).tolist()),
                          mean=float(ms.mean()), over_period=int(np.sum(ms > 1000/HZ)))
    wall = float(tick.sum()/1e9)
    check_l1._match("timing", raw["timing"], dict(ticks=n, ros=False, video=False, wall_s=wall,
                    period_ms=1000/HZ, real_time_factor=n/HZ/wall, ms=stats))
    times = dict(control=control, mpc_wrench=mpc, allocation=alloc, plant_step=physics, tick=tick)
    if nonlinear:
        solve = check_l1._csv(out/"nmpc.csv", "tick,status,solve_ns", HZ+n)[HZ:, 2].astype(np.int64)
        _require(np.all((axis == 0) & (solve > 0) & (solve <= mpc)), "Bad native timing")
        times.update(solve=solve, outside_solve=control-solve)
    else:
        _require(np.all(axis > 0), "Missing linear MPC timings")
        times.update(axis_calls=axis)
    return times


def _array(path, rows, cols):
    with np.load(path, allow_pickle=False) as archive:
        data = archive["data"]
    _require(data.dtype == np.float64 and data.shape == (rows, cols) and np.isfinite(data).all(),
             f"Invalid {path.name} trace")
    return data


def _equal(x, y):
    return x.shape == y.shape and np.array_equal(x.view(np.uint64), y.view(np.uint64))


def _audit_arm(out, row, identity):
    name = row["backend"]
    nonlinear = name != "linear"
    info = check_l1.check_episode(out)
    raw, case = _read(out/"result.json"), _read(out/"case.json")
    check_l1._match("trial", raw, dict(trial=dict(**identity, **_label(name)), device="cpu",
                    fast_control=name == "fast"))
    check_l1._match("profile", info, dict(controller="arc_nmpc" if nonlinear else "linear",
            solver_interface="native" if nonlinear else "linear", job=row["job"], seed=row["seed"],
            observation_policy=feedback_observation.POLICY, carry_offset_m=0., settle_checked=True,
            viewpoint_mode="on_rejection", compensation_limit_n=6., finger_slew_from="reference"))
    _require(not (out/"overview.mp4").exists() and raw.get("video_frames", 0) == 0 and
             "ros_reference_ticks" not in raw, "Unexpected video/ROS")
    n = raw.get("ticks", 0)
    inputs = _array(out/"control_inputs.npz", HZ+n, 38)
    outputs = _array(out/"trial_outputs.npz", HZ+n, 33 if nonlinear else 15)
    reference = np.r_[case["base_init_m"], 0., l1.ARM, l1.OPEN, np.zeros(3)]
    _require(np.all(inputs[:HZ, 27:] == reference), "Mismatched settling command")
    if nonlinear:
        check_l1._match("nmpc", raw["nmpc"], dict(solver="acados", algorithm="SQP_RTI",
                qp="PARTIAL_CONDENSING_HPIPM", horizon_steps=32, horizon_s=.64))
        allocation = np.loadtxt(out/"allocation.csv", delimiter=",", skiprows=1, ndmin=2)
        _require(_equal(outputs[:, 12:30], allocation), "Allocation trace mismatch")
    if n:
        flight_log = np.loadtxt(out/"flight.csv", delimiter=",", skiprows=1, ndmin=2)
        _require(_equal(outputs[HZ:, :4], flight_log[:, 22:26])
                 and _equal(outputs[HZ:, -3:], flight_log[:, -3:]), "Command trace mismatch")
    timing = _timing(out, raw, n, nonlinear)
    first = "wrist_initial.npz" if raw["observation_count"] == 2 else "wrist.npz"
    with np.load(out/first, allow_pickle=False) as cam:
        frame = {k: cam[k] for k in ("depth", "mask", "K", "camera_to_world")}
    evidence = {p.name: _hash(p) for p in sorted(out.iterdir()) if p.suffix in (".npz", ".json", ".csv")}
    metrics = dict(**row, **_label(name), pid=identity["pid"], ticks=n, observation_count=raw["observation_count"],
                   outcome=info["outcome"], success=info["success"], stages=info["stages"],
                   audit_passed=info["audit_passed"], timings={k: _stats(v) for k, v in timing.items()},
                   evidence_sha256=evidence)
    return dict(metrics=metrics, timing=timing, inputs=inputs, outputs=outputs, frame=frame,
                case=case, scene=_read(out/(case["scene"]+".json")), settled=_read(out/"settle.json"))


def _replay(data, name, directory):
    """Fresh opposite controller on one *whole* recorded trajectory. No physics or timing claims."""
    ctl = compact_replay._controller(name, l1.X650Model("tilt"), directory, 6., True)
    records = []
    for row in data:
        ctl.step(*unpack(row))
        records.append(_values(ctl, *ctl.plant.command))
    _require(len(ctl.controller.samples) == len(data) and all(status == 0 for _, status, _ in ctl.controller.samples),
             "Missing native replay solve")
    return np.asarray(records)


def _same_frame(a, b):
    return all(np.array_equal(a["frame"][k], b["frame"][k], equal_nan=True) for k in a["frame"])


def _pair(arms, folder, build=None):
    fast, compact = arms["fast"], arms["compact"]
    _require(all(x["case"] == fast["case"] and x["scene"] == fast["scene"] for x in arms.values()),
             "Different nominal case or scene")
    identical = _equal(fast["inputs"], compact["inputs"])
    proofs = {}
    if identical:
        _require(_equal(fast["outputs"], compact["outputs"]), "Different ARC outputs on identical inputs")
    else:
        for source, other in (("fast", "compact"), ("compact", "fast")):
            record = arms[source]
            target = folder/f"{other}-on-{source}.npz"
            if build is not None:
                predicted = _replay(record["inputs"], other, build)
                with target.open("xb") as stream:
                    np.savez_compressed(stream, data=predicted)
            replayed = _array(target, len(record["inputs"]), 33)
            _require(_equal(record["outputs"], replayed), f"{other} replay diverged on {source} inputs")
            proofs[target.name] = _hash(target)
    a, b = fast["metrics"], compact["metrics"]
    same_result = all(a[k] == b[k] for k in ("success", "stages", "outcome", "audit_passed"))
    n = min(len(fast["inputs"]), len(compact["inputs"]))
    same = np.all(fast["inputs"][:n].view(np.uint64) == compact["inputs"][:n].view(np.uint64), axis=1)
    prefix = int(np.flatnonzero(~same)[0]) if not same.all() else n
    return dict(job=a["job"], seed=a["seed"], same_first_frame=_same_frame(fast, compact),
                same_settle=fast["settled"] == compact["settled"], same_inputs=identical,
                matched_prefix_steps=prefix, same_physical_verdict=same_result,
                same_states=a["evidence_sha256"].get("states.csv") == b["evidence_sha256"].get("states.csv")
                    if a["ticks"] and b["ticks"] else None,
                bitwise_equal=True, same_input_evidence="two_physical_flights" if identical else "cross_replay",
                replay_sha256=proofs, motion_timing_pair=identical and a["ticks"] > 0,
                linear_same_first_frame=_same_frame(fast, arms["linear"]) if "linear" in arms else None)


def _summaries(groups, *, matched=False):
    result = {}
    for group, runs in groups.items():
        result[group] = {}
        for name in PATHS:
            rows = [x[name]["timing"] for x in runs if name in x and x[name]["timing"]]
            if rows:
                result[group][name] = dict(episodes=len(rows), ticks=sum(len(t["control"]) for t in rows),
                        timings={k: _stats(np.concatenate([t[k] for t in rows])) for k in rows[0]})
        if matched:
            fast, compact = [np.concatenate([r[k]["timing"]["control"] for r in runs])
                             for k in ("fast", "compact")]
            result[group]["control_change"] = dict(
                mean_reduction=float(1.-compact.mean()/fast.mean()),
                p50_reduction=float(1.-np.median(compact)/np.median(fast)),
                median_saving_us=float(np.median(fast-compact)/1e3))
    return result


def audit(root, *, build=None):
    plan = _read(root/"plan.json")
    schedule = _schedule(plan["jobs"], plan["seeds"], plan["include_linear"])
    _require(plan["protocol"] == PROTOCOL and plan["schedule"] == schedule, "Invalid trial plan")
    if build is not None:
        _require(_runtime(build) == plan["runtime"], "Changed solver or code during experiment")
    groups, matched = defaultdict(list), defaultdict(list)
    records, pairs, issues = [], [], []
    ids = set()
    expected = 3 if plan["include_linear"] else 2
    arms = {}
    for i, row in enumerate(schedule):
        folder = _folder(root, row)
        if i % expected == 0:
            arms = {}
        try:
            dispatch = _read(folder.with_suffix(".process.json"))
            pid = dispatch["pid"]
            _require(type(pid) is int and pid > 0 and pid not in ids and dispatch["returncode"] == 0,
                     "Non-independent or failed process")
            ids.add(pid)
            identity = dict(**row, pid=pid, index=i, protocol=PROTOCOL, run_id=plan["run_id"])
            record = _audit_arm(folder, row, identity)
            records.append(record["metrics"])
            arms[row["backend"]] = record
        except (ValueError, RuntimeError, OSError, IndexError, KeyError, TypeError) as exc:
            issues.append(dict(**row, error=str(exc)))
        if (i+1) % expected == 0 and {"fast", "compact"} <= arms.keys():
            try:
                pair = _pair(arms, folder.parent, build)
                pairs.append(pair)
                for group in ("all", row["job"]):
                    groups[group].append(arms)
                    if pair["motion_timing_pair"]:
                        matched[group].append({k: arms[k] for k in ("fast", "compact")})
            except (ValueError, RuntimeError, OSError, IndexError, KeyError, TypeError) as exc:
                issues.append(dict(job=row["job"], seed=row["seed"], backend="pair", error=str(exc)))
    return dict(protocol=PROTOCOL, plan_sha256=_hash(root/"plan.json"), complete=not issues,
                independent_flights=len(records), verified_pairs=len(pairs), episodes=records,
                pairs=pairs, issues=issues, closed_loop=_summaries(groups), matched_arc=_summaries(matched, matched=True))


def run(args):
    schedule = _schedule(args.jobs, args.seed, args.include_linear)
    root, build = args.output.resolve(), args.arc_solver.resolve()
    runtime = _runtime(build)
    plan = dict(protocol=PROTOCOL, jobs=args.jobs, seeds=args.seed, include_linear=args.include_linear,
                schedule=schedule, arc_solver=str(build), kit_root=str(args.kit_root.resolve()),
                runtime=runtime, run_id=uuid4().hex)
    root.mkdir(parents=True, exist_ok=False)
    _save(root/"plan.json", plan)
    for i, row in enumerate(schedule):
        folder = _folder(root, row)
        folder.parent.mkdir(exist_ok=True)
        command = [sys.executable, "-m", MODULE, "_child", str(root), str(i)]
        print(f"{i+1}/{len(schedule)} {folder}", flush=True)
        with folder.with_suffix(".log").open("xb") as log:
            with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as child:
                rc = child.wait()
        _save(folder.with_suffix(".process.json"), dict(pid=child.pid, returncode=rc))
    report = audit(root, build=build)
    _save(root/"comparison.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    batch = commands.add_parser("run")
    batch.add_argument("--jobs", choices=JOBS, nargs="+", default=list(JOBS))
    batch.add_argument("--seed", type=int, nargs="+", required=True)
    for name in ("kit-root", "arc-solver", "output"):
        batch.add_argument("--"+name, type=Path, required=True)
    batch.add_argument("--include-linear", action="store_true", help="Separate linear MPC timing reference")
    verify = commands.add_parser("verify")
    verify.add_argument("--input", type=Path, required=True)
    child = commands.add_parser("_child")
    child.add_argument("root", type=Path)
    child.add_argument("index", type=int)
    args = parser.parse_args(argv)
    if args.mode == "_child":
        return _child(args.root, args.index)
    if args.mode == "run":
        report = run(args)
    else:
        report = audit(args.input)
        previous = _read(args.input/"comparison.json")
        _require(report == previous, "Audit differs from comparison.json")
    print(json.dumps({k: report[k] for k in ("complete", "verified_pairs", "issues", "matched_arc")},
                     allow_nan=False, indent=2))
    if not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
