"""Interleave X650 control paths on one measured input stream. Compare outputs only within ARC."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from .arc_nmpc import open_solver
from .control_replay import unpack, validate_trace
from .flight import DEFAULT_FORCE_LIMIT_N, DEFAULT_SLEW_REFERENCE, DT, HZ, make_control
from .model import X650Model
from .mpc import LoadCompensation
from .timing import StepTiming

PATHS = ("native", "fast")
FOUR_PATHS = ("linear", "python", "native", "fast")
FIELDS = ("control", "mpc_wrench", "solve", "allocation", "other")
OUTPUTS = dict(thrust_n=4, tilt_rad=4, arm_rad=3, finger_m=1,
               raw_force_n=3, raw_torque_nm=3, corrected_force_n=3, corrected_torque_nm=3,
               allocated_force_n=3, allocated_torque_nm=3, bias_fz_n=1, bias_moment_nm=2)


class _Sink:
    def step(self, command, arm, finger):
        self.command = command, arm, finger


def _stats(values):
    v = np.asarray(values, float)*1.e-6
    p50, p95, p99 = np.percentile(v, [50., 95., 99.])
    return dict(mean_ms=float(v.mean()), p50_ms=float(p50), p95_ms=float(p95), p99_ms=float(p99),
                over_period=int(np.sum(v > 1000./HZ)))


def _summarize(samples, paths):
    return {name: {field: _stats(samples[..., k, f]) for f, field in enumerate(FIELDS)
                   if not (name == "linear" and field == "solve")}
            for k, name in enumerate(paths)}


def compare(data, directory, *, repeats=3, force_limit=DEFAULT_FORCE_LIMIT_N,
            slew_reference=DEFAULT_SLEW_REFERENCE, four_way=False):
    """One solver per backend and repetition. Only exclude the initial hover from timings."""
    data = np.asarray(data, float)
    if (data.ndim != 2 or data.shape[1] != 38 or len(data) <= HZ or not np.isfinite(data).all()
            or type(repeats) is not int or repeats < 1):
        raise ValueError("Expected 38-column controller inputs, settling and positive repetitions")
    model = X650Model("tilt")
    paths = FOUR_PATHS if four_way else PATHS
    timings = np.empty((repeats, len(data), len(paths), len(FIELDS)), np.int64)
    outputs = {name: np.empty((len(data), sum(OUTPUTS.values()))) for name in paths if name != "linear"}
    maxima = {pair: np.zeros(sum(OUTPUTS.values())) for pair in combinations(outputs, 2)}
    bitwise = dict.fromkeys(maxima, True)
    timer = StepTiming()
    for run in range(repeats):
        controls = []
        for name in paths:
            solver = None if name == "linear" else open_solver(directory, native=name != "python")
            controls.append(make_control(_Sink(), model, LoadCompensation(DT, force_limit=force_limit),
                            slew_reference=slew_reference, arc_solver=solver, fast_control=name == "fast"))
        for tick, row in enumerate(data):
            args = unpack(row)
            for offset in range(len(paths)):
                k = (run+tick+offset) % len(paths)
                ctl = controls[k]
                timer.reset()
                ctl.step(*args, timer=timer)
                ns = timer.elapsed
                total, mpc, alloc = ns["control"], ns["mpc_wrench"], ns["allocation"]
                if not (0 < mpc and 0 < alloc <= total-mpc):
                    raise RuntimeError("Inconsistent timing")
                solve = 0
                if ctl.nonlinear:
                    index, status, solve = ctl.controller.samples[-1]
                    if index != tick or status or not 0 < solve <= mpc:
                        raise RuntimeError("Missing solve or inconsistent timing")
                timings[run, tick, k] = total, mpc, solve, alloc, total-mpc-alloc
                cmd, arm, finger = ctl.plant.command
                action = np.concatenate((cmd.thrust, cmd.tilt, arm, [finger]))
                if ctl.nonlinear:
                    outputs[paths[k]][tick] = np.concatenate((action, ctl.controller.actuation[-1],
                                                              ctl.compensation.bias))
                elif not np.isfinite(action).all():
                    raise ValueError("Non-finite linear control output")
        if not all(np.isfinite(rows).all() for rows in outputs.values()):
            raise ValueError("Non-finite nonlinear control output")
        for pair in maxima:
            left, right = (outputs[name] for name in pair)
            bitwise[pair] &= np.array_equal(left.view(np.uint64), right.view(np.uint64))
            maxima[pair] = np.maximum(maxima[pair], np.abs(left-right).max(axis=0))
            if maxima[pair].max() > 1.e-7:  # Same numerical guard as control_replay.compare.
                raise RuntimeError(f"{pair} controller outputs diverged by {maxima[pair].max()}")

    breaks = np.cumsum(list(OUTPUTS.values()))[:-1]
    def errors(delta):
        return {name: float(d.max()) for name, d in zip(OUTPUTS, np.split(delta, breaks))}

    pairs = {"_vs_".join(pair): dict(bitwise_equal=bool(bitwise[pair]), max_abs_delta=errors(delta))
             for pair, delta in maxima.items()}
    measured = timings[:, HZ:]
    return dict(repeats=repeats, hz=HZ, samples_per_run=len(data)-HZ, warmup_ticks=HZ,
                backend_order=list(paths), equivalence_scope=list(outputs), arc_pairs=pairs,
                linear_role="timing_only_different_model" if four_way else None,
                compared_ticks_per_backend=len(data)*repeats, bitwise_equal=all(bitwise.values()),
                max_abs_delta=errors(np.max(list(maxima.values()), axis=0)),
                timings=_summarize(measured, paths), runs=[_summarize(run, paths) for run in measured]), timings


def main():
    from .check_l1 import check_episode

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--arc-solver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--four-way", action="store_true",
                        help="Also time linear MPC and ARC Python. Check equivalence only among ARC paths.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    meta = check_episode(args.episode)
    info = json.loads((args.episode / "result.json").read_text())
    log = args.episode / "control_inputs.npz"
    with np.load(log, allow_pickle=False) as trace:
        data = trace["data"]
    validate_trace(args.episode, data, info["ticks"])
    result, timings = compare(data, args.arc_solver, repeats=args.repeats, four_way=args.four_way,
                              force_limit=meta["compensation_limit_n"],
                              slew_reference=meta["finger_slew_from"] == "reference")
    result.update(input_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
                  job=meta["job"], seed=meta["seed"], source=str(args.episode),
                  python=platform.python_version(), platform=platform.platform(),
                  numpy=np.__version__, scipy=scipy.__version__)
    args.output.mkdir(parents=True, exist_ok=False)
    run, tick = np.indices(timings.shape[:2])
    paths = result["backend_order"]
    label = "first_backend_index" if args.four_way else "fast_first"
    fields = [(k, f) for k, path in enumerate(paths) for f, key in enumerate(FIELDS)
              if not (path == "linear" and key == "solve")]
    header = f"run,tick,{label}," + ",".join(f"{paths[k]}_{FIELDS[f]}_ns" for k, f in fields)
    rows = np.column_stack((run.ravel(), tick.ravel(), ((run+tick) % len(paths)).ravel(),
                            *(timings[:, :, k, f].ravel() for k, f in fields)))
    np.savetxt(args.output/"timings.csv", rows, fmt="%d", delimiter=",", header=header, comments="")
    payload = json.dumps(result, allow_nan=False, indent=2)
    (args.output/"comparison.json").write_text(payload+"\n")
    print(payload)


if __name__ == "__main__":
    main()
