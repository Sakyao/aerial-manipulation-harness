"""Compare the existing fast ARC control with an opt-in fixed-size vector experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np
import scipy

from . import arc_ocp, fast_replay as benchmark
from .arc_nmpc import open_solver
from .compact_control import CompactCompensation, CompactFlightControl
from .control_replay import unpack, validate_trace
from .flight import DEFAULT_FORCE_LIMIT_N, DEFAULT_SLEW_REFERENCE, DT, HZ, make_control
from .model import X650Model
from .mpc import LoadCompensation
from .timing import StepTiming


_FIELDS = (*benchmark.FIELDS, "outside_solve")
_PATHS = ("fast", "compact")


def _controller(name, model, directory, limit, slew):
    solver = None if name == "linear" else open_solver(directory, native=True)
    args = dict(slew_reference=slew, arc_solver=solver)
    if name == "compact":
        return CompactFlightControl(benchmark._Sink(), model, CompactCompensation(DT, force_limit=limit), **args)
    return make_control(benchmark._Sink(), model, LoadCompensation(DT, force_limit=limit),
                        fast_control=name == "fast", **args)


def _summary(times, paths):
    per_path = {name: {field: benchmark._stats(times[..., k, i])
                       for i, field in enumerate(_FIELDS)
                       if name != "linear" or field not in ("solve", "outside_solve")}
                for k, name in enumerate(paths)}
    fast, compact = times[..., 0, 0], times[..., 1, 0]
    delta = fast - compact
    per_path["paired"] = {
        "median_saving_us": float(np.median(delta)*1.e-3),
        "compact_faster_fraction": float(np.mean(delta > 0)),
        "p50_reduction": float(1.-np.median(compact)/np.median(fast)),
        "mean_reduction": float(1.-compact.mean()/fast.mean()),
    }
    return per_path


def compare(data, directory, *, repeats=5, force_limit=DEFAULT_FORCE_LIMIT_N,
            slew_reference=DEFAULT_SLEW_REFERENCE, include_linear=False):
    """Each tick consumes the same input. Each control path owns its controller and warm start."""
    data = np.asarray(data, float).view()
    if (data.ndim != 2 or data.shape[1] != 38 or len(data) <= HZ or not np.isfinite(data).all()
            or type(repeats) is not int or repeats < 1):
        raise ValueError("Expected 38 finite columns, a settling period and positive repetitions")
    data.flags.writeable = False
    paths = _PATHS + (("linear",) if include_linear else ())
    model, timer = X650Model("tilt"), StepTiming()
    timing = np.empty((repeats, len(data), len(paths), len(_FIELDS)), dtype=np.int64)
    outputs = np.empty((2, len(data), sum(benchmark.OUTPUTS.values())))
    for run in range(repeats):
        controls = [_controller(name, model, directory, force_limit, slew_reference) for name in paths]
        for tick, row in enumerate(data):
            args = unpack(row)
            for order in range(len(paths)):
                k = (run + tick + order) % len(paths)
                ctl = controls[k]
                timer.reset()
                ctl.step(*args, timer=timer)
                ns = timer.elapsed
                total, mpc, alloc = ns["control"], ns["mpc_wrench"], ns["allocation"]
                if not (0 < mpc and 0 < alloc <= total - mpc):
                    raise RuntimeError("Inconsistent control timing")
                cmd, arm, finger = ctl.plant.command
                solve = 0
                if paths[k] in _PATHS:
                    index, status, solve = ctl.controller.samples[-1]
                    if (index != tick or status or not 0 < solve <= mpc
                            or len(ctl.controller.actuation) != tick+1):
                        raise RuntimeError("Missing native RTI solve, inconsistent timing or missing allocation")
                    outputs[k, tick] = np.concatenate((cmd.thrust, cmd.tilt, arm, [finger],
                                                       ctl.controller.actuation[-1], ctl.compensation.bias))
                elif not np.isfinite(np.concatenate((cmd.thrust, cmd.tilt, arm, [finger]))).all():
                    raise RuntimeError("Non-finite linear controller output")
                timing[run, tick, k] = total, mpc, solve, alloc, total-mpc-alloc, total-solve
        if not np.isfinite(outputs).all():
            raise RuntimeError("Non-finite ARC output")
        a, b = outputs.view(np.uint64)
        if not np.array_equal(a, b):
            i, j = np.argwhere(a != b)[0]
            raise RuntimeError(f"ARC outputs differ in run {run}, tick {i}, column {j} "
                               f"(max absolute error {np.max(np.abs(outputs[0]-outputs[1])):.9g})")
    measured = timing[:, HZ:]
    report = dict(offline=True, repeats=repeats, backend_order=paths, hz=HZ, warmup_ticks=HZ,
                  samples_per_run=len(data)-HZ, compared_ticks_per_backend=len(data)*repeats,
                  outputs=benchmark.OUTPUTS, bitwise_equal=True, equivalence_scope=_PATHS,
                  max_abs_delta=dict.fromkeys(benchmark.OUTPUTS, 0.), solve_failures=0,
                  horizon_steps=arc_ocp.N, horizon_s=arc_ocp.TF, algorithm="SQP_RTI",
                  force_limit_n=force_limit, finger_slew_from="reference" if slew_reference else "measurement",
                  linear_role="timing_only_different_model" if include_linear else None,
                  timings=_summary(measured, paths), runs=[_summary(t, paths) for t in measured])
    return report, timing


def main(argv=None):
    from .check_l1 import check_episode

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--arc-solver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--include-linear", action="store_true", help="Time linear MPC separately")
    args = parser.parse_args(argv)
    if args.output.exists() or args.repeats < 1:
        parser.error("Choose a new output directory and a positive repeat count")
    meta = check_episode(args.episode)
    raw = json.loads((args.episode/"result.json").read_text())
    log = args.episode/"control_inputs.npz"
    with np.load(log, allow_pickle=False) as trace:
        data = trace["data"]
    validate_trace(args.episode, data, raw["ticks"])
    report, times = compare(data, args.arc_solver, repeats=args.repeats, include_linear=args.include_linear,
                            force_limit=meta["compensation_limit_n"],
                            slew_reference=meta["finger_slew_from"] == "reference")
    report.update(job=meta["job"], seed=meta["seed"], source=str(args.episode.resolve()),
                  input_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
                  platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, threads={k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")})
    payload = json.dumps(report, allow_nan=False, indent=2)
    args.output.mkdir(parents=True, exist_ok=False)
    run, tick = np.indices(times.shape[:2])
    paths = report["backend_order"]
    fields = [(k,f) for k,name in enumerate(paths) for f,label in enumerate(_FIELDS)
              if name != "linear" or label not in ("solve", "outside_solve")]
    header = "run,tick,first_backend_index," + ",".join(f"{paths[k]}_{_FIELDS[f]}_ns" for k,f in fields)
    values = np.column_stack((run.ravel(), tick.ravel(), ((run+tick) % len(paths)).ravel(),
                              *(times[:, :, k, f].ravel() for k,f in fields)))
    np.savetxt(args.output/"timings.csv", values, fmt="%d", delimiter=",", header=header, comments="")
    (args.output/"comparison.json").write_text(payload+"\n")
    print(payload)


if __name__ == "__main__":
    main()
