"""Matched L1 controller comparison. Replay both batches before pooling timings."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .check_l1 import _csv, check
from .delivery import ARM, HZ, TICKS
from .model import X650Model
from .timing import StepTiming


def _statistics(values):
    v = np.concatenate(values)
    return dict(samples=len(v), mean=float(v.mean()), p95=float(np.percentile(v, 95)),
                p99=float(np.percentile(v, 99)), maximum=float(v.max()))


def _summary(records, seeds):
    rows = list(records.values())
    result = dict(trials=len(rows), reobserved=sum(r["viewpoint_tick"] is not None for _, r in rows),
                  grasp=sum(r["stages"]["grasp"] for _, r in rows),
                  delivery=sum(r["success"] for _, r in rows))
    if all("nmpc" in row for _, row in rows):
        result.update(solves_including_settling=sum(r["nmpc"]["solves"] for _, r in rows),
                      solver_failures=sum(r["nmpc"]["failures"] for _, r in rows))
    if not seeds:
        return result
    offset = X650Model("tilt").fk(ARM)["gripper_tcp_link"][:3, 3]
    times, errors, closure, allocation, observe = {}, [], [], [], []
    max_speed = []
    for seed in seeds:
        path, row = records[seed]
        table = _csv(path / "timing.csv", ",".join(name + "_ns" for name in StepTiming.fields))
        axis, wrench, allocation_ns, control, plant, ros, tick = table.T
        if (np.any(table < 0) or np.any(tick <= 0) or np.any(axis > wrench)
                or np.any(wrench + allocation_ns > control) or np.any(control + plant > tick)
                or np.any(ros != 0)):
            raise ValueError(f"Invalid timings at {path}")
        for key in ("mpc_wrench", "control", "plant_step", "tick"):
            times.setdefault(key, []).append(table[:, StepTiming.fields.index(key)] * 1.e-6)
        if row["viewpoint_tick"] is not None:
            observe.append(times["tick"][-1][row["viewpoint_tick"]])
        if row["controller"] == "arc_nmpc":
            solve = _csv(path / "nmpc.csv", "tick,status,solve_ns", HZ+TICKS)[HZ:, 2]
            if np.any(solve > wrench):
                raise ValueError(f"Solver time inconsistent with control loop at {path}")
            times.setdefault("acados_solve", []).append(solve * 1.e-6)
            header = ",".join(f"{step}_{axis}" for step in ("raw", "corrected", "allocated")
                              for axis in ("fx", "fy", "fz", "mx", "my", "mz"))
            force = _csv(path / "allocation.csv", header, HZ+TICKS)[HZ:]
            allocation.append(np.linalg.norm(force[:, 6:9]-force[:, 12:15], axis=1))
        flight = np.loadtxt(path / "flight.csv", skiprows=1, delimiter=",")
        states = np.loadtxt(path / "states.csv", skiprows=1, delimiter=",")
        tcp_ref = flight[:, 16:19] + Rotation.from_euler("z", flight[:, 19:20]).apply(offset)
        error = np.linalg.norm(states[:, 8:11] - tcp_ref, axis=1)*1000.
        errors.append(error)
        max_speed.append(np.linalg.norm(np.diff(states[:, 8:11], axis=0), axis=1).max() * HZ)
        # Just before the first finger motion. Not the error relative to the object.
        closure.append(error[12*HZ])
    result["motion_ms"] = {key: _statistics(values) for key, values in times.items()}
    for key, values in times.items():
        result["motion_ms"][key]["over_period"] = int(np.sum(np.concatenate(values) > 1000./HZ))
    result["tcp_reference_rmse_mm"] = float(np.sqrt(np.mean(np.concatenate(errors)**2)))
    result["tcp_at_closure_mm"] = _statistics([np.array(closure)])
    result["max_measured_tcp_speed_m_s"] = float(max(max_speed))
    if observe:
        result["reobserve_tick_ms"] = _statistics([np.array(observe)])
    if allocation:
        result["allocator_force_residual_n"] = _statistics(allocation)
    return result


def _records(directory, seeds, controller):
    report = check(directory, seeds=seeds, video=True)
    if not report["verified"] or not report["episodes"]:
        raise ValueError(f"{directory}: {report['errors']}")
    records = {}
    for row in report["episodes"]:
        if row["controller"] != controller or "ros_reference_ticks" in row:
            raise ValueError(f"Expected direct {controller} trials in {directory}")
        path = directory / f"{row['job']}-{row['seed']}"
        records[row["seed"]] = (path if path.is_dir() else directory, row)
    return records


def compare(linear, arc, seeds):
    baseline = _records(Path(linear), seeds, "linear")
    treatment = _records(Path(arc), seeds, "arc_nmpc")
    timed = []
    for seed in seeds:
        p, before = baseline[seed]
        q, after = treatment[seed]
        if (before.get("observation_policy") != after.get("observation_policy")
                or before.get("carry_offset_m", 0.) != after.get("carry_offset_m", 0.)
                or any(before[k] != after[k] for k in ("job", "finger_slew_from", "compensation_limit_n",
                                                 "surface_profile", "viewpoint_mode")) or
                json.loads((p / "case.json").read_text()) != json.loads((q / "case.json").read_text())):
            raise ValueError(f"Unmatched work order or controller conditions for seed {seed}")
        results = [json.loads((path / "result.json").read_text()) for path in (p, q)]
        if results[0].get("device") != results[1].get("device"):
            raise ValueError(f"Physics device mismatch for seed {seed}")
        if all(r.get("ticks") == TICKS and r["video_frames"] == 0 for r in results):
            timed.append(seed)
    return dict(seeds=seeds, paired_unrecorded_full_motion_seeds=timed,
                linear=_summary(baseline, timed), arc_nmpc=_summary(treatment, timed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("linear", type=Path)
    parser.add_argument("arc", type=Path)
    parser.add_argument("--seed", nargs="+", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.linear, args.arc, args.seed), allow_nan=False, indent=2))
