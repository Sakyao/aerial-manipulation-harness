"""Replay the identical measured X650 state and command stream through each controller."""
import numpy as np

from .flight import DEFAULT_FORCE_LIMIT_N, DEFAULT_SLEW_REFERENCE


def pack(state, target, yaw, arm, finger, velocity):
    p, r, v, omega, joints, fingers, tilt = state
    return np.concatenate((p, r.ravel(), v, omega, joints, fingers, tilt, target, [yaw], arm,
                           [finger], np.zeros(3) if velocity is None else velocity))


def unpack(row):
    state = (row[:3], row[3:12].reshape(3, 3), row[12:15], row[15:18], row[18:21], row[21:23], row[23:27])
    return state, row[27:30], row[30], row[31:34], row[34], row[35:38]


def _stats(ns):
    ms = np.asarray(ns)*1.e-6
    return dict(mean_ms=float(ms.mean()), median_ms=float(np.median(ms)),
                p95_ms=float(np.percentile(ms, 95)), p99_ms=float(np.percentile(ms, 99)))


def compare(data, directory, *, force_limit=DEFAULT_FORCE_LIMIT_N, slew_reference=DEFAULT_SLEW_REFERENCE):
    """Measure controller CPU paths in rotating order. No physics or object feedback."""
    from .arc_nmpc import open_solver
    from .flight import FlightControl, DT, HZ
    from .model import X650Model
    from .mpc import LoadCompensation
    from .timing import StepTiming

    if data.ndim != 2 or data.shape[1] != 38 or len(data) <= HZ or not np.isfinite(data).all():
        raise ValueError("Expected one second of settling then measured 38-column controller inputs")
    model = X650Model("tilt")

    class Sink:
        def step(self, cmd, arm, finger):
            self.command = cmd, arm, finger

    names = ("linear", "python", "python_shared_fk", "native")
    controllers = []
    for name in names:
        solver = None if name == "linear" else open_solver(directory, native=name == "native")
        ctl = FlightControl(Sink(), model, LoadCompensation(DT, force_limit=force_limit),
                            slew_reference=slew_reference, arc_solver=solver)
        # Isolate savings from sharing forward kinematics and from the C adapter.
        ctl.share_fk = name in ("python_shared_fk", "native")
        controllers.append(ctl)

    timer = StepTiming()
    durations = np.zeros((len(data), len(names), 3), dtype=np.int64)
    # Compare all rotor and joint commands, not just the first force.
    commands = np.empty((len(data), len(names), 12))
    for index, row in enumerate(data):
        args = unpack(row)
        for j in range(len(names)):
            k = (index + j) % len(names)
            ctl = controllers[k]
            timer.reset()
            ctl.step(*args, timer=timer)
            solve = ctl.controller.samples[-1][2] if ctl.nonlinear else 0
            durations[index, k] = timer.elapsed["control"], timer.elapsed["mpc_wrench"], solve
            cmd, arm, finger = ctl.plant.command
            commands[index, k] = np.r_[cmd.thrust, cmd.tilt, arm, finger]
    if not np.isfinite(commands).all():
        raise ValueError("Controller replay generated non-finite commands")
    diff = np.abs(commands[:, 2:] - commands[:, 1:2])
    if diff.max() > 1.e-7:
        raise RuntimeError(f"Nonlinear controller outputs diverged, maximum difference {diff.max()}")
    timings = {}
    raw = []
    for k, name in enumerate(names):
        total, wrench, solve = durations[HZ:, k].T
        if np.any(total < wrench) or np.any(wrench < solve) or (k and np.any(solve <= 0)):
            raise ValueError("Inconsistent solve timing")
        timings[name] = dict(control=_stats(total), mpc=_stats(wrench),
                             control_over_period=int(np.sum(total > 1.e9/HZ)))
        if k:
            timings[name].update(solve=_stats(solve), outside_solve=_stats(total-solve))
            raw.append(np.asarray(controllers[k].controller.actuation)[:, :6])
    deviation = np.max(np.abs(np.stack(raw[1:]) - raw[0]), axis=(0, 1))
    if np.max(deviation) > 1.e-7:
        raise RuntimeError("Raw NMPC requests do not match")
    return dict(backend_order=names, samples=len(data)-HZ, warmup_ticks=HZ,
                max_motor_thrust_delta_n=float(diff[:, :, :4].max()),
                max_tilt_and_arm_delta_rad=float(diff[:, :, 4:11].max()),
                max_finger_delta_m=float(diff[:, :, 11].max()),
                max_raw_force_delta_n=float(deviation[:3].max()),
                max_raw_torque_delta_nm=float(deviation[3:].max()), timings=timings), durations


def main():
    from pathlib import Path
    import argparse
    import json
    from .flight import HZ
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--arc-solver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    info = json.loads((args.episode / "result.json").read_text())
    with np.load(args.episode / "control_inputs.npz", allow_pickle=False) as trace:
        data = trace["data"]
    if info["hz"] != HZ or len(data) != info["ticks"] + HZ:
        raise ValueError("Missing or mismatched control inputs")
    if info["finger_slew_from"] not in ("reference", "measurement"):
        raise ValueError("Unknown finger rate limiter")
    from .check_l1 import check_episode
    check_episode(args.episode)
    validate_trace(args.episode, data, info["ticks"])
    report, durations = compare(data, args.arc_solver, force_limit=info["compensation_limit_n"],
                                slew_reference=info["finger_slew_from"] == "reference")
    report.update(job=info["job"], seed=info["seed"], source=str(args.episode))
    args.output.mkdir(parents=True, exist_ok=False)
    columns = [f"{name}_{key}_ns" for name in report["backend_order"] for key in ("control", "mpc", "solve")]
    np.savetxt(args.output/"timings.csv", durations.reshape(len(data), -1), fmt="%d",
               delimiter=",", header=",".join(columns), comments="")
    result = json.dumps(report, allow_nan=False, indent=2)
    (args.output/"comparison.json").write_text(result+"\n")
    print(result)


def validate_trace(path, data, count):
    """Cross-check recorded states and references against the physical log."""
    from scipy.spatial.transform import Rotation
    from .flight import HZ
    from .delivery import ARM
    if data.shape != (HZ+count, 38) or not np.isfinite(data).all():
        raise ValueError("Incomplete controller trace")
    flight = np.loadtxt(path/"flight.csv", delimiter=",", skiprows=1, ndmin=2)
    states = np.loadtxt(path/"states.csv", delimiter=",", skiprows=1, ndmin=2)
    for table, width in ((flight, 29), (states, 17)):
        if (table.shape != (count, width) or not np.isfinite(table).all()
                or not np.allclose(table[:, 0], np.arange(count) / HZ, atol=1.e-9, rtol=0.)):
            raise ValueError("Invalid control log shape, sample or timestamp")
    x = data[HZ:]
    pairs = ((x[:, :3], flight[:, 2:5]), (x[:, 3:12], Rotation.from_quat(flight[:, 5:9]).as_matrix().reshape(-1, 9)),
             (x[:, 18:21], flight[:, 9:12]), (x[:, 21:23], states[:, -2:]), (x[:, 23:27], flight[:, 12:16]),
             (x[:, 27:31], flight[:, 16:20]), (x[:, 31:34], np.tile(ARM, (count, 1))), (x[:, 34], flight[:, 20]))
    for actual, expected in pairs:
        if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1.e-6, rtol=0.):
            raise ValueError("Mismatched controller trace and episode")


if __name__ == "__main__":
    main()
