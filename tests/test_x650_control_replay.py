"""Paired controller replay on short, synthetic 120 Hz logs, without a simulator."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import arc_native, arc_nmpc, control_replay as replay, flight
from ambench_harness.x650.delivery import ARM, tcp_pose
from ambench_harness.x650.flight import DT, HZ
from ambench_harness.x650.model import X650Model

BACKENDS = ("linear", "python", "python_shared_fk", "native")
FLIGHT = ("t,phase,base_x,base_y,base_z,qx,qy,qz,qw,j1,j2,j3,tilt0,tilt1,tilt2,tilt3,"
          "ref_x,ref_y,ref_z,ref_yaw,ref_grip,skid_z,thrust0,thrust1,thrust2,thrust3,fz,mx,my")
STATES = "t,x,y,z,qx,qy,qz,qw,tcp_x,tcp_y,tcp_z,tcp_qx,tcp_qy,tcp_qz,tcp_qw,left,right"


def _inputs(k):
    t = max(k, 0) * DT
    ref = np.array([.4 + .02*t, -.05, 1.3])
    v = np.array([.02, 0., 0.]) if k >= 0 else np.zeros(3)
    r = Rotation.from_euler("xyz", [.001*t, -.002*t, .1*t]).as_matrix()
    state = (ref - [0., .001*t, 0.], r, v*.95, np.array([.001, -.002, .1])*int(k >= 0),
             ARM + [.001*t, 0., 0.], np.array([.031 - .002*t, .031 - .003*t]),
             np.array([.01, -.01, .005, -.007])*t)
    return state, ref, .12*t, ARM, .031 - .005*t, v if k >= 0 else None


def _trace(n=6):
    return np.stack([replay.pack(*_inputs(k)) for k in range(-HZ, n)])


def test_pack_preserves_measured_states_and_targets_without_aliasing():
    state, goal, yaw, arm, grip, velocity = _inputs(5)
    row = replay.pack(state, goal, yaw, arm, grip, velocity)
    assert row.shape == (38,)
    np.testing.assert_array_equal(row[3:12], state[1].ravel())
    measured, *refs = replay.unpack(row)
    for got, expected in zip(measured + tuple(refs), state + (goal, yaw, arm, grip, velocity), strict=True):
        np.testing.assert_array_equal(got, expected)
    goal[:] = 0.
    state[0][:] = 0.
    assert row[0] != 0. and row[27] != 0.
    np.testing.assert_array_equal(replay.unpack(replay.pack(*_inputs(-1)))[-1], np.zeros(3))


@pytest.fixture
def episode(tmp_path):
    motion = tmp_path / "episode"
    motion.mkdir()
    robot = X650Model("tilt")
    data = _trace()
    poses, states = [], []
    for k in range(len(data)-HZ):
        state, pos, yaw, _, grip, _ = _inputs(k)
        quat = Rotation.from_matrix(state[1]).as_quat()
        poses.append(np.r_[k*DT, 0, state[0], quat, state[4], state[6], pos, yaw, grip, .95, np.zeros(7)])
        states.append(np.r_[k*DT, .6, .2, .9, 0., 0., 0., 1., tcp_pose(robot, state), state[5]])
    for name, header, rows in (("flight", FLIGHT, poses), ("states", STATES, states)):
        np.savetxt(motion/f"{name}.csv", rows, delimiter=",", header=header, comments="")
    np.savez_compressed(motion/"control_inputs.npz", data=data)
    info = dict(job="K1", seed=103, hz=HZ, ticks=len(poses), finger_slew_from="reference",
                compensation_limit_n=6.)
    (motion/"result.json").write_text(json.dumps(info))
    return motion, data


@pytest.mark.parametrize("column", [1, 3, 19, 22, 26, 29, 30, 32, 34])
def test_trace_rejects_changed_pose_fingers_and_references(episode, column):
    path, data = episode
    count = len(data) - HZ
    replay.validate_trace(path, data, count)
    data[HZ+1, column] += .01
    with pytest.raises(ValueError):
        replay.validate_trace(path, data, count)


@pytest.mark.parametrize("damage", ["missing_column", "no_motion", "nan", "one_dimensional"])
def test_invalid_inputs_fail_before_loading_acados(tmp_path, damage):
    data = _trace()
    data = {"missing_column": data[:, :-1], "no_motion": data[:HZ],
            "one_dimensional": data[0]}.get(damage, data)
    if damage == "nan":
        data[2, 18] = np.nan
    with pytest.raises(ValueError):
        replay.compare(data, tmp_path)
    with pytest.raises(ValueError):
        replay.validate_trace(tmp_path, data, 6)


@pytest.mark.parametrize("filename", ["flight.csv", "states.csv"])
@pytest.mark.parametrize("damage", ["width", "truncated", "clock", "nonfinite"])
def test_csv_integrity_is_checked_even_outside_shared_columns(episode, filename, damage):
    path, data = episode
    log = path / filename
    header = log.read_text().splitlines()[0]
    rows = np.loadtxt(log, delimiter=",", skiprows=1)
    if damage == "width":
        # Remove an unshared field, keeping the final two finger columns intact.
        rows = np.delete(rows, -3, axis=1)
    elif damage == "truncated":
        rows = rows[:-1, :]
    elif damage == "clock":
        rows[3, 0] = rows[2, 0]
    else:
        rows[4, -3] = np.inf
    np.savetxt(log, rows, header=header, delimiter=",", comments="")
    with pytest.raises(ValueError):
        replay.validate_trace(path, data, len(data)-HZ)


def _run(monkeypatch, path, out, solver, *, check=None):
    # These short traces have no scene or object trajectory. The separate
    # check_l1 suite tests the complete physical work order and its verdict.
    checked = []
    verifier = SimpleNamespace(check_episode=check or checked.append)
    monkeypatch.setitem(sys.modules, "ambench_harness.x650.check_l1", verifier)
    monkeypatch.setattr(sys, "argv", ["control_replay", str(path), "--arc-solver", str(solver),
                                     "--output", str(out)])
    replay.main()
    assert checked == [path]


@pytest.mark.parametrize(("key", "bad"), [("hz", 60), ("ticks", 1), ("finger_slew_from", "unknown")])
def test_incorrect_episode_metadata_blocks_replay(episode, monkeypatch, key, bad):
    path, _ = episode
    result = path / "result.json"
    info = json.loads(result.read_text())
    info[key] = bad
    result.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        _run(monkeypatch, path, path/"out", path/"unused")
    assert not (path/"out").exists()


def test_rejected_episode_cannot_publish_timings(episode, monkeypatch):
    path, _ = episode

    def reject(directory):
        assert directory == path
        raise ValueError("Invalid work order")

    with pytest.raises(ValueError, match="Invalid work order"):
        _run(monkeypatch, path, path/"out", path/"unused", check=reject)
    assert not (path/"out").exists()


@pytest.mark.parametrize("missing", ["flight.csv", "states.csv", "result.json", "control_inputs.npz"])
def test_missing_logs_prevent_publishing_results(episode, monkeypatch, missing):
    path, _ = episode
    (path/missing).rename(path/"unavailable")
    with pytest.raises((FileNotFoundError, ValueError)):
        _run(monkeypatch, path, path/"out", path/"unused")
    assert not (path/"out").exists()


def _mock_paths(monkeypatch, fault=None):
    """Deterministic durations make field swaps, warmup leaks and order bias visible."""
    calls = []
    monkeypatch.setattr(arc_nmpc, "open_solver", lambda directory, native=False: native)

    class Stub:
        def __init__(self, plant, model, compensation, *, slew_reference, arc_solver):
            self.plant = plant
            self.nonlinear = arc_solver is not None
            self.native = arc_solver
            self.controller = SimpleNamespace(samples=[], actuation=[])
            self.tick = 0

        def step(self, state, goal, yaw, arm, finger, velocity, *, timer):
            k = (3 if self.native else 2 if self.share_fk else 1) if self.nonlinear else 0
            calls.append(k)
            factor = 1000 if self.tick < HZ else 1
            self.tick += 1
            dt = (k+1)*100_000*factor
            timer.elapsed.update(control=dt*3, mpc_wrench=dt*2)
            raw = np.zeros(6)
            thrust = np.zeros(4)
            if k == 3:
                if fault == "timing":
                    timer.elapsed["mpc_wrench"] = 0
                if fault == "raw":
                    raw[4] = .001
                if fault == "motor":
                    thrust[0] = .01
                if fault == "nonfinite":
                    thrust[3] = np.nan
            self.controller.samples.append((self.tick-1, 0, dt))
            self.controller.actuation.append(raw)
            self.plant.step(SimpleNamespace(thrust=thrust, tilt=np.zeros(4)), arm, finger)
    monkeypatch.setattr(flight, "FlightControl", Stub)
    return calls


def test_cli_keeps_every_tick_but_excludes_warmup_from_statistics(episode, monkeypatch):
    path, data = episode
    calls = _mock_paths(monkeypatch)
    out = path/"out"
    _run(monkeypatch, path, out, path/"unused")
    assert calls == [(i+j) % 4 for i in range(len(data)) for j in range(4)]
    report = json.loads((out/"comparison.json").read_text())
    assert (report["samples"], report["warmup_ticks"]) == (len(data)-HZ, HZ)
    assert (report["job"], report["seed"]) == ("K1", 103)
    assert tuple(report["backend_order"]) == BACKENDS
    rows = np.genfromtxt(out/"timings.csv", names=True, delimiter=",", dtype=np.int64)
    assert rows.shape == (len(data),)
    assert rows.dtype.names == tuple(f"{name}_{kind}_ns" for name in BACKENDS
                                     for kind in ("control", "mpc", "solve"))
    for k, name in enumerate(BACKENDS):
        metrics = report["timings"][name]
        assert metrics["control_over_period"] == 0
        for kind, scale in (("control", 3), ("mpc", 2), ("solve", int(k > 0))):
            col = rows[f"{name}_{kind}_ns"]
            np.testing.assert_array_equal(col[:HZ], scale*(k+1)*100_000_000)
            np.testing.assert_array_equal(col[HZ:], scale*(k+1)*100_000)
            if scale:
                assert metrics[kind]["mean_ms"] == pytest.approx(.1*(k+1)*scale)
        if k:
            assert metrics["outside_solve"]["p99_ms"] == pytest.approx(.2*(k+1))
        else:
            assert "solve" not in metrics


@pytest.mark.parametrize(("fault", "error"), [("timing", ValueError), ("raw", RuntimeError),
                                               ("motor", RuntimeError), ("nonfinite", ValueError)])
def test_inconsistent_timings_or_commands_cannot_be_averaged(monkeypatch, fault, error):
    _mock_paths(monkeypatch, fault)
    with pytest.raises(error):
        replay.compare(_trace(1), None)


def test_compiled_short_replay_all_backends():
    path = os.environ.get("X650_ARC_BUILD")
    if not path or not (Path(path)/arc_native._LIB).is_file():
        pytest.skip("Requires X650_ARC_BUILD with the compiled native adapter")
    data = _trace()
    report, ns = replay.compare(data, path)
    assert tuple(report["backend_order"]) == BACKENDS
    assert ns.shape == (len(data), 4, 3)
    assert (ns[:, :, 0] >= ns[:, :, 1]).all() and (ns[:, :, 1] >= ns[:, :, 2]).all()
    assert (ns[:, 0, 2] == 0).all() and (ns[:, 1:, 2] > 0).all()
    for k, label in enumerate(BACKENDS):
        summary = report["timings"][label]
        assert summary["control"]["mean_ms"] == pytest.approx(ns[HZ:, k, 0].mean()*1.e-6)
        assert summary["mpc"]["p95_ms"] == pytest.approx(np.percentile(ns[HZ:, k, 1], 95)*1.e-6)
    for field in ("max_motor_thrust_delta_n", "max_tilt_and_arm_delta_rad", "max_finger_delta_m",
                  "max_raw_force_delta_n", "max_raw_torque_delta_nm"):
        assert report[field] < 1.e-7
