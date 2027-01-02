"""The optional native backend must preserve the controller and all actuator guards."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import allocation, fast_control as fast, fast_replay as replay
from ambench_harness.x650.control_replay import pack, unpack
from ambench_harness.x650.flight import DT, HZ, FlightControl, make_control
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.mpc import LoadCompensation


def stream():
    rows = []
    for t in np.arange(HZ+32)/HZ:
        p = np.array([.03*t, -.25, 1.2])
        r = Rotation.from_euler("xyz", [.01*t, .02, 1.68*t]).as_matrix()
        arm = np.array([-.75, .6+t/8, -.95])
        state = (p, r, [.03, -.01*t, 0.], [.01*t, .05, .04], arm, [.023, .022],
                 np.array([.02, -.01, -.03, .01])*t)
        rows.append(pack(state, p+[.01, -.01, .02], 1.68*t-.02, arm+.08, .01,
                         np.array([.04, 0., .01])))
    return np.array(rows)


def test_batched_pose_and_inertial_values_and_rotor_fallback():
    model = X650Model("tilt")
    batched = fast._BatchedFrames(model)
    rng = np.random.default_rng(123)
    for _ in range(32):
        args = (rng.uniform(-1., 1., 3), rng.uniform(0., .031), rng.uniform(-.7, .7, 4))
        expected, actual = model.fk(*args), batched.fk(*args)
        assert actual.keys() == expected.keys()
        for key in actual:
            np.testing.assert_array_equal(actual[key], expected[key])
        for a, b in zip(batched.inertia_from_frames(actual), model.inertia_from_frames(expected)):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(batched.fk(rotor=np.ones(4))["rotor_0"],
                                  model.fk(rotor=np.ones(4))["rotor_0"])
    with pytest.raises(ValueError):
        batched.fk(grip=np.nan)
    with pytest.raises(ValueError):
        batched.fk(tilt=np.ones(3))


def test_bounded_rotors_and_tilt_saturation_match(monkeypatch):
    model = X650Model("tilt")
    reference, optimized = allocation.Allocator(model, DT), fast._TiltAllocator(model, DT)
    original = allocation.lsq_linear
    calls = []

    def bounded(*args, **kwargs):
        calls.append(kwargs["method"])
        return original(*args, **kwargs)

    monkeypatch.setattr(allocation, "lsq_linear", bounded)
    rng = np.random.default_rng(718)
    for i in range(40):
        w = rng.uniform([-4., -1., 35., -.2, -.2, -.05], [4., 2., 48., .2, .2, .05])
        if i % 4 == 0:
            w[2] = 180. if i % 8 else -20.
        com, tilt = rng.uniform(-.04, .04, 3), rng.uniform(-.786, .786, 4)
        a, b = reference.allocate(w, com, tilt), optimized.allocate(w, com, tilt)
        for attr in ("thrust", "tilt", "achieved"):
            np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))
        assert np.max(abs(b.tilt)) <= optimized.limit
        assert np.all((0. <= b.thrust) & (b.thrust <= allocation.MAX_THRUST))
    assert len(calls) >= 20 and set(calls) == {"bvls"}
    with pytest.raises(ValueError):
        optimized.allocate(np.full(6, np.nan), com, tilt)


class _Solver:
    def reset(self):
        self.inputs = []

    def solve_native(self, *args):
        self.inputs.append(np.concatenate([np.asarray(a).ravel() for a in args]))
        return 0, 1, np.array([.2, -.1, 47., .05, .09, 0.])


def test_solver_inputs_and_warmup_compared(monkeypatch):
    solvers = []

    def load(path, *, native):
        assert native
        solvers.append(_Solver())
        return solvers[-1]

    monkeypatch.setattr(replay, "open_solver", load)
    report, ns = replay.compare(stream(), None, repeats=2)
    assert report["bitwise_equal"] and not any(report["max_abs_delta"].values())
    assert report["samples_per_run"] == 32 and report["compared_ticks_per_backend"] == (32+HZ)*2
    assert ns.shape == (2, HZ+32, 2, len(replay.FIELDS))
    for pair in (solvers[:2], solvers[2:]):
        np.testing.assert_array_equal(pair[0].inputs, pair[1].inputs)
    assert report["timings"]["native"]["control"]["p95_ms"] == pytest.approx(
        np.percentile(ns[:, HZ:, 0, 0], 95)*1.e-6)
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError):
        replay.compare(stream()[:HZ], None)


@pytest.mark.parametrize("cls", [FlightControl, fast.FastFlightControl])
def test_rotation_and_solver_failures_cannot_advance_plant(cls):
    model = X650Model("tilt")
    sink, solver = replay._Sink(), _Solver()
    ctl = cls(sink, model, LoadCompensation(DT), arc_solver=solver)
    row = stream()[0]
    bad = row.copy()
    bad[3:6] *= -1.
    with pytest.raises(ValueError):
        ctl.step(*unpack(bad))
    assert not solver.inputs and not hasattr(sink, "command")
    solver.solve_native = lambda *args: (4, 1, np.zeros(6))
    with pytest.raises(RuntimeError, match="acados status 4"):
        ctl.step(*unpack(row))
    assert not hasattr(sink, "command")


def test_no_silent_mode_change():
    with pytest.raises(ValueError):
        fast.FastFlightControl(replay._Sink(), X650Model("tilt"))
    with pytest.raises(ValueError):
        fast.FastFlightControl(replay._Sink(), X650Model("quad"), arc_solver=_Solver())


def test_factory_preserves_default_and_requires_explicit_native_solver():
    model = X650Model("tilt")
    assert type(make_control(None, model)) is FlightControl
    assert type(make_control(None, model, arc_solver=_Solver())) is FlightControl
    assert isinstance(make_control(None, model, arc_solver=_Solver(), fast_control=True), fast.FastFlightControl)
    for solver in (None, object(), SimpleNamespace(solve_native=None)):
        with pytest.raises(ValueError, match="native"):
            make_control(None, model, arc_solver=solver, fast_control=True)


@pytest.mark.parametrize("entry", ["flight", "l1", "batch"])
def test_fast_cli_rejects_missing_native_before_creating_files(entry, tmp_path, monkeypatch, capsys):
    from ambench_harness.x650 import flight, l1
    from scripts.diagnostics import x650_l1_calibration
    dest = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", [entry, "--output", str(dest), "--arc-solver", "unused", "--fast-control"])
    with pytest.raises(SystemExit, match="2"):
        {"flight": flight, "l1": l1, "batch": x650_l1_calibration}[entry].main()
    assert "--fast-control requires --arc-native" in capsys.readouterr().err
    assert not dest.exists()


def test_fast_l1_records_flag_and_propagates_to_orchard_children(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path
    from ambench_harness.x650 import l1

    def episode(plant, model, case, home, out, video, control, *args):
        assert isinstance(control, fast.FastFlightControl)
        control.step(*unpack(stream()[0]))
        return dict(success=False)

    monkeypatch.setattr(l1, "_episode", episode)
    report = l1.run(replay._Sink(), X650Model("tilt"), {"job": "I1"}, None, tmp_path, False,
                    fast_control=True, arc_solver=_Solver())
    assert report["fast_control"] and report["nmpc"]["interface"] == "native"
    calls = []

    def child(cmd, check):
        calls.append(cmd)
        dest = Path(cmd[cmd.index("--output")+1])
        dest.mkdir()
        (dest / "result.json").write_text("{}")

    monkeypatch.setattr(subprocess, "run", child)
    args = SimpleNamespace(kit_root=tmp_path, seed=[1, 2], device="cpu", observation_policy="feedback",
                           compensation_limit_n=6, video=False, video_first=False, arc_solver=tmp_path,
                           arc_native=True, fast_control=True, slew_reference=True)
    l1.orchard_batch(tmp_path, args)
    assert len(calls) == 2
    assert all({"--arc-native", "--fast-control", "feedback"} <= set(cmd) for cmd in calls)


@pytest.mark.skipif(not os.getenv("X650_ARC_BUILD"), reason="Requires the precompiled native RTI adapter")
def test_compiled_native_interleaved_replay():
    report, _ = replay.compare(stream(), os.environ["X650_ARC_BUILD"], repeats=1)
    assert max(report["max_abs_delta"].values()) <= 1.e-7


@pytest.mark.skipif(not os.getenv("X650_ARC_BUILD"), reason="Requires the precompiled native RTI adapter")
def test_four_way_replay_only_compares_equivalent_nonlinear_paths():
    report, timing = replay.compare(stream(), os.environ["X650_ARC_BUILD"], repeats=1, four_way=True)
    assert timing.shape == (1, HZ+32, 4, len(replay.FIELDS))
    assert report["backend_order"] == ["linear", "python", "native", "fast"]
    assert report["equivalence_scope"] == ["python", "native", "fast"]
    assert set(report["arc_pairs"]) == {"python_vs_native", "python_vs_fast", "native_vs_fast"}
    assert report["linear_role"] == "timing_only_different_model"
    assert "solve" not in report["timings"]["linear"]
    assert all(max(pair["max_abs_delta"].values()) <= 1.e-7 for pair in report["arc_pairs"].values())
