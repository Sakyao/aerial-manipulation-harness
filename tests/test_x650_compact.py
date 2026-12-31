"""Numerical and timing guards for the separate compact ARC experiment."""
import json
import os

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import compact_control as small, compact_replay as trial
from ambench_harness.x650.compact_replay import benchmark
from ambench_harness.x650.control_replay import pack, unpack
from ambench_harness.x650.fast_control import FastFlightControl
from ambench_harness.x650.flight import DT, HZ
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.mpc import LoadCompensation


def _stream():
    rows = []
    for t in np.arange(HZ+24)/HZ:
        p = np.array([.02*t, -.1, 1.08])
        r = Rotation.from_euler("xyz", [.01*t, .02, .12*t]).as_matrix()
        arm = np.array([-.42, .45+t/8, -.04])
        state = (p, r, [.02, .03*t, 0.], [0., .025*t, .12], arm, [.02, .019],
                 np.array([.04, -.01, -.02, .01])*t)
        rows.append(pack(state, p+.01, 0. if t < .5 else .12*t-.02, arm+.08, .01,
                         np.array([.03, .02, .04])))
    return np.array(rows)


def _bits(a, b):
    np.testing.assert_array_equal(np.asarray(a).view(np.uint64), np.asarray(b).view(np.uint64))


class _Solver:
    def reset(self):
        self.inputs = []
        self.action = np.array([.12, -.12, 43., .02, .03, 0.])

    def solve_native(self, *args):
        self.inputs.append(np.concatenate([np.asarray(a).ravel() for a in args]))
        return 0, 1, self.action.copy()


def _pair():
    model = X650Model("tilt")
    return [cls(benchmark._Sink(), model, compensation(DT, force_limit=6.), arc_solver=_Solver())
            for cls, compensation in [(FastFlightControl, LoadCompensation),
                                      (small.CompactFlightControl, small.CompactCompensation)]]


def test_measured_rotations_saturated_thrust_limits_and_bias_match_without_timer():
    a, b = _pair()
    a.trace_inputs, b.trace_inputs = [], []
    for i,row in enumerate(_stream()):
        commands = []
        for ctl in (a,b):
            ctl.controller.solver.action[2] = 185. if i%13 == 0 else 43.
            if i < 2:
                ctl.step(*unpack(row)[:-1])
            else:
                ctl.step(*unpack(row))
            cmd, arm, finger = ctl.plant.command
            commands.append(np.concatenate((cmd.thrust, cmd.tilt, arm, [finger],
                                             ctl.controller.actuation[-1], ctl.compensation.bias)))
        _bits(*commands)
        assert len(commands[0]) == 33
    _bits(a.controller.solver.inputs, b.controller.solver.inputs)
    _bits(a.trace_inputs, b.trace_inputs)
    assert len(b.trace_inputs) == len(b.controller.samples) == HZ+24


def test_heading_cache_preserves_negative_zero_and_cross_signs():
    _, ctl = _pair()
    for yaw in (0., 0., -0., -0., .1, np.float64(.1), .4, np.float32(.3)):
        _bits(ctl._heading(yaw), Rotation.from_euler("z", yaw).as_matrix())
    for a in (np.array([1., -0., 2.]), np.array([1., -0., 2.], np.float32), [2., 4., -0.]):
        b = np.array([1., 0., -3.])
        _bits(small._cross(a, b), np.cross(a, b))


@pytest.mark.parametrize("index,value,valid", [
    (3, -1., False), (3, 1.+9.e-6, True), (3, 1.+11.e-6, False),
    (4, 1.e-5, True), (4, np.nextafter(1.e-5, 1.), False),
    (4, np.nan, False), (15, np.inf, False), (18, np.nan, False), (23, np.inf, False),
    (35, np.nan, False),
])
def test_same_orthogonality_threshold_determinant_and_finite_guards(index, value, valid):
    row = _stream()[0]
    row[3:12] = np.eye(3).ravel()
    row[index] = value
    a, b = _pair()
    for ctl in (a, b):
        if valid:
            ctl.step(*unpack(row))
        else:
            with np.errstate(invalid="ignore"), pytest.raises(ValueError):
                ctl.step(*unpack(row))
            assert not ctl.controller.solver.inputs and not hasattr(ctl.plant, "command")
    _bits(a.controller.solver.inputs, b.controller.solver.inputs)


@pytest.mark.parametrize("status,message", [(6,"acados status 6"), (0,"Invalid native")])
def test_invalid_solver_data_never_falls_back_or_advances_plant(status, message):
    _, ctl = _pair()
    ctl.controller.solver.solve_native = lambda *args: (status, 1, np.full(6,np.nan))
    with pytest.raises(RuntimeError, match=message):
        ctl.step(*unpack(_stream()[0]))
    assert not hasattr(ctl.plant,"command") and ctl.controller.samples == [(0,status,1)]


def test_interleaved_timing_excludes_hover_but_checks_all_33_components(monkeypatch):
    instances = []

    def load(directory, *, native):
        assert native
        instances.append(_Solver())
        return instances[-1]

    monkeypatch.setattr(trial, "open_solver", load)
    rows = _stream()
    summary, timers = trial.compare(rows, None, repeats=2, include_linear=True)
    assert len(instances) == 4 and rows.flags.writeable
    for i in (0,2):
        _bits(instances[i].inputs, instances[i+1].inputs)
    assert summary["bitwise_equal"] and summary["solve_failures"] == 0
    assert sum(summary["outputs"].values()) == 33 and not any(summary["max_abs_delta"].values())
    assert summary["compared_ticks_per_backend"] == (HZ+24)*2 and summary["samples_per_run"] == 24
    assert summary["equivalence_scope"] == ("fast","compact")
    assert "solve" not in summary["timings"]["linear"]
    assert timers.shape == (2,HZ+24,3,6)
    np.testing.assert_array_equal(timers[:,:,:2,5], timers[:,:,:2,0]-timers[:,:,:2,2])
    assert summary["timings"]["compact"]["control"]["mean_ms"] == pytest.approx(
        np.mean(timers[:,HZ:,1,0])*1.e-6)
    json.dumps(summary,allow_nan=False)
    with pytest.raises(ValueError):
        trial.compare(rows[:HZ],None)


def test_one_signed_zero_in_initial_hover_prevents_equivalence(monkeypatch):
    monkeypatch.setattr(trial, "open_solver", lambda *args, **kw: _Solver())
    original = small.CompactFlightControl.step

    def perturb(self, *args, **kw):
        result = original(self,*args,**kw)
        if len(self.controller.samples) == 1:
            self.controller.actuation[-1][5] = -0.
        return result

    monkeypatch.setattr(small.CompactFlightControl,"step",perturb)
    with pytest.raises(RuntimeError, match="tick 0, column 17"):
        trial.compare(_stream(),None,repeats=1)


@pytest.mark.skipif(not os.getenv("X650_ARC_BUILD"), reason="Requires local native ARC and acados")
def test_real_native_solver_stream():
    result,_ = trial.compare(_stream(), os.environ["X650_ARC_BUILD"], repeats=1)
    assert result["bitwise_equal"] and result["algorithm"] == "SQP_RTI"
    assert result["horizon_steps"] == 32 and result["horizon_s"] == .64
