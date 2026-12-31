"""Robot-only control contract. No simulator, ROS runtime or compiled solver required."""
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.x650 import allocation, flight
from ambench_harness.x650.compact_control import CompactFlightControl
from ambench_harness.x650.fast_control import FastFlightControl
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.mpc import LoadCompensation


class _Sink:
    def __init__(self, hidden):
        self.hidden = hidden
        self.sent = []

    def __getattr__(self, name):
        raise AssertionError(f"Controller read plant field {name}")

    def step(self, cmd, arm, finger):
        self.sent.append(np.r_[cmd.thrust, cmd.tilt, cmd.achieved, arm, finger])
        return self.hidden


class _Solver:
    def reset(self):
        self.inputs = []

    def solve_native(self, state, target, mass, inertia, offset, dt):
        self.inputs.append(np.r_[state, target, mass, inertia.ravel(), offset, dt])
        return 0, 1, np.array([.1, .05, 43., .01, .02, .03])


def _control(cls, hidden=None):
    plant = _Sink(hidden)
    model = X650Model("tilt")
    observer = LoadCompensation(flight.DT, force_limit=flight.DEFAULT_FORCE_LIMIT_N)
    controller = cls(plant, model, observer, slew_reference=flight.DEFAULT_SLEW_REFERENCE,
                     arc_solver=_Solver())
    return controller, plant


def _packet():
    state = (flight.HOME.copy(), np.eye(3), np.zeros(3), np.zeros(3),
             flight.WORK_ARM.copy(), [.017, .015], np.zeros(4))
    return state, flight.HOME.copy(), .1, flight.WORK_ARM.copy(), .021, np.zeros(3)


@pytest.mark.parametrize("cls", [flight.FlightControl, FastFlightControl, CompactFlightControl])
def test_same_robot_and_reference_hide_job_mass_and_judge(cls):
    a, pa = _control(cls, dict(job="I2", mass=18., success=True))
    b, pb = _control(cls, dict(job="K3", mass=.001, success=False))
    state, *ref = _packet()
    for tick in range(4):
        state[2][2] = tick * .002
        a.step(state, *ref)
        b.step(state, *ref)
    for ctl in (a, b):
        assert not hasattr(ctl.plant, "stock_pose") and not hasattr(ctl.plant, "hidden")
        assert ctl.compensation.limits.tolist() == [6., 3., 3.]
        assert ctl.slew_reference is True
        # Native packing starts with two 13-state vectors, then mass and inertia.
        for row in ctl.controller.solver.inputs:
            assert row[26] == ctl.model.mass
    np.testing.assert_array_equal(pa.sent, pb.sent)
    np.testing.assert_array_equal(a.controller.solver.inputs, b.controller.solver.inputs)
    np.testing.assert_array_equal(a.compensation.bias, b.compensation.bias)


@pytest.mark.parametrize("cls", [flight.FlightControl, FastFlightControl, CompactFlightControl])
def test_reject_dynamics_override_and_bad_packet_before_solve(cls):
    ctl, sink = _control(cls)
    state, target, yaw, arm, grip, speed = _packet()
    for extra in ({"dynamics": (99., np.zeros(3), np.eye(3))}, {"tcp_offset": np.zeros(3)}):
        with pytest.raises(TypeError):
            ctl.controller.wrench(target, speed, np.eye(3), speed, target, np.eye(3), arm, **extra)
    for bad in ((state + ("job",), target, yaw, arm, grip),
                (state[:5] + ([.01, .02, .03], state[6]), target, yaw, arm, grip),
                (state, target, yaw, arm, np.nan),
                (state, target, yaw, np.full(3, np.inf), grip),
                (state, 1., yaw, arm, grip),
                (state, target, yaw, arm, grip, [0., 1.])):
        with pytest.raises(ValueError):
            ctl.step(*bad)
    assert not ctl.controller.solver.inputs and not sink.sent
    assert ctl.compensation.previous is None and ctl.last_finger_target is None


@pytest.mark.parametrize("cls", [flight.FlightControl, FastFlightControl, CompactFlightControl])
def test_all_paths_refuse_failed_bounded_allocation(monkeypatch, cls):
    ctl, sink = _control(cls)
    ctl.controller.solver.solve_native = lambda *a: (0, 1, np.array([0., 0., 500., 0., 0., 0.]))
    monkeypatch.setattr(allocation, "lsq_linear",
                        lambda *a, **kw: SimpleNamespace(success=False, x=np.zeros(4)))
    with pytest.raises(RuntimeError, match="allocation failed"):
        ctl.step(*_packet())
    assert not sink.sent and not ctl.controller.actuation
