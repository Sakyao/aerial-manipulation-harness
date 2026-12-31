"""Control-loop tests work without Isaac, CasADi or a native acados build."""
import json
import os

import numpy as np
import pytest

from ambench_harness.x650 import arc_ocp as ocp
from ambench_harness.x650.arc_nmpc import ArcNMPC, load_solver
from ambench_harness.x650.flight import DT, FlightControl, HOME, WORK_ARM
from ambench_harness.x650.l1 import control_options
from ambench_harness.x650.model import X650Model


class RecordingSolver:
    def reset(self):
        self.buffers = {}
        self.status = 0

    def set_flat(self, name, flat):
        assert flat.ndim == 1
        self.buffers[name] = flat.copy()

    def get_flat(self, name):
        return self.buffers[name].copy()

    def constraints_set(self, tick, name, value):
        assert tick == 0
        self.buffers[name] = value.copy()

    def solve(self):
        return self.status


def test_parameters_and_warm_start_do_not_use_previous_allocated_wrench(tmp_path):
    model = X650Model("tilt")
    solver = RecordingSolver()
    ctl = ArcNMPC(model, DT, solver)
    args = (HOME, np.zeros(3), np.eye(3), np.zeros(3), HOME, np.eye(3), WORK_ARM)
    vref = np.array([.04, .02, -.03])
    u = ctl.wrench(*args, target_velocity=vref)
    np.testing.assert_allclose(u, [0., 0., model.mass*9.81, 0., 0., 0.])
    x0 = np.r_[HOME, np.zeros(6), 1., np.zeros(3)]
    for key in ("lbx", "ubx"):
        np.testing.assert_array_equal(solver.buffers[key], x0)
    p = solver.buffers["p"].reshape(ocp.N+1, ocp.NP)
    np.testing.assert_allclose(p[:, 10:13], HOME + np.arange(33)[:, None]*ocp.DT*vref)
    np.testing.assert_allclose(p[-1, 13:16], vref)
    u[2] += 6.
    states, controls = ctl.previous
    states[:, 6:10] *= -1
    states[:, 1] = np.arange(len(states))
    controls[1, 1] = 1.
    command = ctl.wrench(*args)
    assert command[1] == pytest.approx(DT/ocp.DT)
    assert command[2] == pytest.approx(model.mass*9.81)
    pred = solver.buffers["x"].reshape(-1, ocp.NX)
    assert pred[1, 1] == pytest.approx(1 + DT/ocp.DT)
    assert pred[-1, 1] == ocp.N
    np.testing.assert_array_equal(pred[:, 9], 1.)
    stats = ctl.save(tmp_path)
    assert stats["solves"] == 2 and stats["failures"] == 0
    assert stats["p99_ms"] >= stats["mean_ms"] > 0
    ArcNMPC(model, DT, solver)
    assert not solver.buffers


def test_solver_error_is_persisted_and_cannot_move_plant(tmp_path):
    solver = RecordingSolver()
    ctl = FlightControl(None, X650Model("tilt"), arc_solver=solver)
    solver.status = 4
    state = HOME, np.eye(3), np.zeros(3), np.zeros(3), WORK_ARM, [.02, .02], np.zeros(4)
    with pytest.raises(RuntimeError, match="acados status 4"):
        ctl.step(state, HOME, 0., WORK_ARM, .02)
    assert ctl.controller.save(tmp_path)["failures"] == 1
    assert np.loadtxt(tmp_path / "nmpc.csv", delimiter=",", skiprows=1)[1] == 4


def test_controller_choice_and_platform_limits(tmp_path):
    assert control_options("K1") == (True, 6., True)
    assert control_options("K1", False, 2., False) == (False, 2., False)
    for job in ("K1", "I1", "A1"):
        assert control_options(job) == (True, 6., True)
        assert control_options(job, False, 2., False) == (False, 2., False)
    with pytest.raises(ValueError):
        control_options("unsupported", active_view=True)
    with pytest.raises(ValueError):
        ArcNMPC(X650Model("quad"), DT, RecordingSolver())
    with pytest.raises(ValueError):
        ArcNMPC(X650Model("tilt"), .03, RecordingSolver())
    with pytest.raises(FileNotFoundError):
        load_solver(tmp_path)
    (tmp_path / "x650_arc.json").write_text(json.dumps(dict(model=dict(name="wrong"), dims={}, solver_options={})))
    with pytest.raises(ValueError, match="Incompatible"):
        load_solver(tmp_path)


@pytest.mark.skipif(not os.environ.get("X650_ARC_BUILD"), reason="set X650_ARC_BUILD to a compiled solver directory")
def test_native_controller_drives_mujoco_and_resets():
    from ambench_harness.x650.flight import fly
    from ambench_harness.x650.mujoco_plant import MujocoPlant
    solver = load_solver(os.environ["X650_ARC_BUILD"])
    model = X650Model("tilt")
    trajectories = []
    for _ in range(2):
        plant = MujocoPlant(model, DT)
        try:
            a, report = fly(plant, model, 6., arc_solver=solver)
        finally:
            plant.close()
        assert report["solver_calls"] == 720 and report["solver_failures"] == 0
        assert report["tail_max_error_mm"] < 10 and report["hover_max_error_mm"] < 1.
        trajectories.append(a)
    np.testing.assert_allclose(*trajectories, atol=1.e-7)
