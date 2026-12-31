"""The C control path should reproduce the Python loop with the same generated OCP."""
import ctypes as ct
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import arc_native as native
from ambench_harness.x650.arc_nmpc import ArcNMPC, load_solver
from ambench_harness.x650.flight import DT
from ambench_harness.x650.model import X650Model


def test_missing_library_never_falls_back_or_builds(tmp_path):
    with pytest.raises(FileNotFoundError, match="arc_native --build"):
        native.load_native(tmp_path)
    assert not list(tmp_path.iterdir())


def test_array_bounds_checked_before_ffi():
    with pytest.raises(ValueError, match="Expected shape"):
        native._array(np.eye(4), (3, 3))
    a = np.arange(18, dtype=np.float32).reshape(3, 6)[:, ::2]
    out = native._array(a, (3, 3))
    assert out.flags.c_contiguous and out.dtype == np.float64 and out.flags.aligned
    np.testing.assert_array_equal(out, a)


@pytest.fixture(scope="module")
def build_root():
    directory = os.environ.get("X650_ARC_BUILD")
    if not directory or not (Path(directory) / native._LIB).is_file():
        pytest.skip("Set X650_ARC_BUILD to a solver with the x650.arc_native adapter compiled")
    return Path(directory)


def test_native_prediction_matches_python_with_tilt_motion_and_reset(build_root):
    robot = X650Model("tilt")
    baseline = load_solver(build_root)
    fast = native.load_native(build_root)
    for dt in (DT, .02):
        ctl = ArcNMPC(robot, dt, baseline)
        fast.reset()
        for k in range(48):
            phase = k / 48.
            arm = np.deg2rad([-55.+phase, 35.+2.*phase, -70.-3.*phase])
            tilt = np.array([.05, -.04, .01, .02])*phase
            gap = .031*(1-phase)
            mass, com, inertia = robot.inertial(arm, gap, tilt)
            offset = robot.fk(arm, gap, tilt)["gripper_tcp_link"][:3, 3] - com
            p = np.array([.25*phase, -.01, 1.1])
            v = np.array([.01, -.003, .002])
            w = np.array([.02, -.03, .1])
            yaw = np.deg2rad(85. + 10.*phase)
            r = Rotation.from_euler("xyz", [.01*phase, -.002, yaw]).as_matrix()
            target_r = Rotation.from_euler("z", yaw + .03).as_matrix()
            target_v = np.array([.02, -.015, .03])
            target = p + [.01, .003, .04]
            expected = ctl.wrench(p, v, r, w, target, target_r, arm, grip=gap, tilt=tilt,
                                  target_velocity=target_v)
            x = np.r_[p, v, Rotation.from_matrix(r).as_quat(), w]
            ref = np.r_[target, target_v, Rotation.from_matrix(target_r).as_quat(), np.zeros(3)]
            status, ns, command = fast.solve_native(x, ref, mass, inertia.T, offset, dt)
            assert status == 0 and ns > 0
            np.testing.assert_allclose(command, expected, atol=1.e-9, rtol=1.e-9)
            command[:] = 0.  # A downstream observer may change its private copy.
            np.testing.assert_allclose(fast._primal, np.concatenate([a.ravel() for a in ctl.previous]),
                                       atol=1.e-9, rtol=1.e-9)


def test_error_status_is_returned_without_reusing_previous_command(build_root):
    solver = native.load_native(build_root)
    solver.reset()
    x = np.r_[np.zeros(9), 1., np.zeros(3)]
    args = x, x, 4.764, np.eye(3), np.zeros(3), DT
    assert solver.solve_native(*args)[0] == 0
    solver._solve = ct.CFUNCTYPE(ct.c_int, ct.c_void_p)(lambda capsule: 4)
    status, ns, command = solver.solve_native(*args)
    assert status == 4 and ns > 0 and np.isnan(command).all()
    assert not solver._warm


@pytest.mark.parametrize("index,bad", [
    (0, np.zeros(13)), (1, np.full(13, np.nan)), (2, -1.),
    (3, np.diag([1., 1., 0.])), (3, np.tril(np.ones((3, 3)))),
    (4, np.full(3, np.inf)), (5, .021),
])
def test_bad_inputs_blocked_before_native_solve(build_root, index, bad):
    solver = native.load_native(build_root)
    x = np.r_[np.zeros(9), 1., np.zeros(3)]
    args = [x, x, 4.764, np.eye(3), np.zeros(3), DT]
    args[index] = bad
    with pytest.raises(ValueError, match="Invalid state"):
        solver.solve_native(*args)
