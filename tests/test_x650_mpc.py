"""Small-angle COM control on X650, with no simulator or ROS dependencies."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650.model import ARM_JOINTS, WORK_ARM, X650Model
from ambench_harness.x650.mpc import HoverMPC, LoadCompensation


ZERO = np.zeros(3)
LEVEL = np.eye(3)


def test_load_envelope_is_configurable_and_bounded():
    for limit in (2., 6.):
        observer = LoadCompensation(1/120., force_limit=limit)
        for _ in range(610):
            observer.record(ZERO, ZERO, LEVEL, np.array([0., 0., 100., 100., -100., 0.]))
            observer.update(ZERO, ZERO, 4., LEVEL)
        np.testing.assert_allclose(observer.bias, [limit, limit/2, -limit/2], atol=5e-6)
    with pytest.raises(ValueError, match="force limit"):
        LoadCompensation(1/120., force_limit=np.nan)


def test_compensation_uses_measured_acceleration_and_angular_rate():
    observer = LoadCompensation(1/120.)
    mass, _, inertia = X650Model("tilt").inertial()
    rotation = Rotation.from_euler("xyz", [.03, -.01, .2]).as_matrix()
    alpha = np.array([.001, .003, 0.])
    # Known thrust includes intentional upward acceleration and a static disturbance.
    for i in range(420):
        v = np.array([0., 0., i*observer.dt*.14])
        w = i*observer.dt*alpha
        observer.update(v, w, mass, inertia)
        actuator = np.r_[rotation[2]*(mass*(9.81+.14) + .78),
                         inertia @ alpha + np.cross(w, inertia@w) + [.01, -.32, 0.]]
        observer.record(v, w, rotation, actuator)
    np.testing.assert_allclose(observer.correction(rotation), np.r_[rotation[2]*.78, .01, -.32, 0.],
                               atol=5e-5)
    observer.update(np.array([0., 0., 200.]), np.array([10., -300., 0.]), mass, inertia)
    assert np.linalg.norm(observer.bias - [.78, .01, -.32]) < .1


@pytest.mark.parametrize("variant", ["tilt", "quad"])
def test_hover_feedforward_and_moving_reference(variant):
    model = X650Model(variant)
    mpc = HoverMPC(model)
    r = Rotation.from_euler("z", 1.8).as_matrix()
    velocity = [.1, -.2, .06]
    result = mpc.wrench(ZERO, velocity, r, ZERO, ZERO, r, target_velocity=velocity)
    np.testing.assert_allclose(result, [0., 0., model.mass * 9.81, 0., 0., 0.], atol=1.e-10)
    assert mpc.wrench(ZERO, velocity, r, ZERO, ZERO, r)[2] < result[2]


def test_tilt_horizontal_thrust_and_quad_indirect_motion():
    r = Rotation.from_euler("z", np.pi/2).as_matrix()
    target = [0., .1, 0.]
    tilt = HoverMPC(X650Model("tilt")).wrench(ZERO, ZERO, r, ZERO, target, r)
    assert tilt[0] > 0.
    np.testing.assert_allclose(tilt[[1, 3, 4, 5]], 0., atol=1.e-12)
    quad = HoverMPC(X650Model("quad")).wrench(ZERO, ZERO, r, ZERO, target, r)
    np.testing.assert_array_equal(quad[:2], 0.)
    assert quad[4] > 0.


@pytest.mark.parametrize("variant", ["tilt", "quad"])
def test_heading_wrap_and_horizon(variant):
    model = X650Model(variant)
    mpc = HoverMPC(model)
    r, goal = Rotation.from_euler("z", [[179.], [-179.]], degrees=True).as_matrix()
    torque = mpc.wrench(ZERO, ZERO, r, ZERO, ZERO, goal)[3:]
    alpha = np.linalg.solve(model.inertial()[2], torque)
    assert 0 < alpha[2] < 3.
    args = (ZERO, ZERO, r, ZERO, [0., 0., .05], goal)
    short = HoverMPC(model, horizon_s=.1)
    assert mpc.wrench(*args)[2] > short.wrench(*args)[2]


def test_bounded_optimization_for_large_references():
    model = X650Model("tilt")
    mpc = HoverMPC(model)
    request = mpc.wrench(ZERO, ZERO, LEVEL, ZERO, [50., -20., -10.], LEVEL)
    np.testing.assert_allclose(request[:3]/model.mass, [3., -3., 9.81-4.], atol=1.e-7)
    with pytest.raises(ValueError):
        mpc.wrench(ZERO, ZERO, -LEVEL, ZERO, ZERO, LEVEL)
    with pytest.raises(ValueError):
        mpc.wrench(ZERO, ZERO, LEVEL, ZERO, [0., np.nan, 0.], LEVEL)
    with pytest.raises(ValueError):
        HoverMPC(model, dt=0.)


def test_three_arm_references_respect_position_and_velocity_limits():
    model = X650Model("tilt")
    mpc = HoverMPC(model)
    limits = [model.limits[n] for n in ARM_JOINTS]
    q = WORK_ARM.copy()
    for _ in range(90):
        previous = q
        q = mpc.arm_step(previous, [5., -8., 10.])
        assert np.all(np.abs(q - previous) <= mpc.dt * np.array([l.velocity for l in limits]) + 1.e-12)
    np.testing.assert_allclose(q, [limits[0].upper, limits[1].lower, limits[2].upper])
    with pytest.raises(ValueError):
        mpc.arm_step(q, [0., 0., 0., 0.])


@pytest.mark.parametrize("variant", ["quad", "tilt"])
def test_com_tracking_on_ideal_rigid_body(variant):
    """Independent plant integration with ideal actuators and fixed arm."""
    model = X650Model(variant)
    mpc = HoverMPC(model)
    mass, _, inertia = model.inertial()
    position, velocity, omega = np.zeros((3, 3))
    rotation = Rotation.from_euler("z", 1.2).as_matrix()
    goal = Rotation.from_euler("z", 1.4).as_matrix()
    target = [.23, -.05, .13]
    for _ in range(360):
        u = mpc.wrench(position, velocity, rotation, omega, target, goal)
        velocity += mpc.dt * (rotation @ u[:3]/mass - [0., 0., 9.81])
        omega += mpc.dt * np.linalg.solve(inertia, u[3:] - np.cross(omega, inertia @ omega))
        rotation = rotation @ Rotation.from_rotvec(mpc.dt * omega).as_matrix()
        position += mpc.dt * velocity
    assert np.linalg.norm(position - target) < .004
    assert Rotation.from_matrix(goal.T @ rotation).magnitude() < .003
