"""Check the active-view command timeline, independently of simulated success."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650.delivery import ARM, HZ, TICKS, VIEW_TICK, execute, trajectory
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.targets import base_for_pad_center


DESTINATION = np.array([-.51, .525, .932])


def _plan(sign=1):
    model = X650Model("tilt")
    home = base_for_pad_center(model, [-.48, -.495, 1.376], yaw=0., arm=ARM)
    yaw = np.deg2rad(sign * 89)
    position = base_for_pad_center(model, [-.51, -.52, 1.376], yaw=yaw, arm=ARM)
    return model, home, dict(position=position, yaw=yaw)


@pytest.mark.parametrize("sign", [-1, 1])
def test_reobservation_prefix_is_causal_and_turn_is_symmetric(sign):
    model, home, view = _plan(sign)
    waiting = trajectory(model, home, ARM, None, DESTINATION, view=view)
    assert np.all(waiting[-1] == .031)
    np.testing.assert_allclose(waiting[2][VIEW_TICK], view["position"])
    np.testing.assert_allclose(waiting[3][VIEW_TICK:], 0., atol=1.e-10)
    grasp = dict(center=[-.511, -.518, .985], yaw=-view["yaw"])
    full = trajectory(model, home, ARM, grasp, DESTINATION, view=view)
    for before, after in zip(waiting, full):
        np.testing.assert_array_equal(before[:VIEW_TICK], after[:VIEW_TICK])
    t, phase, base, velocity, heading, finger = full
    assert heading[VIEW_TICK] == pytest.approx(view["yaw"])
    assert np.rad2deg(heading[-1]) == pytest.approx(sign * 91)
    assert np.all(finger[t <= 12.] == .031)
    assert finger[13 * HZ] == 0.
    assert TICKS == len(t)
    tcp = base + Rotation.from_euler("z", heading[:, None]).apply(model.fk(ARM)["gripper_tcp_link"][:3, 3])
    np.testing.assert_allclose(tcp[:VIEW_TICK, 2], 1.376)
    np.testing.assert_allclose(tcp[12 * HZ], grasp["center"])
    np.testing.assert_allclose(tcp[36 * HZ, :2], DESTINATION[:2])
    assert np.linalg.norm(np.diff(tcp, axis=0), axis=1).max() * HZ <= .15
    assert np.linalg.norm(velocity[phase == 1], axis=1).max() <= .15
    assert np.abs(np.diff(heading)).max() * HZ <= .60
    assert np.abs(np.diff(finger)).max() * HZ <= .20


def test_failed_second_search_stops_before_closure(tmp_path):
    model, home, view = _plan()
    calls, commands = [], []
    state = (home, np.eye(3), None, None, ARM, np.array([.031, .031]), np.zeros(4))
    plant = SimpleNamespace(state=lambda: state, stock_pose=lambda: np.r_[np.zeros(6), 1.])

    def step(current, position, yaw, arm, finger, velocity):
        commands.append(finger)
        return SimpleNamespace(thrust=np.zeros(4))

    def observe(current):
        assert current is state
        calls.append(len(commands))
        return None, "geometry_search_shallow_insertion"

    control = SimpleNamespace(model=model, step=step, compensation=SimpleNamespace(bias=np.zeros(3)))
    result = execute(plant, control, dict(job="K1", destination=DESTINATION), home, None, tmp_path, False,
                     view=view, reobserve=observe)
    assert calls == [VIEW_TICK]
    assert commands == [.031] * VIEW_TICK
    assert result["ticks"] == VIEW_TICK
    assert result["outcome"] == "no_grasp" and result["detail"] == "geometry_search_shallow_insertion"
    assert result["stages"] == dict(grasp=False, transport=None, release=None, place=None, retreat=None)
    for name in ("states.csv", "flight.csv"):
        data = np.loadtxt(tmp_path / name, delimiter=",", skiprows=1)
        np.testing.assert_allclose(data[:, 0], np.arange(VIEW_TICK) / HZ)


def test_active_view_cannot_execute_a_grasp_chosen_in_advance(tmp_path):
    model, home, view = _plan()
    with pytest.raises(ValueError, match="active view"):
        execute(None, SimpleNamespace(model=model), {}, home, dict(yaw=0.), tmp_path, False,
                view=view, reobserve=lambda _: pytest.fail("unexpected camera call"))
