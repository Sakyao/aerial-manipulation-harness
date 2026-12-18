"""Regression checks for AMG ordering and whole-body reference handoff."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.tools.backends.gpd import amg


def frame(x):
    return Rotation.from_euler("x", x, degrees=True).as_matrix()


DIMS = {"min_aperture": .001, "max_aperture": .08}


def row(x, score):
    return np.r_[[.2, 0., 0.], frame(x).ravel(), score, .04]


def test_symmetric_row_order_uses_world_frame():
    axes = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    raw = np.array([row(90, 8), row(179, 4), row(0, -1), row(179, 1)])
    rows = amg.ordered_rows(raw, axes, axes, DIMS)
    assert [i for _, i, _ in rows] == [1, 3, 0]
    assert rows[0][0] == pytest.approx(np.deg2rad(1.))


def test_branch_cost_combines_translation_and_joint_travel():
    b = np.eye(4)
    b[:3, :3] = frame(180)
    b[0, 3] = .1
    assert amg.branch_cost(np.array([.3, .4]), b, np.zeros(2), np.eye(4)) == pytest.approx(.6)


@pytest.mark.parametrize("reject", [False, True])
def test_first_safe_branch_and_original_id(monkeypatch, reject):
    pytest.importorskip("pxr.Usd")
    bot = SimpleNamespace(limits=np.array([[-2., 2.]]), fk=lambda q: (np.eye(4), {}))
    view = SimpleNamespace(optical_to_local=np.eye(3), origin=np.zeros(3))
    def solutions(goal):
        yield np.array([.8 if goal[1, 1] > 0 else .1]), np.eye(4), {}
    endpoint = SimpleNamespace(inverse=SimpleNamespace(solve=solutions), collision=lambda *args: [])
    def check(*args):
        return ("transition", 0) if reject and args[-2][0] == .1 else (None, 10)
    monkeypatch.setattr(amg, "approach_check", check)
    raw = np.array([row(60, 5), row(20, 2)])
    report = amg.select_live(bot, np.eye(4), np.zeros(1), view, None, None, raw, DIMS, .1, endpoint)
    win = report["selected"]
    assert win["rank"] == 2 and win["raw"] == raw[1].tolist()
    assert win["flip"] is (not reject)
    assert win["order"] == 1
    assert win["branch_cost"] == pytest.approx(.8 if reject else .1)


@pytest.mark.parametrize("n", [4, 7])
def test_amg_reference_handoff(n):
    from ambench_harness.tools.backends.gpd.reference import GraspPosture

    base = np.eye(4)
    base[:3, 3] = [.1, -.2, .5]
    base[:3, :3] = Rotation.from_euler("z", .42).as_matrix()
    goal = np.eye(4)
    goal[:3, 3] = [.3, -.2, .5]
    q = np.arange(n) / 10
    diag = {"gpd_amg": {"selected": dict(base=base.tolist(), q=q.tolist(), goal=goal.tolist())}}
    ref = GraspPosture(([0., 0., .3, 1., 0., 0., 0.], np.zeros(n)), diag)
    tcp = goal[:3, 3]
    pre = tcp - [.065, 0, 0]
    ref.begin(np.zeros(8), pre, 2.)
    tr = ref.sample([0., 1., 2., 3.])
    np.testing.assert_allclose(tr[0], ref.initial)
    np.testing.assert_allclose(tr[1], (tr[0] + tr[2]) / 2)
    np.testing.assert_allclose(tr[2], np.r_[.035, -.2, .5, 0., 0., .42, q])
    np.testing.assert_allclose(tr[3], tr[2])
    ref.begin(pre, tcp, 1.)
    ref.t = .5
    dock = ref.sample([0., .5])
    np.testing.assert_allclose(dock[1], ref.target)
    np.testing.assert_allclose(dock[0, 3:], ref.target[3:])
    ref.begin(tcp, tcp, 0.)
    np.testing.assert_allclose(ref.sample([0.])[0], ref.target)
    ref.applied(dock)
    assert diag["whole_body_reference"]["mpc_updates"] == 1
    ref.begin(tcp, tcp + [0., 0., .15], 2.)
    np.testing.assert_allclose(ref.sample([2.])[0, :3], [.1, -.2, .65])


def test_posture_branch_is_visible_despite_identical_tcp():
    from ambench_harness.tools.backends.gpd.reference import GraspPosture

    def selected(angle):
        win = dict(base=np.eye(4), goal=np.eye(4), q=[angle, 0., 0., 0.])
        ref = GraspPosture(([0., 0., 0., 1., 0., 0., 0.], np.zeros(4)), {"gpd_amg": {"selected": win}})
        ref.begin(np.zeros(3), np.zeros(3), 1.)
        return ref.sample([0., 1.])
    a, b = selected(.1), selected(.9)
    np.testing.assert_allclose(a[0], b[0])
    assert a[1, 6] != b[1, 6]


def test_quad_posture_skips_default_fk_and_preserves_handoff(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks/air_vla/scripts"))
    from amg_airvla.robots.airvla.mpc.reference import WholeBodyReference

    calls = []

    def local(arm):
        calls.append(arm)
        return np.eye(4)

    kin = SimpleNamespace(local=local, quaternionToMatrix=lambda q: Rotation.from_quat(np.roll(q, -1)).as_matrix())
    guided = WholeBodyReference(kin, np.zeros(13), .02)
    default = WholeBodyReference(kin, np.zeros(13), .02)
    action = np.r_[0., 0., .4, np.roll(Rotation.from_euler("z", .8).as_quat(), 1), 1.]
    series = np.arange(13 * 13).reshape(13, 13) / 100.
    for x in (0., .002):
        action[0] = x
        expected = default.update(action)
        calls.clear()
        rotation, arm, base, yaw, velocity = guided.update(action, series)
        assert not calls
        np.testing.assert_array_equal(arm, series[:, 6:])
        np.testing.assert_array_equal(base, series[:, :3])
        np.testing.assert_array_equal(yaw, series[:, 5])
        np.testing.assert_array_equal(rotation, expected[0])
        np.testing.assert_array_equal(velocity, expected[-1])

    action[0] = .003
    for actual, expected in zip(guided.update(action), default.update(action)):
        np.testing.assert_array_equal(actual, expected)
