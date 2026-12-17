"""Regression checks for the two different levels of AMG ordering."""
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
