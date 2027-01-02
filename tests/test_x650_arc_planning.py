"""Geometry-only contracts and optional native ROS 2 tests. No flight outcomes."""
import numpy as np
import pytest

from ambench_harness.x650 import arc_planning as arc, tabletop_policy as skills
from ambench_harness.x650.evaluation import plan


def frame():
    return dict(rgb=np.zeros((100,100,3), np.uint8), depth=np.ones((100,100), np.float32),
                K=np.array([[90.,0.,49.5],[0.,90.,49.5],[0.,0.,1.]]), camera_to_world=np.eye(4))


def test_only_measured_depth_and_geometry():
    data = arc.geometry(frame(), [0]*3, [.3,0,0])
    assert set(data) == {"K", "depth", "poses"} and data["poses"].shape == (3,7)
    with pytest.raises(ValueError):
        arc.geometry(dict(frame(), mask=True), [0]*3, [.3,0,0])
    with pytest.raises(skills.Abstain):
        arc.geometry(frame(), [0]*3, [3.1,0,0])
    with pytest.raises(ValueError):
        plan.matrix("stage", ["A3"], [5], stages=["search"], search_methods=["arc_frontier"], transport="direct")
    step, = plan.matrix("stage", ["I3"], [5], stages=["navigation"], navigation_methods=["arc_spline@30"])
    assert step["transport"] == "ros2" and step["count"] == 2


@pytest.mark.parametrize("method", arc.PLANNERS)
def test_speed_budget_and_registered_endpoint(method):
    path = np.linspace([0.,0.,0.], [.4,0.,0.], 65 if method == "arc_spline" else 2)
    path[:,1] = .08*np.sin(path[:,0]*np.pi/.4)
    result = arc.positions(path, method, .15, 12)
    np.testing.assert_allclose(result[[0,-1]], path[[0,-1]], atol=1.e-10)
    assert np.max(np.linalg.norm(np.diff(result,axis=0),axis=1))*skills.HZ < .15
    with pytest.raises(skills.Abstain, match="budget"):
        arc.positions(path, method, .15, 1.)


def test_fail_closed(monkeypatch):
    inputs = frame(), [0]*3, [.4,0,0], "arc_astar"
    monkeypatch.delenv(arc.CONFIG, raising=False)
    with pytest.raises(ValueError, match="ARC_PLANNER"):
        arc.request(*inputs)
    response = dict(path=[], counts=[2,200,60,200,0], frontiers=[])
    monkeypatch.setattr(arc, "exchange", lambda *unused: response)
    with pytest.raises(skills.Abstain, match="endpoint_occupied"):
        arc.request(*inputs)
    response.update(path=[[0,0,0],[.41,0,0]])
    response["counts"][0] = 0
    with pytest.raises(ValueError, match="destination"):
        arc.request(*inputs)


@pytest.mark.skipif(not arc.configured(), reason="requires built ARC ROS 2 C++ runtime")
def test_ros_planner_replays_sensor_input():
    f = frame()
    a, b = [0,0,-.2], [.3,0,-.2]
    for m in arc.METHODS:
        path, clusters, proof = arc.request(f, a, b, m)
        assert len(clusters) and proof["occupied"] and proof["free"]
        assert proof == arc.request(f, a, b, m)[2]
        if m in arc.PLANNERS:
            assert len(path) >= 2
            with pytest.raises(skills.Abstain, match="endpoint_occupied"):
                arc.request(f, a, [0,0,1.], m)
