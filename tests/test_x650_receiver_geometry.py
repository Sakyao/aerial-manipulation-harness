"""Mesh scoring changes the fruit footprint, not support, transport or the default benchmark judge."""
from contextvars import Context

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.unified import missions
from ambench_harness.unified.transfer import PlacementJudge
from ambench_harness.x650 import side_score


SIZE = [.09, .082, .05]
# Asymmetric around the scored landmark. A symmetric maximum radius is also wrong.
VERTICES = np.array([[.014, 0, 0], [-.034, 0, 0], [0, .023, 0], [0, -.023, 0],
                     [0, 0, .025], [0, 0, -.025]])


def _case(job, mode="native"):
    return missions.suite(dict(mission="work_order", jobs=[job], seeds=[309], l1_modes=[mode]))[0]


@pytest.mark.parametrize("job", ["A1", "A2", "A3"])
def test_mesh_is_local_signed_and_preserves_other_gates(job):
    case = _case(job)
    judge = PlacementJudge(case, SIZE, VERTICES)
    judge.attitude = Rotation.identity()
    side = judge.order.half_side
    point = judge.center + [side-.020, 0., 0.]
    tool = judge.center + [-.3, 0., .3]
    old = judge.conditions(point, tool)
    assert old == (False, True, True)
    assert judge.clearance == side - max(abs(point[:2]-judge.center[:2])+np.asarray(SIZE[:2])/2)
    with missions.mesh_receiver():
        assert judge.conditions(point, tool) == (True, True, True)
        assert judge.clearance == pytest.approx(.006)
        # A different context keeps the original protocol, even on the same judge.
        assert Context().run(judge.conditions, point, tool) == old
        with pytest.raises(RuntimeError), missions.mesh_receiver():
            raise RuntimeError("aborted nested run")
        assert judge.conditions(2*judge.center-point, tool) == (False, True, True)
        assert judge.clearance == pytest.approx(-.014)
        limit = .008 if job == "A1" else .016
        assert judge.conditions(point+[0., 0., limit+.0001], tool) == (True, False, True)
        assert judge.conditions(point, judge.center) == (True, True, False)
        assert not judge.arrived(point)
        assert judge.arrived(point+[0., 0., .25])
    assert judge.conditions(point, tool) == old


@pytest.mark.parametrize("job,mode", [("K1","native"), ("I1","native"), ("A1","standard")])
def test_nonfruit_keeps_the_box_even_with_vertices(job, mode):
    case = _case(job, mode)
    with missions.mesh_receiver():
        for vertices in (None, VERTICES):
            judge = PlacementJudge(case, SIZE, vertices)
            judge.attitude = Rotation.identity()
            point = judge.center + [.13, 0., 0.]
            assert judge.conditions(point, point+[0., 0., .2]) == (False, True, True)
            assert judge.clearance == pytest.approx(-.025)


@pytest.mark.parametrize("vertices", [None, [], np.eye(3), np.ones((6, 2)), np.ones((4, 4)),
    np.zeros((8, 3)), np.eye(4, 3)*[1., 1., 0.], np.full((6, 3), np.nan),
    np.full((6, 3), np.inf), VERTICES.astype(str)])
def test_no_fallback_for_invalid_hull(vertices):
    case = _case("A3")
    with pytest.raises(ValueError, match="support_vertices"), missions.mesh_receiver():
        PlacementJudge(case, SIZE, vertices)
    # An exception must not alter subsequent default scoring.
    PlacementJudge(case, SIZE)


def test_retained_fruit_matches_placement_with_offset_anchor_and_rotated_reference():
    case = _case("A3")
    case["protected_fruit"] = []
    order = missions.order_for(case)
    first, second, _ = case["targets"]
    report = {key: {} for key in ("anchors", "rotations", "sizes", "support_vertices")}
    data = {}
    for i, name in enumerate((first, second)):
        nominal = Rotation.from_euler("z", 1.1-i)
        relative = Rotation.from_euler("xyz", [.4, -.2, .35+i])
        current = relative * nominal
        anchor = np.array([.005, -.009, .026])
        report["anchors"][name] = anchor
        report["rotations"][name] = np.roll(nominal.as_quat(), 1)
        report["sizes"][name] = SIZE
        report["support_vertices"][name] = VERTICES.tolist()
        surface = relative.apply(VERTICES)
        point = np.asarray(order.destination).copy()
        point[0] += order.half_side - surface[:, 0].max() + (-.001 if i == 0 else .001)
        point[2] -= surface[:, 2].min()
        data[side_score.path_key(name)] = np.r_[point-current.apply(anchor), current.as_quat()][None]
        with missions.mesh_receiver():
            judge = PlacementJudge(dict(case, target=name), SIZE, VERTICES)
            judge.attitude = relative
            assert judge.conditions(point, point+[-.5, 0., .1]) == (i == 0, True, True)
            assert judge.clearance == pytest.approx(.001 if i == 0 else -.001)

    def displaced():
        return side_score._orchard(case, report, data, 1, [first, second])["displaced_targets"]

    assert displaced() == [first, second]
    with missions.mesh_receiver():
        assert displaced() == [second]
        data[side_score.path_key(first)][0, 2] += .017
        assert displaced() == [first, second]
        del report["support_vertices"][first]
        with pytest.raises(ValueError, match="support_vertices"):
            displaced()
