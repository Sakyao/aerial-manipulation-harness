"""Offline diagnostics for transverse insertion. No physics claims."""
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import benchmark_insert_probe as pilot, benchmark_observed as full
from ambench_harness.x650 import cloud_execution, high_lamp, insertion, side_plan
from scripts import x650_parallel


def arc(radius=.016, depth=.003, side=-.0003):
    angle, z = np.meshgrid(np.linspace(-1.25, 1.25, 50), np.linspace(-.012, .012, 13))
    return np.column_stack((depth-radius*np.cos(angle.ravel()),
                            side+radius*np.sin(angle.ravel()), z.ravel()))


@pytest.mark.parametrize("radius,depth", [(.012, -.002), (.020, .0033), (.025, .0)])
def test_section_is_measured_in_grip_frame_and_keeps_axial_command(radius, depth):
    rotation = Rotation.from_euler("xyz", [21., 105., -12.], degrees=True)
    point = np.array([.9, 1.2, 2.1])
    x, y, z = rotation.as_matrix().T
    cloud = rotation.apply(arc(radius, depth))+point
    info = insertion.fit_section(cloud[::-1], point, x, y, 2*radius, .009)
    assert info["radius_m"] == pytest.approx(radius, abs=1.e-7)
    expected = rotation.apply([-depth, .0003, 0])
    for direction in (z, -z):
        correction = insertion.correction(info, direction)
        np.testing.assert_allclose(correction, expected, atol=1.e-7)
        assert abs(correction @ direction) < 1.e-10
    assert insertion.correction(info, x) is None
    assert insertion.correction(None, z) is None


def test_undersupported_or_nonround_grip_has_no_offset():
    def fit(p, width=.032):
        return insertion.fit_section(p, np.zeros(3), [1,0,0], [0,1,0], width, .009)
    points = arc()
    assert fit(points[:30]) is None
    assert fit(points[points[:,1] > 0]) is None
    assert fit(points, .049) is None
    assert fit(arc(depth=.011)) is None
    points[:, 0] = -.016
    assert fit(points) is None
    points[0, 1] = np.nan
    with pytest.raises(ValueError):
        fit(points)
    with pytest.raises(ValueError):
        insertion.correction(None, [0., 0., 0.])


def test_reference_does_not_move_scene_change_pick_or_recycle():
    order = high_lamp.make_case("I3", 1501)
    saved = deepcopy(order)
    shift = np.array([0., -.0002, .0025])
    for index, source in enumerate(("seat", "supply")):
        p = np.asarray(order[source])
        def plan(offset):
            return high_lamp.transfer(side_plan.Route(p+[0., 0., .2]), order, p, index,
                                      insertion_offset=offset)
        base, change = plan(None), plan(shift)
        if not index:
            np.testing.assert_array_equal(base.tcp, change.tcp)
            continue
        np.testing.assert_array_equal(base.tcp[base.phases=="pick"], change.tcp[change.phases=="pick"])
        for segment in ("align_socket", "insert", "open"):
            def last(route):
                return route.tcp[route.segments==segment][-1]
            np.testing.assert_allclose(last(change)-last(base), shift, atol=1.e-12)
    assert order == saved


def test_diagnostic_does_not_leak_into_main_suite(tmp_path, capsys):
    standard = cloud_execution.after_observation
    with full.audit_context("geometry") as b:
        original = dict(b.PROTOCOL)
    with pilot.audit_context("geometry") as b:
        assert b.PROTOCOL["diagnostic"] and b.PROTOCOL["insertion"] == insertion.METHOD
        assert b.PROTOCOL["version"] != original["version"] and b.PROTOCOL["retries"] == 0
        for key in ("proposal_method", "safety_rule", "perception", "controller", "industry"):
            assert b.PROTOCOL[key] == original[key]
        assert cloud_execution.after_observation is not standard
        assert b.JOBS == ("I2", "I3")
    assert cloud_execution.after_observation is standard
    with full.audit_context("geometry") as b:
        assert original == b.PROTOCOL
    cmd = ["--edition","insert_probe","--gpu","0","--kit-roots",str(tmp_path/"kit"),
           "--arc-solver",str(tmp_path),"--seed","1501","--output",str(tmp_path/"run"),"--dry-run","--jobs"]
    assert x650_parallel.main(cmd+["I2","I3"]) == 0
    assert len(json.loads(capsys.readouterr().out)["cells"]) == 2
    with pytest.raises(SystemExit):
        x650_parallel.main(cmd+["I1"])
