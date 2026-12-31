"""Offline diagnostics for transverse insertion. No physics claims."""
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import benchmark_insert_probe as pilot, benchmark as full, benchmark_assembly as aligned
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
    cmd = ["--track","insertion","--gpu","0","--kit-roots",str(tmp_path/"kit"),
           "--arc-solver",str(tmp_path),"--seed","1501","--output",str(tmp_path/"run"),"--dry-run","--jobs"]
    assert x650_parallel.main(cmd+["I2","I3"]) == 0
    assert len(json.loads(capsys.readouterr().out)["cells"]) == 2
    with pytest.raises(SystemExit):
        x650_parallel.main(cmd+["I1"])


def test_shared_assembly_profile_has_two_methods_and_no_overlap(tmp_path, capsys):
    assert set(full.VERSIONS.values()).isdisjoint(aligned.VERSIONS.values())
    assert set(pilot.VERSIONS.values()).isdisjoint(aligned.VERSIONS.values())
    original = cloud_execution.after_observation
    for method in ("geometry","mask"):
        standard = full.protocol(method)
        with aligned.audit_context(method) as b:
            assert b.PROTOCOL["insertion"] == insertion.METHOD
            assert b.PROTOCOL["assembly_axis"] == "provided"
            assert b.PROTOCOL["missing_section"] == "nominal_reference"
            assert b.PROTOCOL["retries"] == 0 and not b.PROTOCOL["diagnostic"]
            assert b.JOBS == full.JOBS
            for key in standard.keys()-{"version"}:
                assert b.PROTOCOL[key] == standard[key]
        assert cloud_execution.after_observation is original and full.protocol(method) == standard
    cmd = ["--track","aligned","--gpu","0","--kit-roots",str(tmp_path/"kit"),
           "--arc-solver",str(tmp_path),"--seed","2101","--output",str(tmp_path/"run"),
           "--dry-run","--methods","geometry","mask"]
    assert x650_parallel.main(cmd) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["versions"] == aligned.VERSIONS and len(plan["cells"]) == 18
    with pytest.raises(ValueError):
        aligned.main(["mixed","run"])


def test_offset_allowed_only_for_transverse_assembly():
    order = high_lamp.make_case("I3", 2101)
    assert side_plan.assembly_axis({},0) is None
    assert side_plan.assembly_axis(order,0) is None
    np.testing.assert_array_equal(side_plan.assembly_axis(order,1), [1.,0.,0.])
    for i, offset in ((0,[0.,.001,0.]),(1,[.001,0.,0.]),(1,[np.inf,0.,0.]),(1,[0.])):
        with pytest.raises(ValueError, match="transverse"):
            side_plan.transfer(order, np.array(order["seat"]), np.array(order["supply"]),
                               i, insertion_offset=offset)


@pytest.mark.parametrize("method", ["stable","midpoint"])
@pytest.mark.parametrize("fit", [True,False])
def test_no_change_to_measurement_pick_or_removal(monkeypatch, method, fit):
    case = high_lamp.make_case("I3", 2101)
    seen = []
    shift = np.array([0., -.0002, .0025]) if fit else None
    def calculate(model, image, decision, axis):
        assert model is None and image == {"sensor":True}
        np.testing.assert_equal(axis, [1.,0.,0.])
        seen.append(dict(decision))
        return shift, dict(method=insertion.METHOD, fit=fit,
                           tool_offset_m=shift.tolist() if fit else None)
    monkeypatch.setattr(insertion, "observed_correction", calculate)

    for index, source in enumerate(("seat","supply")):
        point = np.array(case[source])
        def pick(model, image, policy, view, direction):
            assert method == policy and image == {"sensor":True}
            return dict(center=point, yaw=0., width=.04, diagnostics={"approach_world":[0.,0.,-1.]}), None
        monkeypatch.setattr(cloud_execution,"side",pick)
        view = point+[0.,0.,.22]
        routes, receipts = [], []
        for use_alignment in (False,True):
            log = {}
            receipts.append(log)
            _, refusal = cloud_execution.after_observation(
                None, case, {}, index, method, routes.append, view, {"sensor":True}, log, 0, align=use_alignment)
            assert refusal is None
        assert len(seen) == index
        base, tested = routes
        assert "insertion" not in receipts[0]["decision"]["diagnostics"]
        observed = receipts[1]["decision"]["diagnostics"]
        assert ("insertion" in observed) == bool(index)
        if not index or not fit:
            np.testing.assert_array_equal(base.tcp, tested.tcp)
        else:
            assert observed["insertion"]["tool_offset_m"] == shift.tolist()
            np.testing.assert_array_equal(base.tcp[base.phases=="pick"], tested.tcp[tested.phases=="pick"])
            diff = tested.tcp[tested.segments=="insert"][-1] - base.tcp[base.segments=="insert"][-1]
            np.testing.assert_allclose(diff,shift,atol=1.e-10)
