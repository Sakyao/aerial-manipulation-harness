"""Synthetic traces and USD structure checks only. No Isaac Lab results."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import benchmark as bench, high_lamp as high, high_score
from ambench_harness.x650 import cloud_execution, side_plan as plan
from ambench_harness.x650.model import X650Model
from scripts import x650_benchmark as batch


@pytest.mark.parametrize("job", high.ORDERS)
def test_physics_is_separate_from_review(job, tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics
    from ambench_harness.x650 import lamp_preview as preview
    case = high.make_case(job, 1401)
    original = preview.build(case["preview_order"])
    assert original.GetDefaultPrim().GetCustomDataByKey("previewOnly")
    assert not any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in original.Traverse())
    path, scene = high.compose(case, tmp_path)
    stage = Usd.Stage.Open(str(path))
    assert not stage.GetDefaultPrim().GetCustomDataByKey("previewOnly")
    assert {p.GetName() for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)} == set(case["objects"])
    assert not any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse())
    for key in case["objects"]:
        p = stage.GetPrimAtPath("/World/"+key)
        assert p.GetChild("Pin0").HasAPI(UsdPhysics.CollisionAPI)
        assert p.GetChild("GlobeContact").HasAPI(UsdPhysics.CollisionAPI)
    (tmp_path/"case.json").write_text(json.dumps(case))
    (tmp_path/"scene.json").write_text(json.dumps(scene))
    assert high.evidence(tmp_path, job, 1401)["version"] == high.VERSION
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError):
        high.evidence(tmp_path, job, 1401)


@pytest.mark.parametrize("job", batch.JOBS)
def test_launch_identity(job):
    original = batch.PROTOCOL, plan.posture, high.make_case
    with bench.audit_context("geometry") as api:
        cmd = api._command(dict(kit_root="k", arc_solver="s", video="all"), "test", job, 1301)
        assert cmd[3:6] == [bench.MODULE, "_worker", "geometry"]
        assert api.PROTOCOL["industry"] == high.VERSION and api.PROTOCOL["retries"] == 0
        assert "nominal" not in cmd and "stable" in cmd
        with bench.scene(job, "geometry"):
            if job in high.ORDERS:
                case = high.make_case(job, 1301)
                assert plan.targets(case) == ["/World/"+name for name in high.ORDERS[job]]
                assert case["seat"][2] == 3.05
    assert original == (batch.PROTOCOL, plan.posture, high.make_case)


def synthetic(job):
    case = high.make_case(job, 1401)
    pieces, last = [], None
    with high.installed("geometry"):
        model = X650Model("tilt")
        _, arm = plan.posture(model)
        rot = Rotation.from_matrix(model.fk(arm=arm)["gripper_tcp_link"][:3, :3])
        for i, name in enumerate(plan.targets(case)):
            if i:
                pieces.append(plan.access(case, case, i, last))
            view, point = plan.station(case, case, i), plan.nominal_pick(case, case, i)
            grasp = dict(center=point, yaw=0., diagnostics=dict(approach_world=[0., 0., -1.]))
            pickup = cloud_execution.side_pickup(view, grasp, plan.withdrawal_direction(case, i))
            path = plan.transfer(case, view, point, i, pickup=pickup)
            assert np.array_equal(pickup.finish().tcp, path.tcp)
            assert np.max(np.linalg.norm(path.velocity, axis=1)) <= .15001
            last = path.tcp[-1]
            pieces.append(path)
    xyz = np.vstack([p.tcp for p in pieces])
    t = np.arange(len(xyz))/120
    gap = np.maximum(.0193, np.concatenate([p.grip for p in pieces]))
    args = dict(case=case, tcp=np.c_[xyz, np.tile(rot.as_quat(), (len(t), 1))],
                t=t, fingers=np.c_[gap, gap], old_lamp=None, new_lamp=None)
    edges = np.flatnonzero(np.diff(np.r_[False, gap <= .0193, False]))
    for key, (i, j) in zip(case["objects"], edges.reshape(-1, 2), strict=True):
        obj = np.tile([*case["objects"][key], 0., 0., 0., 1.], (len(t), 1))
        obj[i:j, :3] = xyz[i:j]
        obj[j:, :3] = case["recycle" if key == "old_lamp" else "seat"]
        args[key] = obj
    return args


@pytest.mark.parametrize("job", high.ORDERS)
def test_synthetic_sequence(job):
    args = synthetic(job)
    result = high_score.evaluate(**args)
    assert result["success"], result
    assert len(result["stages"]) == 4*len(high.ORDERS[job])
    if job == "I3":
        args["old_lamp"][-1, 1] += .025
        assert high_score.evaluate(**args)["outcome"] == "old_disturbed_after_release"
    if job == "I2":
        args["new_lamp"][-120:, 0] -= .006
        assert not high_score.evaluate(**args)["success"]


def test_grip_is_not_inferred_from_extraction():
    args = synthetic("I2")
    # Object follows the tool for the entire transfer but is grasped off-centre.
    args["tcp"][:, 0] -= .016
    assert high_score.evaluate(**args)["outcome"] == "new_no_grip"


def test_no_autonomous_continuation_after_first_failure():
    from ambench_harness.x650 import side_score
    args = synthetic("I3")
    args["tcp"][:, 0] -= .024
    verdict = high_score.evaluate(**args)
    assert not side_score.boundary_passed(args["case"], verdict)
    assert verdict["stages"]["old_grasp"] is False
    assert verdict["stages"]["new_grasp"] is None


def test_lamp_approach_and_heading():
    case = high.make_case("I3", 1501)
    with high.installed("geometry"):
        view = plan.station(case, case, 0)
        point = np.asarray(case["seat"])
        grasp = dict(center=point, yaw=.08, diagnostics=dict(approach_world=[0., 0., -1.]))
        pickup = cloud_execution.side_pickup(view, grasp, plan.withdrawal_direction(case, 0))
        prefix = pickup.finish()
        assert np.allclose(prefix.tcp[prefix.segments == "enter"][0], point+[0, 0, .14])
        assert np.allclose(prefix.tcp[-1], point+[-.14, 0, 0])
        full = plan.transfer(case, view, point, 0, pickup=pickup)
        assert np.array_equal(full.tcp[:len(prefix)], prefix.tcp)
        assert np.array_equal(full.heading[:len(prefix)], prefix.heading)
        assert full.heading[-1] == 0.
        transition = plan.access(case, case, 1, full.tcp[-1])
        assert np.allclose(transition.tcp[0], full.tcp[-1])
        assert np.allclose(transition.tcp[-1], plan.station(case, case, 1))


def test_privileged_expert_cannot_be_registered_as_a_measured_method(tmp_path):
    from scripts import x650_parallel
    args = ["--gpu","0","--jobs","I1","I2","I3","--seed","1501","--kit-roots",str(tmp_path/"k"),
            "--output",str(tmp_path/"out"),"--arc-solver",str(tmp_path/"s"),"--dry-run"]
    with pytest.raises(SystemExit):
        x650_parallel.main(args + ["--methods","expert"])
    assert x650_parallel.main(args) == 0
    assert not (tmp_path/"out").exists()
