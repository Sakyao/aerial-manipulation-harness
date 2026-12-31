"""Synthetic traces and USD structure checks only. No Isaac Lab results."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import benchmark_high as bench, high_lamp as high, high_score
from ambench_harness.x650 import cloud_execution, side_plan as plan, lamp
from ambench_harness.x650.model import X650Model
from scripts import x650_benchmark as batch


@pytest.mark.parametrize("job", high.ORDERS)
def test_physics_is_separate_from_review(job, tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics
    from ambench_harness.x650 import lamp_v6 as preview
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
    original = batch.PROTOCOL, plan.posture, lamp.make_case
    with bench.audit_context("geometry") as api:
        cmd = api._command(dict(kit_root="k", arc_solver="s", video="all"), "test", job, 1301)
        assert cmd[3:6] == [bench.MODULE, "_worker", "geometry"]
        assert api.PROTOCOL["industry"] == high.VERSION and api.PROTOCOL["retries"] == 0
        assert "nominal" not in cmd and "cloud" in cmd
        with bench.scene(job, "geometry"):
            if job in high.ORDERS:
                case = lamp.make_case(job, 1301)
                assert plan.targets(case) == ["/World/"+name for name in high.ORDERS[job]]
                assert case["seat"][2] == 3.05
    assert original == (batch.PROTOCOL, plan.posture, lamp.make_case)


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


def test_separate_expert_and_measured_protocols(tmp_path):
    from scripts import x650_parallel
    params = ["--gpu","0","--jobs","I1","I2","I3","--seed","1401","--kit-roots",str(tmp_path/"k"),
              "--output",str(tmp_path/"out"),"--arc-solver",str(tmp_path/"s"),"--dry-run"]
    with pytest.raises(SystemExit):
        x650_parallel.main(params+["--edition","v5","--methods","expert"])
    with pytest.raises(SystemExit):
        x650_parallel.main(params+["--edition","high","--methods","expert","geometry"])
    assert x650_parallel.main(params+["--edition","high","--methods","expert"]) == 0
    with bench.audit_context("expert") as api:
        cmd = api._command(dict(kit_root="k", arc_solver="s", video="all"), "test", "I3", 1401)
        assert "nominal" in cmd and "cloud" not in cmd
        assert api.PROTOCOL["observation_policy"] == "privileged_reference"
        assert api.PROTOCOL["version"] != bench.VERSIONS["geometry"]


def test_offline_offset_summary_preserves_failure(tmp_path):
    from scripts.x650_lamp_drift import rows
    d = tmp_path/"I2-1401"
    d.mkdir()
    args = synthetic("I2")
    args["tcp"][:, 0] -= .016
    result = high_score.evaluate(**args)
    case = args["case"]
    case["arm_init_deg"] = np.rad2deg(high.posture(X650Model("tilt"))[1]).tolist()
    result.update(seed=case["seed"], engine="isaac_lab_physx", task_version=case["version"], retries=0)
    record = dict(verified=True, outcome=result["outcome"], seed=case["seed"])
    audit = dict(verified=True, protocol=dict(version="synthetic"), jobs={"I2":[record]})
    (tmp_path/"audit.json").write_text(json.dumps(audit))
    (d/"result.json").write_text(json.dumps(result))
    (d/"case.json").write_text(json.dumps(case))
    (d/"observations.json").write_text(json.dumps([dict(tick=0,target="/World/new_lamp")]))
    n = len(args["t"])
    names = np.full(n, "carry", dtype="<U10")
    names[:1000] = "pick"
    close = np.flatnonzero(args["fingers"][:, 0] <= .0193)
    names[close[0]:close[0]+8] = "close"
    names[close[-1]+1:] = "open"
    phase = np.where(np.arange(n) <= int(.25*n), "pick", "carry")
    phase[close[-1]+1:] = "open"
    np.savez(d/"states.npz", cycle=np.zeros(n, dtype=int), segment=names, phase=phase, heading=np.zeros(n),
             base=args["tcp"], **{k:args[k] for k in ("t","tcp","fingers","new_lamp")})
    row, = rows(d)
    assert row["offset_close_mm"] == pytest.approx(16.)
    assert row["grasp"] is False and row["outcome"] == "new_no_grip"
    assert row["gate_mm"] == 11
    assert row["peak_tool_tracking_error_deg"] == 0
