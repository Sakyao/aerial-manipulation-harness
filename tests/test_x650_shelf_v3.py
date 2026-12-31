"""Synthetic depth, USD fixtures, references and scoring. No flight claims."""
import json

import numpy as np
import pytest

from ambench_harness.unified import missions
from ambench_harness.x650 import check_side, mask_study, shelf_v3 as shelf, side_plan as plan
from ambench_harness.x650 import side_policy, side_score, side_trial, side_vision, workcell
from ambench_harness.x650.model import X650Model


def _fixture(job, seed=1101):
    case = side_trial.make_case(job, seed)
    name = case["target"]
    loc = np.array(case["layout"]["meat_can"][:3]) + [0., 0., shelf.SIZE[2]/2+.002]
    return case, dict(seed=seed, objects={name: loc}, sizes={name: list(shelf.SIZE)},
                      anchors={name: [0., 0., 0.]}, rotations={name: [1., 0., 0., 0.]},
                      nominal_quat=[1., 0., 0., 0.], receiver=case["receiver"], destination=case["destination"])


@pytest.mark.parametrize("job", shelf.JOBS)
def test_context_preserves_old_cases_and_uses_same_physical_task_for_both_methods(job):
    previous = side_trial.make_case(job, 1101)
    assert previous["task"] == "cabinet_can" and previous["destination"][0] == 2.455
    old = (missions.JOBS, plan.transfer, side_vision.evaluate)
    with shelf.installed("geometry"):
        case, _ = _fixture(job)
        assert case["target"] == shelf.TARGET and "meat can" in case["instruction"]
        assert case["destination"] == [2.325, -.78, .932]
        assert case["layout"]["meat_can"] == previous["layout"]["cabinet_can"][:3]+[0.]
        assert case.get("initial_open_m") == previous.get("initial_open_m")
        assert missions.order_for(case).half_side == missions.order_for(previous).half_side
        assert side_trial.make_case("A2", 1101)["task"] == "lemon"
    with mask_study.installed(), shelf.installed("mask"):
        assert side_trial.make_case(job, 1101) == case
    assert (missions.JOBS, plan.transfer, side_vision.evaluate) == old
    assert side_trial.make_case(job, 1101) == previous


@pytest.mark.parametrize("job", shelf.JOBS)
def test_reference_clearance_and_budgets(job):
    hand = side_vision.calibrated_hand(X650Model("tilt"))
    half = np.array(shelf.SIZE)/2
    assert (hand.aperture(1.)-2*half[1])/2 > side_vision.CLEARANCE
    assert half[0] < missions.CAN_X-missions.SHELF_FRONT
    assert -half[0] > shelf.BIAS[0]+hand.palm[1, 0]+hand.tip_offset[0]+side_vision.CLEARANCE
    assert shelf.RELEASE[1]+hand.palm[0, 2] > missions.MEAT_SHELF[-1]+.015
    with shelf.installed("geometry"):
        for seed in range(1101, 1111):
            case, report = _fixture(job, seed)
            home = plan.start(case, report)
            access = plan.access(case, report, 0, home)
            if job == "K3":
                assert len(access) <= case["access_budget_s"]*plan.HZ
                home = access.tcp[-1]
            point = plan.nominal_pick(case, report, 0)
            route = plan.transfer(case, home, point)
            release = route.tcp[route.phases == "open"][0]-shelf.BIAS
            np.testing.assert_allclose(release, np.array(case["destination"])+[0., 0., half[2]+.005])
            assert np.count_nonzero(route.phases == "pick") <= 18*plan.HZ
            assert np.count_nonzero(route.phases != "pick") < case["carry_budget_s"]*plan.HZ
            assert np.count_nonzero(np.diff((route.grip < .02).astype(int)) > 0) == 1


@pytest.mark.parametrize("job", shelf.JOBS)
def test_usd_receives_k1_reference_and_v3_destination(tmp_path, monkeypatch, job):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    # Test-only external reference. The product composes the actual AIR-VLA prim.
    asset = tmp_path/"amg_generated"/"manipulation_room.usda"
    asset.parent.mkdir()
    stage = Usd.Stage.CreateNew(str(asset))
    prim = UsdGeom.Cube.Define(stage, shelf.TARGET)
    prim.CreateSizeAttr(1.)
    prim.AddScaleOp().Set(Gf.Vec3f(*shelf.SIZE))
    UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
    UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
    stage.GetRootLayer().Save()
    (tmp_path/"environments").mkdir()
    (tmp_path/"environments"/"manipulation_room.usd").touch()
    monkeypatch.setenv("AIRVLA_ROOT", str(tmp_path))
    with shelf.installed("geometry"):
        case = side_trial.make_case(job, 1101)
        layer, report = workcell.compose_native(case, tmp_path)
        side_trial.save_json(tmp_path/"case.json", case)
        side_trial.save_json(tmp_path/"scene.json", report)
        evidence = shelf.evidence(tmp_path, job, 1101)
        assert evidence["sliding_door"] == (job == "K3")
        assert evidence["target"] == shelf.TARGET
        assert report["destination"] == list(missions.MEAT_SHELF[3])
        with pytest.raises((OSError, ValueError)):
            shelf.evidence(tmp_path, job, 1102)
        layer.write_text(layer.read_text().replace("2.325, -0.78, 0.926", "2.455, -0.78, 0.926"))
        with pytest.raises((OSError, ValueError)):
            shelf.evidence(tmp_path, job, 1101)


def exposure(model, center):
    """Synthetic rounded package, in front of an unobstructed wall."""
    f = 384*19.6/20.955
    k = np.array([[f, 0., 192.], [0., f, 192.], [0., 0., 1.]])
    fk = model.fk(grip=.031)
    pose = np.linalg.inv(fk["gripper_tcp_link"]) @ fk["wrist_camera_optical_link"]
    y, x = np.indices((384, 384))
    rays = np.stack([x, y, np.ones_like(x)], axis=2) @ np.linalg.inv(k).T @ pose[:3, :3].T
    origin = pose[:3, 3]-center
    # Capsule-like body. A flat central section allows the sidewall fit and
    # two rounded shoulders curve into the parallel long edges.
    a, b = .048, .026
    r = .017
    hit = np.full((384, 384), np.inf)
    for h, w in ((a, b-r), (a-r, b)):
        half = np.array([h, w, .039])
        near, far = (-half-origin)/rays, (half-origin)/rays
        lo, hi = np.minimum(near, far).max(axis=2), np.maximum(near, far).min(axis=2)
        hit = np.minimum(hit, np.where(lo <= hi, lo, np.inf))
    for side in (-1, 1):
        offset = origin[:2] + [a-r, side*(b-r)]
        d = rays[:, :, :2]
        qa = np.sum(d*d, axis=2)
        qb = d @ offset
        delta = qb*qb-qa*(offset @ offset-r*r)
        t = (-qb-np.sqrt(np.maximum(delta, 0)))/qa
        valid = (delta > 0) & (abs(origin[2]+t*rays[:, :, 2]) < .04177)
        hit = np.minimum(hit, np.where(valid, t, np.inf))
    # Raised rolled rim is visible above the recessed lid.
    for side in (-1, 1):
        half = np.array([.0015, .016, .002])
        rel = origin + [.0493*side, 0., -.03977]
        near, far = (-half-rel)/rays, (half-rel)/rays
        lo, hi = np.minimum(near, far).max(axis=2), np.maximum(near, far).min(axis=2)
        hit = np.minimum(hit, np.where(lo <= hi, lo, np.inf))
    mask = np.isfinite(hit)
    return dict(depth=np.where(mask, hit, .9), mask=mask, K=k, camera_to_world=pose)


@pytest.mark.parametrize("method", ["geometry", "mask"])
def test_perception_requires_both_sides_and_free_rays(method):
    model = X650Model("tilt")
    center = np.array([.425, -.02, -.040])
    frame = exposure(model, center)
    with shelf.installed(method):
        out = side_vision.evaluate(model, frame, shape="can")
        np.testing.assert_allclose(out["center"], center+shelf.BIAS, atol=.002)
        info = out["diagnostics"]
        assert info["fit"] == ("mask_midpoint_v1" if method == "mask" else "meat_can_sidewall")
        assert info["support_source"] == "measured_bilateral"
        assert info["bilateral_pairs"] >= 3 and info["finger_evidence"]["unknown"] == 0
        json.dumps(info, allow_nan=False)
        frame["depth"][~frame["mask"]] = 0.
        with pytest.raises(ValueError, match="unknown_finger_volume"):
            side_vision.evaluate(model, frame, shape="can")
        # An unsafe candidate must stop with the hand open, without a second try.
        case, report = _fixture("K2")
        moves, records = [], []
        def observe(i, name, second):
            records.append((name, second))
            return frame, {}
        end, reason = side_policy.cycle(model, case, report, 0, "adaptive", moves.append, observe)
        assert end is None and "unknown_finger_volume" in reason
        assert records == [(shelf.TARGET, False)] and np.all(moves[0].grip == plan.OPEN)


@pytest.mark.parametrize("method", ["geometry", "mask"])
def test_k3_rebuilds_grasp_from_wrist_after_the_push(method, tmp_path):
    model = X650Model("tilt")
    offset, arm = plan.posture(model)
    with shelf.installed(method):
        case, report = _fixture("K3")
        first = plan.access(case, report, 0, plan.start(case, report))
        frame = exposure(model, report["objects"][shelf.TARGET]-first.tcp[-1]-[0., 0., .002])
        frame["camera_to_world"][:3, 3] += first.tcp[-1]
        np.savez(tmp_path/"wrist_1.npz", **frame, frame=1)
        record = dict(tick=len(first), target=shelf.TARGET, mask_pixels=int(frame["mask"].sum()))
        paths = [first]
        _, refusal = side_policy.cycle(model, case, report, 0, "adaptive", paths.append,
                                       lambda *_: (frame, record))
        assert refusal is None and len(paths) == 2
        side_trial.save_json(tmp_path/"observations.json", [record])
        n = sum(map(len, paths))
        data = dict(cycle=np.zeros(n, int), phase=np.concatenate([p.phases for p in paths]),
                    segment=np.concatenate([p.segments for p in paths]),
                    reference=np.vstack([np.column_stack((p.tcp, p.grip)) for p in paths]),
                    velocity=np.vstack([p.velocity for p in paths]), heading=np.zeros(n),
                    base_velocity=np.vstack([p.base(offset)[1] for p in paths]),
                    base=np.tile(np.r_[first.tcp[-1]-offset, 0., 0., 0., 1.], (n, 1)),
                    arm=np.tile(arm, (n, 1)), SlidingDoor=np.tile(missions.door_origin(.48), (n, 1)))
        args = (model, case, report, data, tmp_path, "adaptive", True)
        seen, refusal = check_side._verify_route(*args)
        assert refusal is None and seen[0]["selection_error_mm"] < 2.
        data["reference"][-1, 0] += .010
        with pytest.raises(ValueError, match="TCP references"):
            check_side._verify_route(*args)


def test_replay_rejects_stationary_or_misplaced_payload_despite_commanded_route():
    with shelf.installed("geometry"):
        case, report = _fixture("K2")
        point = plan.nominal_pick(case, report, 0)
        path = plan.transfer(case, plan.start(case, report), point)
        n = len(path)
        def pose(xyz):
            return np.column_stack((xyz, np.tile([0., 0., 0., 1.], (n, 1))))
        loc = np.tile(point-shelf.BIAS, (n, 1))
        measured = np.maximum(path.grip, .025)
        data = dict(t=np.arange(n)/plan.HZ, tcp=pose(path.tcp), base=pose(path.tcp-[.65, 0., -.15]),
                    fingers=np.column_stack((measured, measured)), phase=path.phases, cycle=np.zeros(n, int),
                    meat_can=pose(loc))
        assert not side_score.score(case, report, data)["grasps"]
        start = np.flatnonzero(path.segments == "extract")[0]
        opened = np.flatnonzero(path.segments == "open")[0]
        loc[start:opened] = path.tcp[start:opened]-shelf.BIAS
        loc[opened:] = np.array(case["destination"])+[0., 0., shelf.SIZE[2]/2]
        data["meat_can"] = pose(loc)
        passed = side_score.score(case, report, data)
        assert passed["success"] and passed["grasps"] == 1
        # Old 2.455 m tray location would leave part of this package over the new edge.
        data["meat_can"][opened:, 0] = 2.455
        wrong = side_score.score(case, report, data)
        assert wrong["grasps"] == 1 and not wrong["success"]
