"""V4 workshop rendering geometry, offline protocol and nominal line-of-sight checks."""
from itertools import product
import json

import numpy as np
import pytest

from ambench_harness.x650 import (
    benchmark_v4 as benchmark, lamp, lamp_v3, lamp_v4 as room, side_clearance as clearance,
    side_plan as plan, side_trial,
)
from ambench_harness.x650.model import X650Model


def _route(case):
    view = plan.start(case, case)
    for i, _ in enumerate(plan.targets(case)):
        access = plan.access(case, case, i, view)
        if access is not None:
            yield access
        route = plan.transfer(case, plan.station(case, case, i), plan.nominal_pick(case, case, i), i)
        yield route
        view = route.tcp[-1]


@pytest.mark.parametrize("method", ["mask", "geometry"])
def test_workshop_keeps_legacy_motion_and_restores_adapter(method):
    original = lamp.make_case, plan.JOBS, plan._lamp
    for job in room.JOBS:
        with lamp_v3.installed(method):
            old = dict(side_trial.make_case(job, 1101), station_jitter=True)
            expected = list(_route(old))
        with benchmark.scene(job, method):
            case = dict(side_trial.make_case(job, 1101), station_jitter=True)
            assert case["version"] == "lamp-v4"
            assert all(case[k] == old[k] for k in old if k not in ("overview", "scene", "version"))
            for a, b in zip(_route(case), expected, strict=True):
                for field in ("tcp", "grip", "heading", "segments", "phases"):
                    np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    assert (lamp.make_case, plan.JOBS, plan._lamp) == original


def _physics(stage):
    from pxr import UsdPhysics

    for p in stage.Traverse():
        if any(p.HasAPI(kind) for kind in (UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI)):
            yield str(p.GetPath()), p.GetTypeName(), {
                a.GetName(): str(a.Get()) for a in p.GetAttributes()
                if a.GetName().startswith(("physics:", "xformOp:")) or
                a.GetName() in ("size", "height", "radius", "axis", "xformOpOrder")}


def test_one_room_with_unchanged_physics_and_verified_materials(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd
    from ambench_harness.x650 import lamp_asset

    digests = []
    for job in room.JOBS:
        folder = tmp_path/job
        case = dict(room.make_case(job, 1101), station_jitter=True)
        old = lamp_asset.build(lamp_v3.make_case(job, 1101))
        path, report = room.compose(case, folder)
        (folder/"case.json").write_text(json.dumps(dict(case, platform="x650_tilt")))
        (folder/"scene.json").write_text(json.dumps(report))
        evidence = benchmark._evidence(folder, job, 1101, "geometry")
        digests.append(evidence["layer_sha256"])
        assert len(evidence["workstation"]["textures_sha256"]) == 14
        stage = Usd.Stage.Open(str(path))
        rebuilt = clearance._stage(dict(case, platform="x650_tilt"), report)
        assert dict((k, (t, a)) for k, t, a in _physics(stage)) == dict(
            (k, (t, a)) for k, t, a in _physics(old))
        assert list(_physics(rebuilt)) == list(_physics(old))
        for name in ("Daylight", "Softbox", "Skylight", "Looks/oak", "Looks/brick", "Looks/siding"):
            assert stage.GetPrimAtPath("/World/"+name)
    assert digests[0] == digests[1] != digests[2]
    report["textures_sha256"].popitem()
    for file in (path.with_suffix(".json"), folder/"scene.json"):
        file.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="texture"):
        room.evidence(folder, job, 1101)


def test_station_sightlines_and_nominal_airframe_projection():
    pytest.importorskip("pxr")
    from pxr import UsdGeom
    from ambench_harness.unified.check import frame_fraction

    with room.installed("geometry"):
        case = dict(room.make_case("I3", 1201), station_jitter=True)
        routes = list(_route(case))
    view = case["overview"]
    eye = np.array(view["eye"])
    assert np.all((np.array(view["focus"])-eye)*[1, 1, -1] > 0)
    stage = room.build(case)
    bounds = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
    points = np.array([case[k] for k in ("supply", "recycle", "socket")])
    assert frame_fraction(view, points) < .7
    for p in stage.GetPrimAtPath("/World/Set").GetChildren():
        if UsdGeom.Imageable(p).ComputeVisibility() == "invisible":
            continue
        box = bounds.ComputeWorldBound(p).ComputeAlignedRange()
        lo = (np.array(box.GetMin())-eye)/(points-eye)
        hi = (np.array(box.GetMax())-eye)/(points-eye)
        enter = np.maximum(np.minimum(lo, hi).max(axis=1), 0.)
        leave = np.minimum(np.maximum(lo, hi).min(axis=1), 1.)
        assert (enter >= leave).all(), str(p.GetPath())

    # Level, ideal tracking. Use each collision primitive's eight bounding corners.
    model = X650Model("tilt")
    offset, arm = plan.posture(model)
    tcp = np.concatenate([r.tcp for r in routes])[::12]
    grip = np.concatenate([r.grip for r in routes])[::12]
    n = len(tcp)
    data = dict(t=np.arange(n)/10., base=np.c_[tcp-offset, np.tile([0., 0., 0., 1.], (n, 1))],
                arm=np.tile(arm, (n, 1)), tilt=np.zeros((n, 4)), fingers=np.c_[grip, grip])
    signs = np.array(list(product((-1., 1.), repeat=3)))
    for link in clearance._robot(model, clearance._links(model, data)):
        center, half = link.bounds()
        corners = center[:, None, :]+half[:, None, :]*signs
        assert frame_fraction(view, corners.reshape(-1, 3)) < .9
        if link.group == "rotor":
            # Axis-aligned rotor swept disk when the airframe is level.
            delta = points-eye
            target_to_hub = center[0]-tcp[0]
            t = 1.+target_to_hub[2]/delta[:, 2]
            gap = np.linalg.norm((eye+t[:, None]*delta-points-target_to_hub)[:, :2], axis=1)
            assert np.all((t > 1.) | (t < 0.) | (gap > link.size[0]+.025))
