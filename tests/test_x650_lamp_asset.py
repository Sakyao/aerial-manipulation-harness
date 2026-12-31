"""USD topology and local screening, separate from Isaac Lab flight evidence."""
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ambench_harness.x650 import lamp

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics


@pytest.mark.parametrize("job", lamp.JOBS)
def test_portable_usda_contains_only_unconstrained_modules(tmp_path, job):
    case = lamp.make_case(job, 17)
    path, result = lamp.compose(case, tmp_path)
    assert result == case == json.loads(path.with_suffix(".json").read_text())
    stage = Usd.Stage.Open(str(path))
    assert stage.GetDefaultPrim().GetPath() == "/World"
    assert UsdGeom.GetStageMetersPerUnit(stage) == UsdPhysics.GetStageKilogramsPerUnit(stage) == 1.
    assert UsdGeom.GetStageUpAxis(stage) == "Z" and not stage.GetRootLayer().GetExternalReferences()
    assert not any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse())
    dynamic = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    expected = {"new_lamp", "old_lamp"} if job == "I3" else {"new_lamp"}
    assert {p.GetName() for p in dynamic} == expected
    for part in dynamic:
        assert not UsdPhysics.RigidBodyAPI(part).GetKinematicEnabledAttr().Get()
        assert UsdPhysics.MassAPI(part).GetMassAttr().Get() == pytest.approx(.085)
        xyz = UsdGeom.Xformable(part).ComputeLocalToWorldTransform(0).ExtractTranslation()
        assert np.allclose(xyz, case["objects"][part.GetName()])
    with pytest.raises(FileExistsError):
        lamp.compose(case, tmp_path)


@pytest.fixture(scope="module")
def shapes():
    from ambench_harness.x650.lamp_asset import build
    case = lamp.make_case("I3")
    stage = build(case)
    cache = UsdGeom.BBoxCache(0, ["default", "render"])
    fixtures, module = {}, {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            center, half = np.array([bounds.GetMidpoint(), bounds.GetSize()/2])
            if prim.GetParent().GetName() == "Set":
                fixtures[prim.GetName()] = center, half
            if prim.GetParent().GetName() == "new_lamp":
                module[prim.GetName()] = center-case["objects"]["new_lamp"], half
    return fixtures, module


@pytest.mark.parametrize("at", [lamp.SUPPLY, lamp.RECYCLE, lamp.SEAT])
@pytest.mark.parametrize("fly", [True, False])
def test_horizontal_open_approach(shapes, at, fly):
    from ambench_harness.x650 import side_reach as reach

    model = reach.X650Model("tilt")
    fixtures, module = shapes
    pre = np.subtract(at, [.120, 0., 0.])
    base = pre-reach._dock(model)-[.015, 0., 0.] if fly else at-reach._dock(model)
    _, frames, bases = reach._segment(model, pre, at, base, 3., fly=fly, grip=.031)
    # The standard screen encloses the whole closing stroke for fixed obstacles.
    assert reach._screen(model, frames, bases, fixtures)["min_axis_gap_m"] >= .01169
    gaps = {}
    for name, center, half in reach._envelopes(model, frames, bases):
        if name.startswith("gripper_finger"):
            # Against the module, restore the actual open pad from its outer edge.
            inner = model.opening(.031)/2
            center[:, 1] += (1 if "left" in name else -1)*(inner+half[:, 1])/2
            half[:, 1] = (half[:, 1]-inner)/2
        gap = min(np.max(np.abs(center-at-c)-half-h, axis=1).min() for c, h in module.values())
        gaps[name] = min(gap, gaps.get(name, np.inf))
    assert min(gaps.values()) >= .00674
    assert gaps["gripper_finger_left"] == pytest.approx(.0097)
    assert gaps["gripper_finger_right"] == pytest.approx(.0097)
    assert gaps["gemini305_col"] >= .01324
    assert gaps["wrist_body_col"] == pytest.approx(.00675)


def test_three_mm_unload_leaves_reversible_horizontal_channel(shapes):
    fixtures, module = shapes
    points = np.tile(lamp.SEAT, (121, 1))
    points[:, 0] -= np.linspace(.120, 0., 121)
    points[:, 2] += .003

    def clearance(centres):
        return min(np.max(np.abs(centres+c-p)-h-r, axis=1).min()
                   for c, h in module.values() for p, r in fixtures.values())

    assert clearance(points) == pytest.approx(.003)
    assert clearance(points+[0., .009, 0.]) < 0.  # The tongue strikes a jamb.


def _support_model(shapes, pos):
    """Mirror the USD boxes, X bezel and sphere in MuJoCo for a gravity-only check."""
    mj = pytest.importorskip("mujoco")
    fixtures, module = shapes
    root = ET.Element("mujoco")
    ET.SubElement(root, "option", timestep=".001")
    world = ET.SubElement(root, "worldbody")

    def vec(v):
        return " ".join(map(str, v))

    # The only supporting surfaces are axis-aligned cuboids.
    for name, (xyz, half) in fixtures.items():
        if name.startswith(("SupplyFork", "ReturnTray", "Tray", "Shelf", "Jamb", "Lintel", "Backstop")):
            ET.SubElement(world, "geom", type="box", pos=vec(xyz), size=vec(half))
    body = ET.SubElement(world, "body", pos=vec(pos))
    ET.SubElement(body, "freejoint")
    assert set(module) == {"InsulatedGrip", "ContactTongue", "FrostedLens", "Bezel"}
    for name, (xyz, half) in module.items():
        if name == "FrostedLens":
            ET.SubElement(body, "geom", type="sphere", pos=vec(xyz), size=str(half[0]))
        elif name == "Bezel":
            ET.SubElement(body, "geom", type="cylinder", pos=vec(xyz), size=vec(half[[1, 0]]), euler="0 90 0")
        else:
            ET.SubElement(body, "geom", type="box", pos=vec(xyz), size=vec(half))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    mj.mj_setTotalmass(model, lamp.MASS)
    data = mj.MjData(model)
    mj.mj_setConst(model, data)
    return mj, model, data


@pytest.mark.parametrize("target", [lamp.SUPPLY, lamp.RECYCLE, lamp.SEAT])
def test_free_support_for_two_seconds(shapes, target):
    mj, model, data = _support_model(shapes, np.add(target, [0., 0., .001]))
    mj.mj_step(model, data, nstep=2000)
    assert np.linalg.norm(data.qpos[:3]-target) < .001
    assert np.linalg.norm(data.qvel) < .001 and data.ncon > 0


def test_without_support_lamp_falls(shapes):
    mj, model, data = _support_model(shapes, [-.34, 0., 2.4])
    mj.mj_step(model, data, nstep=250)
    assert data.qpos[2] < 2.1 and data.ncon == 0
