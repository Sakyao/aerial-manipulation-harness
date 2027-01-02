"""Synthetic geometry and timing checks. No simulator or historical data required."""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.diagnostics import x650_fruit_geometry as audit


NAME = "/World/lemon"
VERTICES = np.asarray(list(product((-.030, .030), (-.025, .025), (-.025, .025))))
SIZE = [.080, .120, .050]
HAND = SimpleNamespace(open_width=.062, tip_offset=np.zeros(3))


def _fixture(y=-.125, z=.025, n=80):
    center = np.asarray(audit.DEST)+[0, y, z]
    scene = dict(anchors={NAME:[0., 0., 0.]}, rotations={NAME:[1., 0., 0., 0.]},
                 sizes={NAME:SIZE}, support_vertices={NAME:VERTICES.tolist()})
    count = n+80
    obj = np.tile(np.r_[center, 0., 0., 0., 1.], (count, 1))
    tcp = obj.copy()
    tcp[n:, 0] -= .3
    data = dict(lemon=obj, tcp=tcp, fingers=np.full((count, 2), .031),
                phase=np.array(["open"]*n + ["retreat"]*80))
    trial = dict(target=NAME, start_tick=0, stop_tick=count, success=False, outcome="outside_bin",
                 dropped_in_transit=False, disturbed_on_retreat=False, protected_fruit_moved=[],
                 continuous_hold_s=1., max_extraction_m=.15, clearance_m=audit.HALF-abs(y)-SIZE[1]/2,
                 stages=dict(grasp=True, transport=True, release=True, place=False, retreat=None))
    return scene, data, trial


def test_rotation_and_asymmetric_wall_distance():
    v = VERTICES.copy()
    v[:, 0] += .01
    f = audit._geometry(np.array(audit.DEST)+[.01, .15, .025],
                        Rotation.from_euler("z", 90., degrees=True), SIZE, v)
    assert f["vertices_walls_m"] == pytest.approx([.165, .145, .310, -.010])
    assert f["wall"] == "+y"
    assert f["bottom_m"] == pytest.approx(0.)
    assert f["top_m"] == pytest.approx(.05)


def test_box_outside_but_mesh_inside_requires_both_windows_and_gripper():
    scene, data, trial = _fixture()
    data["fingers"][:9] = .020
    row = audit._replay(scene, data, trial, HAND)
    assert row["events"]["release"] == 9
    assert row["events"]["vertices_place_confirmed"] == 69
    assert row["events"]["vertices_retreat_confirmed"] == 140
    assert row["samples"]["final"]["vertices_m"] == pytest.approx(.03)
    assert row["samples"]["final"]["aabb_m"] == pytest.approx(-.005)
    assert row["windows_inclusive"] == dict(aabb_outside=[[0, 159]], vertices_outside=[],
                                             support_band=[[0, 159]])
    assert row["vertex_place"] is True and row["vertex_retreat"] is True
    assert trial["stages"]["retreat"] is None and trial["success"] is False


@pytest.mark.parametrize("kwargs", [dict(y=-.16), dict(z=.042), dict(n=60)])
def test_actual_overhang_no_support_or_too_short_do_not_pass(kwargs):
    row = audit._replay(*_fixture(**kwargs), HAND)
    assert row["vertex_place"] is False and row["vertex_retreat"] is None


def test_motion_restarts_window_and_retreat_disturbance_is_retained():
    scene, data, trial = _fixture(n=120)
    data["lemon"][40:, 0] += .004
    data["lemon"][127:, 0] += .005
    row = audit._replay(scene, data, trial, HAND)
    assert row["events"]["vertices_place_confirmed"] == 100
    assert row["vertex_disturbed"] and not row["vertex_retreat"]
    trial["clearance_m"] += .001
    with pytest.raises(ValueError, match="official final clearance"):
        audit._replay(scene, data, trial, HAND)


def test_released_fruit_cannot_excuse_damage_or_missing_goals():
    scene, data, trial = _fixture()
    trial["protected_fruit_moved"] = ["green"]
    result = dict(cycles=[trial], outcome="protected_fruit_moved", success=False, seed=999)
    rows = audit._cycles(scene, data, result, HAND, False)
    assert rows[0]["vertex_delivery"] is False
    episode = dict(result, cycles=rows)
    assert audit._summary([episode], False)["not_entered"] == 2
    assert audit._summary([episode], True)["not_entered"] == 0
    assert audit._summary([episode], False)["changes"] == []
    assert audit._retained(scene, data, 12, [NAME])[NAME]["retained"]
    data["lemon"][12, 1] -= .05
    assert not audit._retained(scene, data, 12, [NAME])[NAME]["retained"]


def test_rejection_not_counted_as_release_and_no_extrapolation_after_change(tmp_path):
    scene, data, trial = _fixture()
    rejected = dict(trial, outcome="no_grasp", stages=dict(grasp=False, release=None, place=None,
                                                             retreat=None, transport=None))
    result = dict(cycles=[rejected], outcome="no_grasp", success=False, seed=998)
    episodes = [dict(result, cycles=audit._cycles(scene, data, result, HAND, False))]
    result = dict(result, seed=999, outcome="outside_bin", cycles=[trial])
    episodes.append(dict(result, cycles=audit._cycles(scene, data, result, HAND, False)))
    summary = audit._summary(episodes, False)
    assert summary["entered"] == 2 and summary["not_entered"] == 4
    assert summary["compared"] == summary["released"] == 1
    assert summary["changes"] == [dict(seed=999, fruit=1, old=False, shadow=True)]
    assert summary["original_successes"] == 0
    data = dict(asset=None, first_only=False, groups=dict(geometry=dict(episodes=episodes, summary=summary)))
    path = tmp_path/"audit"
    audit._write(path, data)
    assert len((path/"cycles.tsv").read_text().splitlines()) == 3
    assert "不能据此" in (path/"report.md").read_text()
    with pytest.raises(FileExistsError):
        audit._write(path, data)


def test_canonical_source_guards_scale_order_shape_and_finiteness(monkeypatch):
    local = np.arange(718*3).reshape(718, 3)*1.e-6
    key = audit.sha256(np.rint(local*1e9).astype("<i8").tobytes()).hexdigest()
    monkeypatch.setattr(audit, "SOURCE", key)
    assert audit._source(local) == key
    for bad in (local*2, local[::-1], local[:-1], local*np.nan):
        with pytest.raises(ValueError):
            audit._source(bad)


def test_authored_receiver_must_have_complete_colliding_inner_walls():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    cubes = [
        ("ReceiverFloor", (1.06, .78, .764), (.37, .38, .012)),
        ("Rim", (1.06, .595, .8275), (.37, .01, .115)),
        ("Rim", (1.06, .965, .8275), (.37, .01, .115)),
        ("Divider", (.875, .78, .8275), (.01, .36, .115)),
        ("Divider", (1.245, .78, .8275), (.01, .36, .115))]
    for i, (label, pos, scale) in enumerate(cubes):
        cube = UsdGeom.Cube.Define(stage, f"/World/Set/{label}_{i}")
        cube.CreateSizeAttr(1.)
        move = cube.AddTranslateOp()
        move.Set(pos)
        cube.AddScaleOp().Set(scale)
        collision = UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    layer = stage.GetRootLayer()
    assert audit._bin(layer)["inner_xy_m"] == pytest.approx([.88, 1.24, .60, .96])
    move.Set((1.251, .78, .8275))
    with pytest.raises(ValueError, match="inner walls"):
        audit._bin(layer)
    collision.CreateCollisionEnabledAttr(False)
    with pytest.raises(ValueError, match="collision cube"):
        audit._bin(layer)


def test_optional_usd_readback_uses_enabled_collision_source_in_root_axes(tmp_path, monkeypatch):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    path = tmp_path/"lemon_01.usd"
    stage = Usd.Stage.CreateNew(str(path))
    for name in ("/RootNode", "/RootNode/lemon_01_inst"):
        xform = UsdGeom.Xform.Define(stage, name)
        variants = xform.GetPrim().GetVariantSets().AddVariantSet("PhysicsVariant")
        variants.AddVariant("RigidBody")
        variants.SetVariantSelection("RigidBody")
    xform.AddTranslateOp().Set((.012, .003, -.004))
    mesh = UsdGeom.Mesh.Define(stage, "/RootNode/lemon_01_inst/Lemon_01")
    local = np.arange(718*3).reshape(718, 3).astype("f4")*1.e-6
    mesh.CreatePointsAttr(local)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    approx = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    approx.CreateApproximationAttr("convexDecomposition")
    mat = UsdShade.Material.Define(stage, "/RootNode/PhysicsMaterials/organic")
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(5.)
    api.CreateDynamicFrictionAttr(.9)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat, materialPurpose="physics")
    stage.GetRootLayer().Save()
    world = local + [.012, .003, -.004]
    key = audit.sha256(np.rint(world*1e9).astype("<i8").tobytes()).hexdigest()
    monkeypatch.setattr(audit, "SOURCE", key)
    assert audit._asset(path)["source_nm_sha256"] == key
    approx.GetApproximationAttr().Set("convexHull")
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="approximation"):
        audit._asset(path)
