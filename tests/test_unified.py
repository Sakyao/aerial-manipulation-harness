"""Multi-scene protocol and method isolation, without starting Isaac Sim."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.unified import build_cases, missions
from ambench_harness.unified.check import frame_fraction

ROOT = Path(__file__).resolve().parents[1]


def suite(*jobs, seeds=(101,)):
    return build_cases(dict(mission="work_order", jobs=list(jobs or missions.JOBS), seeds=list(seeds)))


def test_all_jobs_are_accounted_for():
    cases = build_cases(json.loads((ROOT / "configs/work-orders.json").read_text()))
    assert cases == suite()
    assert len(cases) == len({c["scene"] for c in cases}) == len(set(missions.JOBS)) == 9
    assert {c["family"] for c in cases} == {"indoor", "agriculture", "industrial"}
    assert cases == [suite(c["job"])[0] for c in cases]


@pytest.mark.parametrize("invalid", [{"tasks": ["door"]}, {"jobs": []}, {"seeds": [True]},
                                     {"seeds": [1, 1]}, {"platform": "amg"}])
def test_invalid_case_specs(invalid):
    with pytest.raises(ValueError):
        build_cases({**dict(mission="work_order", jobs=["K1"], seeds=[101]), **invalid})


def test_isolated_plan(capsys):
    from ambench_harness.grasp_eval import main

    assert main(["--unified", "--dry-run", "--methods", "geometry", "ggcnn", "--case-limit", "1"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["benchmark"] == "unified" and plan["platform"] == "fa_hexa"
    assert plan["physics_hz"] == plan["grasp_mpc_hz"] == 120
    assert plan["execution_by_method"]["geometry"] == plan["execution_by_method"]["ggcnn"]
    assert plan["contact_stop_n"]["geometry"] == plan["contact_stop_n"]["ggcnn"]
    assert plan["execution_by_method"]["ggcnn"]["approach"] == "force_guarded"
    assert main(["--dry-run", "--case-limit", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["benchmark"] == "air-vla"


@pytest.mark.parametrize("name,delta", [("A2", [-.14, 0, 0]), ("K1", [0, 0, .14])])
def test_direction_and_uninterrupted_hold(name, delta, tmp_path):
    from ambench_harness.unified.trial import StationTrial

    case, = suite(name)
    trial = StationTrial(dict(case=case, method="geometry", output=tmp_path, reference=tmp_path))
    trial.start_task({}, {"objects": {case["target"]: [0., 0., 0.]},
                          "anchors": {case["target"]: [0., 0., 0.]}})
    trial.adapter = SimpleNamespace(gripper=SimpleNamespace(closed_width=0., open_width=.08, tip_offset=np.zeros(3)))
    trial.initial = {"poses": {trial.target: [0., 0., 0., 1., 0., 0., 0.]}}
    goal = np.array([0., 0., 0., 1., 0., 0., 0., -1.])
    np.testing.assert_allclose(trial._extraction_goal(goal)[:3], delta)
    for t, width in [(0., .04), (.4, .04), (.45, 0.), (.5, .04), (.9, .04), (1., .04)]:
        trial._score_pose(t, (delta, goal[3:7]), trial._extraction_goal(goal), width)
        assert trial.success == (t == 1.)
    assert trial.report("done")["max_extraction_m"] == .14


def test_scene_isolation_and_repeatability():
    cases = suite(seeds=range(101, 121))
    assert len(cases) == len({c["scene"] for c in cases}) == 180
    assert cases == suite(seeds=range(101, 121))
    assert set(missions.OVERVIEWS) == {c["receiver"] for c in cases}
    for case in cases:
        if case["job"] in ("A2", "A3"):
            lanes = sorted(p[1] for p in case["layout"].values())
            assert len(lanes) == 9 and min(np.diff(lanes)) >= .15


def test_overview_covers_nominal_targets_and_transit():
    from ambench_harness.unified.sequence import door_route
    for case in suite(seeds=range(101, 121)):
        eye, focus = missions.OVERVIEWS[case["receiver"]]
        points = [p[:3] for p in case["layout"].values()] + [case["destination"]]
        if case["job"] == "K3":
            points += door_route(case["initial_open_m"])
        assert frame_fraction(dict(eye=eye, focus=focus), points) < 1


def test_kitchen_recess_and_texture(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    from ambench_harness.unified.interiors import Set
    from ambench_harness.unified.kitchen import kitchen

    texture = ROOT / "benchmarks/ambench/source/ambench/ambench/assets/objects/configuration/materials/light-wood.png"
    stage = Usd.Stage.CreateNew(str(tmp_path / "room.usda"))
    kitchen(Set(stage), texture, job="K1")
    stage.GetRootLayer().Save()
    stage = Usd.Stage.Open(str(tmp_path / "room.usda"))
    boards = [p for p in stage.Traverse() if p.GetName().startswith("Island") and p.IsA(UsdGeom.Mesh)]
    assert len(boards) == 4
    extent = UsdGeom.BBoxCache(0, ["default"])
    for board in boards:
        box = extent.ComputeWorldBound(board).ComputeAlignedRange()
        assert box.GetMax()[2] == pytest.approx(.92)
        assert not box.Contains((.385, 0., .91))
        assert board.HasAPI(UsdPhysics.CollisionAPI)
        assert len(UsdGeom.PrimvarsAPI(board).GetPrimvar("st").Get()) == 24
        material = UsdShade.MaterialBindingAPI(board).ComputeBoundMaterial()[0]
        tex = UsdShade.Shader.Get(stage, str(material.GetPath()) + "/Oak")
        assert Path(tex.GetInput("file").Get().resolvedPath) == texture
    for case in suite("K1", seeds=range(101, 121)):
        x, y, z, _ = case["layout"]["meat_can"]
        assert (x <= -.045 or abs(y) >= .57) and z == .92


def test_hexa_arm_and_station_axes():
    pytest.importorskip("pxr")
    from ambench_harness.unified import robot_model, POS_MIN, POS_MAX

    robot = robot_model()
    assert robot.hexa and robot.asset.name == "hexa_scorpion.usd"
    for case in suite():
        arm = np.deg2rad(case.get("survey_arm_deg", case["arm_init_deg"]))
        assert np.all((robot.limits[:, 0] < arm) & (arm < robot.limits[:, 1]))
        tool, links = robot.fk(arm)
        assert "ee_link" in links and len(arm) == 4
        pitch = np.deg2rad({"A2": 0., "A3": 0., "K2": 0., "K3": 0., "I2": 30.}.get(case["job"], 88.))
        axis = [np.cos(pitch), 0., -np.sin(pitch)]
        np.testing.assert_allclose(tool[:3, 0], axis, atol=1e-6)
        target = case["layout"][case["target"].split("/")[-1]][:3]
        base = np.add(target, case["tool_offset_m"]) - tool[:3, 3]
        assert np.all((base > POS_MIN) & (base < POS_MAX))


@pytest.mark.parametrize("zone", ["orchard", "workshop", "pantry"])
def test_station_materials_and_collision_proxies(zone):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    from ambench_harness.unified import interiors

    stage = Usd.Stage.CreateInMemory()
    files = set()

    def register(path):
        files.add(path.resolve(strict=True))
        return str(path)

    kit = interiors.Set(stage, register)
    if zone != "pantry":
        interiors.shell(kit, zone)
    if zone == "workshop":
        interiors.industrial(kit)
    elif zone == "orchard":
        interiors.orchard(kit, 101, suite("A2")[0]["layout"]["lemon"][:3])
    else:
        getattr(interiors, zone)(kit)

    assert stage.GetPrimAtPath("/World/Daylight")
    assert any("nor_gl" in f.name for f in files)
    meshes = [p for p in stage.Traverse() if "Surface_" in p.GetName()]
    assert meshes
    for prim in meshes:
        mesh = UsdGeom.Mesh(prim)
        vertices = mesh.GetPointsAttr().Get()
        assert len(mesh.GetNormalsAttr().Get()) == len(vertices)
        assert len(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").Get()) == len(vertices)
        assert max(mesh.GetFaceVertexIndicesAttr().Get()) < len(vertices)
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)
        mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        tex = UsdShade.Shader.Get(stage, mat.GetPath().AppendChild("diffuseColor"))
        assert Path(tex.GetInput("file").Get().resolvedPath) in files
    if zone != "pantry":
        floor, = [p for p in stage.Traverse() if p.GetName().startswith("Floor_")]
        assert floor.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdGeom.Imageable(floor).ComputeVisibility() == "invisible"
