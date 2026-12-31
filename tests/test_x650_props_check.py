"""Read-only mass-property checks. Mocked views and OpenUSD do not constitute PhysX evidence."""
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.x650 import props_check as props


class View:
    def __init__(self, mass, moments):
        self.mass = np.array([mass])
        self.tensor = np.diag(moments).reshape(1,9)

    def get_masses(self):
        return self.mass

    def get_inertias(self):
        return self.tensor

    def get_coms(self):
        return np.array([[0.,0.,0.,0.,0.,0.,1.]])


def mock(job, seed=301):
    case = props._case(job,seed)
    inventory = props._objects(case)
    scene, geometry = {}, {}
    for path in inventory:
        actor = View(.005, [.01]*3 if path=="/World/cabinet_can" else [1.e-6]*3)
        key = "stock" if job in props.workcell.JOBS else props.side_score.path_key(path)
        scene[key] = (SimpleNamespace(root_physx_view=actor) if key=="stock" else
                      SimpleNamespace(root_view=actor))
        geometry[path] = dict(meters_per_unit=1., kg_per_unit=1., world_aabb_size_m=[.04,.04,.064],
                              collision_prims=[path], root_mass_kg=.005)
    return dict(protocol=props.VERSION,job=job,seed=seed,objects=props._observe(scene,case,geometry))


def test_full_inventory_includes_every_protected_fruit_two_lamps_and_door():
    counts = Counter()
    for job in props.JOBS:
        data = mock(job)
        props._verified(data,job,301)
        counts.update(v["role"] for v in data["objects"].values())
        if job in ("A2","A3"):
            assert len(data["objects"]) == 9
        if job in props.lamp.JOBS:
            assert props._case(job,301)["station_jitter"] is True
        if job == "I3":
            assert set(data["objects"]) == {"/World/old_lamp", "/World/new_lamp"}
        if job in props.workcell.JOBS:
            assert next(iter(data["objects"].values()))["scene_key"] == "stock"
    assert counts == {"target":12, "protected":14, "door":1}


def test_original_and_cylindrical_inertia_separated_without_mutation():
    target = "/World/cabinet_can"
    raw = mock("K2")["objects"][target]
    assert raw["largest_over_bound"] > 200
    assert raw["flags"] == ["inertia_exceeds_mass_times_diameter_squared"]
    measured = props.can_study._observe(View(.005,props.can_study.cylinder()))
    assert props._diagnose(raw["usd"],measured)["flags"] == []
    assert raw["physx_kg_m2"] == np.diag([.01]*3).tolist()


@pytest.mark.parametrize("field", ["role","flags","omitted","bound","units","invalid_mass","shape"])
def test_missing_or_tampered_observation_rejected(field):
    data = mock("A2")
    path = "/World/lemon_2"
    row = data["objects"][path]
    if field == "role":
        row["role"] = "target"
    if field == "flags":
        row["flags"] = ["spurious"]
    if field == "omitted":
        del data["objects"][path]
    if field == "bound":
        row["largest_over_bound"] *= 100.
    if field == "units":
        row["usd"]["meters_per_unit"] = .01
    if field == "invalid_mass":
        row["physx_kg"] = float("nan")
    if field == "shape":
        row["physx_kg_m2"] = [1.,2.,3.]
    with pytest.raises(ValueError):
        props._verified(data, "A2",301)


def test_malformed_runtime_tensor_and_mass_mismatch_flagged():
    raw = mock("I1")["objects"]["/World/stock"]
    raw["physx_kg"] *= 2
    raw["physx_kg_m2"][0][0] *= 3
    raw["physx_local_com_pose"][-1] = 0.
    assert set(props._diagnose(raw["usd"],raw)["flags"]) == {
        "runtime_mass_differs_from_explicit_root_mass", "principal_triangle_violation", "nonunit_com_orientation"}


def test_actual_lamp_layers_and_optional_cabinet_without_edits():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    from ambench_harness.x650 import lamp_asset
    case = props._case("I3",301)
    stage = lamp_asset.build(case)
    before = stage.GetRootLayer().ExportToString()
    for path in props._objects(case):
        report = props._usd(stage,path)
        assert report["root_mass_kg"] == pytest.approx(.085)
        assert len(report["collision_prims"]) == 4
        assert "diagonalInertia" not in report["authored"][path]
        json.dumps(report,allow_nan=False)
    assert stage.GetRootLayer().ExportToString() == before


def test_optional_cabinet_attributes_in_reference_stack():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    path = props.workcell.ROOT/"benchmarks/ambench/source/ambench/ambench/assets/objects/cabinet_can/can.usd"
    if not path.is_file():
        pytest.skip("Cabinet model distributed separately")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdPhysics.SetStageKilogramsPerUnit(stage,1.)
    target = "/World/cabinet_can"
    body = stage.DefinePrim(target)
    assert body.GetReferences().AddReference(str(path),"/can")
    report = props._usd(stage,target)
    assert report["root_mass_kg"] == pytest.approx(.005)
    assert report["authored"][target]["diagonalInertia"]["value"] == pytest.approx([.01]*3)
    assert str(path) not in json.dumps(report)


@pytest.mark.parametrize("failure", [True,False])
def test_serial_workers_no_kit_or_solver_in_test(tmp_path,monkeypatch,failure):
    calls = []
    def worker(command, **kw):
        job, seed, kit, folder = command[-4:]
        calls.append(job)
        if job == "I1" and failure:
            return SimpleNamespace(returncode=2)
        (Path(folder)/"props.json").write_text(json.dumps(mock(job,int(seed))))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(props.subprocess,"run",worker)
    out = tmp_path/"probe"
    args = ["--kit-root",str(tmp_path/"kit"),"--output",str(out),"--jobs","K2","I1","A3"]
    assert props.main(args) == int(failure)
    assert calls == ["K2","I1","A3"]
    report = json.loads((out/"summary.json").read_text())
    assert report["complete"] is not failure and ("I1" in report["errors"]) == failure
    assert report["flagged_objects"] == [{"job":"K2","path":"/World/cabinet_can"}]
    assert report["control_ticks"] == 0 and str(tmp_path) not in json.dumps(report)
    with pytest.raises(SystemExit):
        props.main(args)
