import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from ambench_harness.x650 import can_study as cs


def record(mode="asset"):
    inertia = np.full(3, .01) if mode == "asset" else cs.cylinder()
    return dict(job="K2", seed=301, target=cs.TARGET, protocol=cs._tag(mode, "geometry"),
                asset_sha256=cs.ASSET_SHA256, authored_kg=.005, authored_kg_m2=[.01]*3,
                meters_per_unit=1., kg_per_unit=1., composed_kg_m2=inertia.tolist(),
                physx_kg=.005, physx_kg_m2=np.diag(inertia).tolist(),
                physx_local_com_pose=[0., 0., 0., 0., 0., 0., 1.])


def checked(r, mode="asset"):
    return cs.check_record(r, mode, "geometry", "K2", 301)


def test_physical_bound_hypothesis_and_auto_computation():
    r = record()
    assert checked(r)["largest_over_bound"] > 1200
    assert checked(r)["matches_authored"]
    assert np.allclose(cs.cylinder(), [2.20666667e-6, 2.20666667e-6, 1.e-6], atol=1.e-13)
    assert checked(record("cylinder"), "cylinder")["largest_over_bound"] < 1
    r["physx_kg_m2"] = np.diag(cs.cylinder()).tolist()
    assert not checked(r)["matches_authored"]
    for d in (0., -1., float("nan"), float("inf")):
        with pytest.raises(ValueError):
            cs.cylinder(height=d)


@pytest.mark.parametrize("key,value", [
    ("seed", 302), ("job", "K3"), ("protocol", "x650-nine-v1"),
    ("asset_sha256", "fake"), ("authored_kg", .05), ("composed_kg_m2", [.01]*3),
    ("physx_kg", .05), ("physx_kg_m2", np.eye(3)*.01), ("physx_kg_m2", [0.]*9),
    ("physx_kg_m2", np.diag([1., 1., -1.])), ("physx_kg_m2", np.eye(3)*np.nan),
    ("physx_local_com_pose", [.2, 0., 0., 0., 0., 0., 1.]), ("meters_per_unit", .01)])
def test_study_rejects_mixing(key, value):
    with pytest.raises(ValueError):
        checked(dict(record("cylinder"), **{key: value}), "cylinder")


def test_view_reads_live_body():
    view = SimpleNamespace(get_masses=lambda: np.array([.005]),
                           get_inertias=lambda: np.diag(cs.cylinder()).reshape(1, 9),
                           get_coms=lambda: np.array([[0., 0., 0., 0., 0., 0., 1.]]))
    assert checked(dict(record("cylinder"), **cs._observe(view)), "cylinder")["largest_over_bound"] < 1


@pytest.mark.parametrize("mode", cs.MODES)
@pytest.mark.parametrize("method", cs.METHODS)
def test_command_isolation(mode, method):
    from scripts import x650_benchmark as batch
    initial = batch.PROTOCOL
    with cs.audit_context(mode, method) as bound:
        assert batch.PROTOCOL["version"] == cs._tag(mode, method)
        assert bound.JOBS == ("K2", "K3")
        plan = dict(kit_root="kit-test", arc_solver="build", video="all", seeds=[301])
        command = batch._command(plan, Path("out"), "K2", 301)
        i = command.index("-m")
        assert command[i+1:i+6] == ["ambench_harness.x650.can_study", "_worker", mode, method, "--job"]
        assert "--video" in command and "--fast-control" in command and "--arc-native" in command
    assert batch.PROTOCOL is initial and len(batch.JOBS) == 9


def test_inertia_only_changes_in_session(monkeypatch):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    objects = cs.workcell.ROOT/"benchmarks/ambench/source/ambench/ambench/assets/objects"
    asset = objects/"cabinet_can/can.usd"
    if not asset.exists():
        pytest.skip("Optional can asset was not packaged")
    monkeypatch.setenv("HOME", str(objects.parent))
    monkeypatch.setenv("AMBENCH_OBJECTS", "~/objects")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    prim = stage.DefinePrim(cs.TARGET)
    assert prim.GetReferences().AddReference(str(asset), "/can")
    root = stage.GetRootLayer().ExportToString()
    mass = UsdPhysics.MassAPI(prim)
    for mode in cs.MODES:
        data = cs._configure(stage, mode, "geometry", {"job": "K2", "target": cs.TARGET, "seed": 301})
        assert np.allclose(data["composed_kg_m2"], record(mode)["composed_kg_m2"], atol=1.e-12)
        assert np.allclose(mass.GetMassAttr().Get(), cs.MASS_KG)
    assert stage.GetRootLayer().ExportToString() == root
    assert hashlib.sha256(asset.read_bytes()).hexdigest() == cs.ASSET_SHA256
    stage.GetSessionLayer().Clear()
    assert np.allclose(list(mass.GetDiagonalInertiaAttr().Get()), [.01]*3)
