"""Offline benchmark L1 scene origin and scoring regressions for the X650."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import workcell


@pytest.mark.parametrize("job, target", [("I1", "/World/stock"), ("K1", "/World/meat_can"),
                                         ("A1", "/World/lemon")])
def test_l1_native_cases_and_asset_roots(job, target, tmp_path, monkeypatch):
    case = workcell.make_case(103, job)
    assert case["target"] == target and case["mode"] == "native"
    paths = [tmp_path / name for name in ("air", "objects", "cache")]
    for name, path in zip(("AIRVLA_ROOT", "AMBENCH_OBJECTS", "AMBENCH_ASSET_CACHE"), paths):
        monkeypatch.setenv(name, str(path))

    def compose(path, selected, air, objects, cache, register):
        assert selected == case and [air, objects, cache] == paths
        assert path == tmp_path.resolve() / f"{job}_native_103.usda"
        return dict(seed=103, objects={target: [0., 0., 1.]})

    monkeypatch.setattr(workcell.scene, "compose", compose)
    path, report = workcell.compose(case, tmp_path)
    assert json.loads(path.with_suffix(".json").read_text()) == report


def test_restrict_l1_job_and_mode(tmp_path):
    assert workcell.make_case() == workcell.make_case(101, "I1")
    with pytest.raises(ValueError, match="L1"):
        workcell.make_case(job="A2")
    with pytest.raises(ValueError, match="native"):
        workcell.compose(dict(workcell.make_case(job="K1"), mode="standard"), tmp_path)


def test_prepared_usd_and_live_anchor(monkeypatch, tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    class RigidObjectCfg(SimpleNamespace):
        InitialStateCfg = SimpleNamespace

    monkeypatch.setitem(sys.modules, "isaaclab.assets", SimpleNamespace(RigidObjectCfg=RigidObjectCfg))
    monkeypatch.setattr(workcell, "compose", lambda *_: pytest.fail("Must reuse the prepared scene"))
    case = workcell.make_case(job="A1")
    target = case["target"]
    root = np.array([-.48, -.52, .92])
    anchor = np.array([.006, .012, .026])
    orientation = Rotation.from_euler("xyz", [.1, -.2, .35])
    center = root + orientation.apply(anchor)
    report = dict(seed=case["seed"], objects={target: center.tolist()}, anchors={target: anchor.tolist()},
                  rotations={target: np.roll(orientation.as_quat(), 1).tolist()})
    src = tmp_path / "prepared.usda"
    fixture = Usd.Stage.CreateNew(str(src))
    UsdGeom.Xform.Define(fixture, "/World")
    prim = UsdGeom.Xform.Define(fixture, target)
    UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
    fixture.GetRootLayer().Save()
    stage = Usd.Stage.CreateInMemory()
    cfg = SimpleNamespace()
    result = workcell.add_scene(cfg, SimpleNamespace(get_current_stage=lambda: stage),
                                case, tmp_path, prepared=(src, report))
    assert result is report and cfg.stock.prim_path == target and cfg.stock.spawn is None
    np.testing.assert_allclose(cfg.stock.init_state.pos, root)
    np.testing.assert_allclose(cfg.stock.init_state.rot, orientation.as_quat())
    current = Rotation.from_euler("y", .8)
    pose = np.r_[root, current.as_quat()]
    np.testing.assert_allclose(workcell.measured_center(report, target, pose), root + current.apply(anchor))
    with pytest.raises(ValueError, match="unit xyzw"):
        workcell.measured_center(report, target, np.zeros(7))


@pytest.mark.parametrize("job", ["A1", "K1", "I1"])
def test_l1_judge_scores_rotated_landmark_once(job):
    case = workcell.make_case(job=job)
    target = case["target"]
    rotation = Rotation.from_euler("z", .9)
    anchor = np.array([.001, .002, .026])
    source = np.array([-.5, -.52, .944])
    destination = np.array(case["destination"]) + [0., 0., .024]
    report = dict(seed=101, objects={target: source.tolist()}, anchors={target: anchor.tolist()},
                  rotations={target: np.roll(rotation.as_quat(), 1).tolist()},
                  sizes={target: [.078, .061, .048]}, receiver="tray", destination=case["destination"])
    if job == "A1":
        report["support_vertices"] = {target: [[0., 0., -.024], [.001, 0., .024]]}
    t = np.arange(720)/120
    phases = np.repeat(["pick", "carry", "lower", "open", "retreat"], [240, 120, 120, 120, 120])
    centers = source + np.clip(t-2., 0., 1.)[:, None]*(destination-source)
    centers[:, 2] += .14*(np.clip(t, 0., 1.) - np.clip(t-3., 0., 1.))
    trace = np.zeros((len(t), 17))
    trace[:, 0] = t
    trace[:, 1:4] = centers - rotation.apply(anchor)
    trace[:, 4:8] = rotation.as_quat()
    trace[:, 8:11] = centers + [0., 0., .005]
    trace[:, 10] += np.clip(t-5., 0., .16)
    trace[:, 11:15] = (rotation * Rotation.from_euler("y", np.pi/2)).as_quat()
    trace[:, 15:] = np.where(t < 4., .0218, .031)[:, None]
    result = workcell.score(case, report, trace, phases)
    assert result["success"] and all(result["stages"].values())
    np.testing.assert_allclose(result["final_stock_m"], destination)
    if job != "I1":
        with pytest.raises(ValueError, match="I1"):
            workcell.audit(case, report, trace, phases)
    with pytest.raises(ValueError, match="matching"):
        workcell.score(case, dict(report, seed=102), trace, phases)
    trace[:, 1:4] = centers  # Mistakenly passing centres would count the anchor twice.
    assert not workcell.score(case, report, trace, phases)["success"]
