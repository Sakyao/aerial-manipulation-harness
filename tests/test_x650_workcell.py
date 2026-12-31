"""Native I1 scene and benchmark scoring regressions, without starting Kit."""
import json
from types import SimpleNamespace
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650.workcell import add_scene, audit, make_case, score


def test_build_and_reference_seeded_workshop(monkeypatch, tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    from ambench_harness.unified.check import inspect_receiver
    from ambench_harness.unified.missions import order_for

    class RigidObjectCfg(SimpleNamespace):
        InitialStateCfg = SimpleNamespace

    monkeypatch.setitem(sys.modules, "isaaclab.assets", SimpleNamespace(RigidObjectCfg=RigidObjectCfg))
    stage = Usd.Stage.CreateInMemory()
    case = make_case(101)
    cfg = SimpleNamespace()
    report = add_scene(cfg, SimpleNamespace(get_current_stage=lambda: stage), case, tmp_path)
    assert report == json.loads((tmp_path / "I1_native_101.json").read_text())
    assert not inspect_receiver(stage, order_for(case))
    assert cfg.stock.prim_path == "/World/stock" and cfg.stock.spawn is None
    prim = stage.GetPrimAtPath(cfg.stock.prim_path)
    assert prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(.08)
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.)
    x, y, z, yaw = case["layout"]["stock"]
    np.testing.assert_allclose(matrix.ExtractTranslation(), [x, y, z+.026])
    np.testing.assert_allclose(cfg.stock.init_state.pos, matrix.ExtractTranslation())
    expected = Rotation.from_euler("z", yaw, degrees=True)
    np.testing.assert_allclose(cfg.stock.init_state.rot, expected.as_quat())
    assert make_case(102)["layout"] != case["layout"]


def sample():
    case = make_case()
    target = case["target"]
    x, y, z, yaw = case["layout"]["stock"]
    source = np.array([x, y, z+.024])
    destination = np.array(case["destination"]) + [0., 0., .024]
    rotation = Rotation.from_euler("z", yaw, degrees=True)
    quat = rotation.as_quat()
    wrist = (rotation * Rotation.from_euler("y", np.pi/2)).as_quat()
    report = dict(seed=101, objects={target: source.tolist()}, anchors={target: [0.]*3},
                  sizes={target: np.abs(rotation.as_matrix()) @ [.072, .045, .048]},
                  rotations={target: np.roll(quat, 1)}, receiver="tray", destination=case["destination"])
    t = np.arange(720) / 120.
    a = np.zeros((len(t), 17))
    phases = np.array(["pick"]*240 + ["carry"]*120 + ["lower"]*120 + ["open"]*120 + ["retreat"]*120)
    a[:, 0] = t
    a[:, 1:4] = source + np.clip(t-2., 0., 1.)[:, None] * (destination-source)
    a[:, 3] += .14 * (np.clip(t, 0., 1.) - np.clip(t-3., 0., 1.))
    a[:, 4:8] = quat
    a[:, 8:11] = a[:, 1:4] + [0., 0., .005]
    a[:, 10] += np.clip(t-5., 0., .16)
    a[:, 11:15] = wrist
    a[:, 15:] = np.where(t < 4., .0218, .031)[:, None]
    return case, report, a, phases


def test_delivery_requires_all_stages():
    result = score(*sample())
    assert result["success"] and result["outcome"] == "delivery_success"
    assert result["stages"] == dict(grasp=True, transport=True, place=True, release=True, retreat=True)
    assert result["max_extraction_m"] == pytest.approx(.14)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("fault,expected", [
    ("empty", "extraction_not_held"), ("slip", "dropped_in_transit"),
    ("closed", "not_released"), ("outside", "outside_tray"), ("moving", "disturbed_on_retreat"),
    ("turned", "disturbed_on_retreat"), ("below", "placement_not_stable"),
    ("no_retreat", "placement_not_stable"), ("early_retreat", "placement_not_stable"),
])
def test_reject_failed_delivery(fault, expected):
    case, report, a, phases = sample()
    if fault == "empty":
        a[phases == "pick", 15:] = 0.
    if fault == "slip":
        a[280, 8] += .06
    if fault == "closed":
        a[:, 15:] = .0218
    if fault == "outside":
        a[480:, 1] += .12
    if fault == "moving":
        a[-1, 1] += .004
    if fault == "turned":
        a[-1, 4:8] = (Rotation.from_euler("z", .041) * Rotation.from_quat(a[-1, 4:8])).as_quat()
    if fault == "below":
        a[480:, 3] -= .009
    if fault == "no_retreat":
        a[600:, 10] = a[600:, 3] + .11  # front pads extend 18 mm past the TCP
    if fault == "early_retreat":
        a[480:560, 15:] = .0218
    result = score(case, report, a, phases)
    assert not result["success"] and result["outcome"] == expected
    if fault == "empty":
        assert result["stages"]["grasp"] is False and result["stages"]["transport"] is None


def test_trace_missing_tick_or_phase():
    case, report, a, phases = sample()
    with pytest.raises(ValueError):
        score(case, report, np.delete(a, 50, 0), np.delete(phases, 50))
    phases[240] = "open"
    with pytest.raises(ValueError):
        score(case, report, a, phases)


def test_cropped_trace_cannot_pass():
    case, report, a, phases = sample()
    with pytest.raises(ValueError, match="scheduled physics ticks"):
        score(case, report, a[:-1], phases[:-1], expected_ticks=len(a))
    partial = score(case, report, a[:600], phases[:600])
    assert partial["stages"]["place"] is True
    assert partial["stages"]["retreat"] is None
    assert not partial["success"] and partial["outcome"] == "open_incomplete"


@pytest.mark.parametrize("index,budget,outcome", [(0, 18, "pick_timeout"), (240, 36, "carry_timeout")])
def test_expired_budget_excludes_later_success(index, budget, outcome):
    case, report, a, phases = sample()
    # The original successful delivery still appears after the pause.
    extra = np.repeat(index, budget * 120)
    indices = np.r_[np.arange(index), extra, np.arange(index, len(a))]
    a = a[indices]
    a[:, 0] = np.arange(len(a)) / 120.
    result = score(case, report, a, phases[indices])
    assert not result["success"] and result["outcome"] == outcome
    assert result["stages"]["transport"] is (False if index else None)
    assert result["stages"]["place"] is None


def measured_lift():
    case, report, a, phases = sample()
    # USD spawn includes 2 mm settling allowance. Keep the block on the bench
    # and the fingers in contact for 1 s before starting the synthetic lift.
    report["objects"][case["target"]][2] += .002
    a = np.vstack((np.repeat(a[:1], 120, axis=0), a))
    a[:, 0] = np.arange(len(a))/120
    return case, report, a, np.concatenate((["pick"]*120, phases))


def test_separate_audit_covers_lift_and_transport():
    args = measured_lift()
    result = audit(*args)
    assert result["audit_passed"] and result["initial_valid"]
    assert result["settled_position_error_mm"] == pytest.approx(0.)
    assert result["initial_delta_m"][2] == pytest.approx(-.002)
    windows = result["windows"]
    for name in ("before_lift", "after_lift"):
        assert windows[name]["samples"] == 61
        assert windows[name]["end_s"] - windows[name]["start_s"] == pytest.approx(.5)
        assert windows[name]["min_gap_mm"] == pytest.approx(45.)
    assert windows["carry"]["samples"] == windows["lower"]["samples"] == 120
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("fault", ["wrong_reset", "rotated_reset", "narrow", "off_center",
                                   "slip", "turn", "teleport", "early_loss"])
def test_audit_catches_inconsistent_traces_without_altering_score(fault):
    case, report, a, phases = measured_lift()
    if fault == "wrong_reset":
        a[0, 1] += .011
    if fault == "rotated_reset":
        a[0, 4:8] = (Rotation.from_euler("z", .05) * Rotation.from_quat(a[0, 4:8])).as_quat()
    if fault == "narrow":
        a[:600, 15:] = .012
    if fault == "off_center":
        a[:600, 8:11] += Rotation.from_quat(a[0, 11:15]).apply([0., .06, 0.])
    if fault == "slip":
        a[400, 10] += .006
    if fault == "turn":
        a[400, 4:8] = (Rotation.from_euler("z", .05) * Rotation.from_quat(a[400, 4:8])).as_quat()
    if fault == "teleport":
        a[400, [1, 8]] += .03
    if fault == "early_loss":
        a[200, 15:] = .012
    # The native judge uses broader relative-pose limits. The audit is an extra diagnostic.
    result = score(case, report, a, phases)
    assert result["success"]
    audit_result = audit(case, report, a, phases)
    assert not audit_result["audit_passed"]
    assert score(case, report, a, phases) == result


def test_no_lift_is_reportable_in_audit():
    case, report, a, phases = measured_lift()
    a[:, 3] = a[0, 3]
    report = audit(case, report, a, phases)
    assert not report["grasp_consistent"] and not report["transport_consistent"]
    assert not report["windows"]["before_lift"]["observed"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("travel", [.057, .0571, .059, .05999])
@pytest.mark.parametrize("fault,reason", [
    ("none", "delivery_success"), ("slip", "dropped_in_transit"),
    ("premature_open", "dropped_in_transit"), ("empty", "dropped_in_transit"),
    ("never_opened", "not_released")])
def test_wide_hold_requires_real_delivery_and_release(travel, fault, reason):
    case, report, a, phases = sample()
    a[:480, 15:] = travel/2
    if fault == "slip":
        a[301:, 3] -= .12
    if fault == "empty":
        a[301, 15:] = 0.
    if fault == "premature_open":
        a[301, 15:] = .031
    if fault == "never_opened":
        a[480:, 15:] = travel/2
    result = score(case, report, a, phases)
    assert result["success"] == (fault == "none")
    assert result["outcome"] == reason


@pytest.mark.parametrize("travel", [.002, .060, .062])
def test_jaw_stop_cannot_be_scored_as_grip(travel):
    case, report, a, phases = sample()
    a[:480, 15:] = travel/2
    result = score(case, report, a, phases)
    assert not result["success"] and not result["stages"]["grasp"]
