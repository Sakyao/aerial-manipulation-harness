"""Counterexamples for the X650 kinematic audit, independent of a task ID."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650.hold_audit import HZ, PHASES, audit, conflicts


def trace(gap_mm=60., extraction=.14):
    t = np.arange(6 * HZ) / HZ
    a = np.zeros((len(t), 17))
    b = np.zeros((len(t), 29))
    a[:, 0] = b[:, 0] = t
    phase = np.searchsorted([2., 3., 4., 5.], t, side="right")
    b[:, 1] = phase
    a[:, 7] = a[:, 14] = b[:, 8] = 1.
    a[:, 1] = .4 * np.clip(t-2., 0., 1.)
    a[:, 3] = extraction * (np.clip(2*t-1., 0., 1.) - np.clip(t-3., 0., 1.))
    a[:, 8:11] = a[:, 1:4]
    a[:, 10] += .16 * np.clip(t-5., 0., 1.)
    close = (t >= .25) & (t < 4.)
    b[:, 20] = np.where(close, 0., .031)
    a[:, 15:] = np.where(close, (gap_mm - 1.4) / 2000, .031)[:, None]
    return a, b, np.asarray(PHASES)[phase]


@pytest.mark.parametrize("gap,conflict", [(45., False), (58.3, False), (58.5, False), (60., False), (61.5, True)])
def test_stable_transfer_and_real_opening(gap, conflict):
    a, b, phases = trace(gap)
    # Root is off-centre. Tool and object turn together across phase boundaries.
    rotation = Rotation.from_euler("z", np.clip(a[:, :1]-1., 0., 2.))
    a[:, 4:8] = a[:, 11:15] = rotation.as_quat()
    anchor = [.1, 0., 0.]
    a[:, 1:4] -= rotation.apply(anchor)
    a[::2, 4:8] *= -1
    x = audit(a, b, phases, anchor=anchor)
    assert x["hold_consistent"] and x["release_consistent"] and x["extraction_100mm"]
    assert x["contact_verified"] is None and x["evidence"] == "kinematics_only"
    assert x["jaw_stop_conflict"] is conflict
    m = x["measurements"]
    assert m["open_limit_gap_mm"] == pytest.approx(61.4)
    assert m["open_limit_ticks"] == (2 * HZ if conflict else 0)
    assert m["initial_gap_mm"] == pytest.approx(gap)
    assert m["max_relative_drift_mm"] < 1.e-8
    assert x["events_s"]["opened"] == 4.
    json.dumps(x, allow_nan=False)


@pytest.mark.parametrize("gap", [58.5, 60.])
@pytest.mark.parametrize("fault", ["premature_open_command", "premature_release",
                                    "opened_without_command", "pose_slip", "drop_pattern",
                                    "gap_or_proximity_inconsistent"])
def test_wide_gap_alone_never_excuses_anomaly(gap, fault):
    a, b, phases = trace(gap)
    rows = (a[:, 0] >= 2.5) & (a[:, 0] < 4.)
    if fault.startswith("premature"):
        b[rows, 20] = .031
    if fault in ("premature_release", "opened_without_command"):
        a[rows, 15:] = .031
    if fault == "premature_release":
        a[rows, 2] += .04
    if fault == "pose_slip":
        a[rows, 4:8] = Rotation.from_euler("y", .2).as_quat()
    if fault == "drop_pattern":
        a[rows, 3] -= np.minimum(.1, (a[rows, 0] - 2.5) / 2)
        a[rows, 15:] = 0.
    if fault == "gap_or_proximity_inconsistent":
        a[rows, 15:] = 0.
    x = audit(a, b, phases)
    assert x["status"] == fault
    assert x["extraction_100mm"] and not x["hold_consistent"]
    assert not x["jaw_stop_conflict"] and x["release_consistent"] is None
    assert (x["events_s"]["fall"] is not None) == (fault == "drop_pattern")


def test_empty_initial_closure_and_sliding_out_before_extraction():
    a, b, phases = trace()
    a[:, 1:4] = 0.
    closing = b[:, 20] == 0.
    a[closing & (a[:, 0] >= .8), 15:] = 0.
    x = audit(a, b, phases)
    assert x["status"] == "slip_before_lift"
    assert x["events_s"]["fall"] is None and x["events_s"]["co_motion"] is None
    a[closing, 15:] = 0.
    assert audit(a, b, phases)["status"] == "empty_closure"


def test_requires_displacement_and_closure_but_separates_extraction_height():
    assert audit(*trace(extraction=0.))["status"] == "no_co_motion"
    x = audit(*trace(extraction=.080))
    assert x["hold_consistent"] and not x["extraction_100mm"]
    a, b, phases = trace()
    b[:, 20] = .031
    assert audit(a, b, phases)["hold_consistent"] is None
    assert audit(a[:20], b[:20], phases[:20])["status"] == "not_attempted"
    assert audit(*trace(63.4))["hold_consistent"] is False


def test_ignore_glitch_but_find_gradual_slip_across_phases():
    a, b, phases = trace()
    a[240, 15:] = b[240, 20] = .031
    assert audit(a, b, phases)["hold_consistent"]
    a[:, 2] += .012 * np.clip(a[:, 0]-1., 0., 3.)
    x = audit(a, b, phases)
    assert x["status"] == "pose_slip" and 2.65 < x["events_s"]["pose_slip"] < 2.7


def test_fall_preceding_command_and_full_opening_without_separation():
    a, b, phases = trace()
    b[a[:, 0] >= 3., 20] = .031
    a[a[:, 0] >= 3., 15:] = .031
    assert audit(a, b, phases)["status"] == "premature_open_command"
    a[a[:, 0] >= 2.5, 3] = 0.
    x = audit(a, b, phases)
    assert x["events_s"]["fall"] < x["events_s"]["early_open_command"]
    assert x["status"] == "drop_pattern"


@pytest.mark.parametrize("fault", ["no_command", "late_command", "jammed", "still_attached"])
def test_release_requires_command_gap_and_separation(fault):
    a, b, phases = trace()
    if fault == "no_command":
        b[a[:, 0] >= 4., 20] = 0.
    if fault == "late_command":
        b[(a[:, 0] >= 4.) & (a[:, 0] < 4.3), 20] = 0.
    if fault == "jammed":
        a[a[:, 0] >= 4., 15:] = a[3*HZ, 15:]
    if fault == "still_attached":
        a[:, 3] = a[:, 10]
    x = audit(a, b, phases)
    assert x["status"] == "release_unverified"
    assert x["hold_consistent"] and not x["release_consistent"]


@pytest.mark.parametrize("fault", ["measured", "command", "both"])
def test_reopening_after_350_ms_does_not_repair_release(fault):
    a, b, phases = trace(45.)
    reclosed = slice(4*HZ+12, 4*HZ+12+42)
    if fault in ("measured", "both"):
        a[reclosed, 15:] = a[3*HZ, 15:]
    if fault in ("command", "both"):
        b[reclosed, 20] = 0.
    x = audit(a, b, phases)
    assert x["hold_consistent"] and x["extraction_100mm"]
    assert x["events_s"]["opened"] == 4. and x["events_s"]["separated"] is not None
    assert x["events_s"]["opening_interrupted"] == 4.1
    assert x["status"] == "release_unverified" and x["release_consistent"] is False
    assert x["contact_verified"] is None


def test_reject_sustained_return_after_separation_but_tolerate_one_sample_glitch():
    a, b, phases = trace(45.)
    a[4*HZ+20, 15:] = 0.
    assert audit(a, b, phases)["release_consistent"]
    # A late return after 0.5 s clear, then clear again for the last 50 ms.
    a[-17:-8, 10] = a[-17:-8, 3]
    x = audit(a, b, phases)
    assert x["events_s"]["opening_interrupted"] is None
    assert x["events_s"]["separation_interrupted"] is not None
    assert not x["release_consistent"]


def test_only_passed_milestones_are_checked_against_motion_evidence():
    failed = dict(success=False, stages={"grasp": False}, audit_passed=False)
    assert conflicts(failed, None) == []
    assert conflicts(failed, audit(*trace(45., extraction=0.))) == []
    later_loss = dict(failed, stages={"grasp": True, "transport": False})
    short = audit(*trace(45., extraction=.08))
    assert conflicts(later_loss, short) == ["extraction_100mm"]
    assert conflicts(later_loss, None) == ["extraction_100mm"]
    a, b, phases = trace(45.)
    a[3*HZ:, 3] -= .08
    dropped = audit(a, b, phases)
    assert dropped["extraction_100mm"] and not dropped["hold_consistent"]
    assert conflicts(later_loss, dropped) == []
    success = dict(later_loss, success=True, stages={"grasp": True, "transport": True})
    assert set(conflicts(success, dropped)) == {"audit_passed", "hold_consistent", "release_consistent"}
    assert conflicts(dict(success, audit_passed=True), audit(*trace(45.))) == []
    assert conflicts(later_loss, audit(*trace(60.))) == []
    assert conflicts(later_loss, audit(*trace(61.5))) == ["jaw_stop_conflict"]
    assert conflicts(dict(failed, nmpc={"failures": 1}), None) == ["nmpc_failures"]


@pytest.mark.parametrize("column,value", [(0, 0.), (1, 3.), (20, -.003), (20, np.nan)])
def test_reject_unpaired_or_corrupt_flight_data(column, value):
    a, b, phases = trace()
    b[2*HZ, column] = value
    with pytest.raises(ValueError):
        audit(a, b, phases)
    with pytest.raises(ValueError):
        audit(a[1:], b[:-1], phases[:-1])
