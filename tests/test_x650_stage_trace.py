"""Small kinematic fixtures for the X650 offline event audit. No physics runs."""
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import stage_trace as audit, workcell


def fixture():
    case = workcell.make_case(201, "K1")
    target = case["target"]
    source = np.array([-.5, -.52, .944])
    dest = np.array(case["destination"]) + [0., 0., .024]
    anchor = [.002, 0., .01]
    report = dict(seed=case["seed"], objects={target: source.tolist()}, anchors={target: anchor},
                  rotations={target: [1., 0., 0., 0.]}, sizes={target: [.05, .05, .048]},
                  receiver="tray", destination=case["destination"])
    phases = np.repeat(audit.PHASES, [240, 120, 120, 120, 120])
    t = np.arange(len(phases))/audit.HZ
    center = source + np.clip(t-2., 0., 1.)[:, None]*(dest-source)
    center[:, 2] += .14*(np.clip(t, 0., 1.)-np.clip(t-3., 0., 1.))
    a = np.zeros((len(t), 17))
    a[:, 0] = t
    a[:, 1:4] = center-anchor
    a[:, 7] = 1.
    a[:, 8:11] = center + [0., 0., .005]
    a[:, 10] += np.clip(t-5., 0., .16)
    a[:, 11:15] = Rotation.from_euler("y", np.pi/2).as_quat()
    a[:, 15:] = np.where(t < 4., .0218, .031)[:, None]
    return case, report, a, phases


def test_grasp_and_delivery_confirmations_are_measured_not_planned():
    case, report, a, phases = fixture()
    verdict = workcell.score(case, report, a, phases)
    assert verdict["success"]
    events, starts = audit._judged_events(case, report, a, phases, verdict)
    assert events["grasp_confirmed"]-events["hold_start"] == 60
    assert events["grasp_confirmed"] < events["transport_handoff"] == 239
    assert events["place_handoff"] == 359
    assert events["released"] == events["place_stable_from"] == 480
    assert events["place_confirmed"] == 540 < events["retreat_handoff"] == 599
    assert events["retreat_confirmed"] - events["retreat_stable_from"] == 60
    segments = audit.segments(starts, events, len(a))
    assert segments["place"]["command_duration_s"] == 2.
    assert segments["place"]["time_to_confirmation_s"] == 1.5
    assert segments["retreat"]["command_start_tick"] == 600
    a[480:490, 15:] = .0218
    later, _ = audit._judged_events(case, report, a, phases, verdict)
    assert later["place_confirmed"] == 550 and later["retreat_handoff"] == 599


def test_unqualified_and_revoked_events_are_not_handoffs():
    case, report, a, phases = fixture()
    success = workcell.score(case, report, a, phases)
    a[-1, 1] += .005
    with pytest.raises(ValueError, match="event verdict"):
        audit._judged_events(case, report, a, phases, success)
    result = workcell.score(case, report, a, phases)
    events, _ = audit._judged_events(case, report, a, phases, result)
    assert "retreat_handoff" in events and "retreat_confirmed" not in events
    a[phases == "pick", 15:] = 0.
    result = workcell.score(case, report, a, phases)
    events, starts = audit._judged_events(case, report, a, phases, result)
    assert events == {"pick_start": 0}
    assert not audit.segments(starts, events, len(a))["transport"]["eligible"]


def test_pair_requires_same_geometry_and_accounts_for_anchors_and_quaternion_sign():
    case, report, a, _ = fixture()
    flight = np.zeros((len(a), 29))
    snap = audit.snapshot(0, a, flight, report, case["target"])
    np.testing.assert_allclose(snap["object_center_m"], report["objects"][case["target"]])
    first = dict(verified=dict(job="K1", seed=201), scene_sha256="same", events={"start": snap})
    second = deepcopy(first)
    moved = second["events"]["start"]
    moved["tick"] += 3
    moved["arm_rad"][2] += .1
    moved["tcp_m"][1] += .003
    moved["object_center_m"][2] -= .004
    moved["tcp_xyzw"] = [-q for q in moved["tcp_xyzw"]]
    second["verified"]["controller"] = "arc_nmpc"
    first["events"]["missing_from_second"] = snap
    pair = audit.compare(first, second)
    assert pair["only_first"] == ["missing_from_second"] and "controller" in pair["different_settings"]
    diff = pair["events"]["start"]
    assert diff["delta_s"] == .025 and diff["arm_max_abs_rad"] == .1
    assert diff["tcp_mm"] == pytest.approx(3.) and diff["object_mm"] == pytest.approx(4.)
    assert diff["tcp_rad"] == pytest.approx(0.)
    json.dumps(pair, allow_nan=False)
    second["scene_sha256"] = "other"
    with pytest.raises(ValueError, match="scene"):
        audit.compare(first, second)
    second["scene_sha256"] = "same"
    second["verified"]["seed"] = 202
    with pytest.raises(ValueError, match="seed"):
        audit.compare(first, second)


def test_rejected_observation_has_no_executable_stage_or_invented_hold(tmp_path, monkeypatch):
    case, report, _, _ = fixture()
    out = tmp_path/"K1"/"K1-201"
    out.mkdir(parents=True)
    for name, value in (("case", case), (case["scene"], report), ("result", {"ticks": 630})):
        (out/(name+".json")).write_text(json.dumps(value))
    def check(_path, *, video, **_kw):
        assert video is True
        return dict(outcome="no_grasp", success=False, stages={"grasp": False},
                    audit_passed=None, video="not_recorded")

    monkeypatch.setattr(audit.check_l1, "check_episode", check)
    row = audit.analyze(tmp_path, seeds=[201])
    assert row["physical_resumption"] is False
    first = row["episodes"][0]["first"]
    assert first["recorded_ticks"] == 630 and first["events"] == {} and first["segments"] == {}
    assert not first["evidence"]["successful_delivery_video"]
    with pytest.raises(ValueError, match="Missing"):
        audit.analyze(tmp_path, seeds=[201, 202])
    (out.parent/"failure.txt").touch()
    with pytest.raises(ValueError, match="failure"):
        audit.analyze(tmp_path)


def test_missing_recording_and_unverified_metadata_fail_closed(tmp_path, monkeypatch):
    def check(folder, *, video, **_kw):
        assert video
        audit.check_l1._video(folder)

    monkeypatch.setattr(audit.check_l1, "check_episode", check)
    with pytest.raises(FileNotFoundError, match="video_ticks.csv"):
        audit.episode(tmp_path)
    with pytest.raises(ValueError, match="recording"):
        audit._evidence(dict(video="not_recorded"), dict(video_frames=1008), None)
    with pytest.raises(ValueError, match="recording"):
        audit._evidence(dict(video="unchecked"), dict(video_frames=1008), None)


def test_original_verdict_independent_of_video_and_motion_evidence():
    verified = dict(success=True, stages={"grasp": True}, video="verified", audit_passed=True)
    result = dict(ticks=5040, video_frames=1008)
    motion = dict(hold_consistent=True, release_consistent=True, extraction_100mm=True,
                  jaw_stop_conflict=False)
    assert audit._evidence(verified, result, motion)["successful_delivery_video"]
    for key in motion:
        flagged = audit._evidence(verified, result, dict(motion, **{key: not motion[key]}))
        assert key in flagged["conflicts"]
        assert not flagged["successful_delivery_video"] and not flagged["unconflicted_delivery"]
    assert verified["success"] is True
    conflict = audit._evidence(dict(verified, audit_passed=False), result, motion)
    assert conflict["conflicts"] == ["audit_passed"] and not conflict["successful_delivery_video"]
    absent = audit._evidence(dict(verified, video="not_recorded"), dict(result, video_frames=0), motion)
    assert absent["unconflicted_delivery"] and not absent["successful_delivery_video"]
    short = audit._evidence(dict(verified, success=False, stages={"grasp": False}),
                            dict(ticks=630, video_frames=126), None)
    assert not short["successful_delivery_video"] and short["video"] == "verified"
    assert short["conflicts"] == []
    later = audit._evidence(dict(verified, success=False, audit_passed=False), result,
                            dict(motion, extraction_100mm=False, release_consistent=False))
    assert later["conflicts"] == ["extraction_100mm"]
