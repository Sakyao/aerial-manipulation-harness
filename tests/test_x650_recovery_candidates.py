"""Deterministic synthetic observations only. No physical or VLM claims."""
import json

import numpy as np
import pytest

from ambench_harness.x650 import recovery_candidates as rc


def stream(height):
    n = rc.HANDOFF+1
    a, b = np.zeros((n, 17)), np.zeros((n, 29))
    t = np.arange(n)/rc.HZ
    a[:, 0] = b[:, 0] = t
    a[:, 7] = a[:, 14] = b[:, 8] = 1.
    anchor = [.005, 0., .004]
    a[:, 1:4] = np.subtract([.5, .2, .98], anchor)
    a[:, 8:11] = [.5, .2, .98]
    b[:, 20] = np.where(t < 12., .031, 0.)
    a[:, 15:] = np.where(t < 12., .031, .022 if height else 0.)[:, None]
    step = np.clip((t-13.)/2., 0., 1.)
    a[:, 3] += height*step
    a[:, 10] += (height or .14)*step
    return a, b, anchor


def screen(a, b, anchor, *, grasp=False, eligible=False):
    return rc.screen(a, b, anchor, [0., 0., 1.], grasp=grasp, eligible=eligible)


@pytest.mark.parametrize(("lift", "label"), [(0., "empty_at_handoff"), (.07, "underlift"), (.14, "normal")])
def test_prefix_and_handoff_measurements(lift, label):
    a, b, anchor = stream(lift)
    ok = lift >= .1
    result = screen(a, b, anchor, grasp=ok, eligible=ok)
    assert result["label"] == label and result["excluded"] is None
    assert result["measurements"]["handoff_lift_mm"] == pytest.approx(lift*1000)
    assert result["measurements"]["gap_mm"] == pytest.approx(45.4 if lift else 1.4)
    # The command stamped at the handoff has not yet been applied.
    b[-1, 20] = .031
    assert screen(a, b, anchor, grasp=ok, eligible=ok) == result


@pytest.mark.parametrize("fault", ["opening", "slip", "turned", "revoked", "fell", "displaced",
                                   "uncommanded", "unfinished", "too_close"])
def test_unconfirmed_or_ambiguous_state_does_not_become_a_candidate(fault):
    ok = fault == "revoked"
    empty = fault in ("fell", "displaced", "uncommanded", "too_close")
    a, b, anchor = stream(0. if empty else .14 if ok else .07)
    if fault == "opening":
        a[-12, 15:] = .031
    elif fault == "slip":
        a[-1, 8] += .03
    elif fault == "turned":
        a[-1, 11:15] = rc.Rotation.from_euler("z", .2).as_quat()
    elif fault == "fell":
        a[-100, 3] += .15
    elif fault == "displaced":
        a[-1, 1] += .030
    elif fault == "uncommanded":
        b[:, 20] = .031
    elif fault == "unfinished":
        a[-1, 3] += .05
    elif fault == "too_close":
        a[-1, 10] -= .09
    assert screen(a, b, anchor, grasp=ok)["label"] is None


def test_no_truth_future_commands_or_identity_in_observation():
    a, b, _ = stream(.07)
    packet = rc.observation(a, b)
    a[:, 1:8] = -12345.
    b[:, 21:] = b[-1, 16:21] = -12345.
    assert packet == rc.observation(a, b)
    assert set(packet) == {"next_planned_skill", "history"}
    assert packet["next_planned_skill"] == "transport"
    assert [row["ago_s"] for row in packet["history"]] == [k/10 for k in range(10, -1, -1)]
    for row in packet["history"]:
        assert set(row) == {"ago_s", "base_xyz_xyzw", "tcp_xyz_xyzw", "arm_rad",
                            "finger_m", "previous_ref_xyz_yaw_finger"}
    b[-2, 18] = 3.5
    assert rc.observation(a, b)["history"][-1]["previous_ref_xyz_yaw_finger"][2] == 3.5


def test_bad_clock_or_future_observation_refused():
    a, b, anchor = stream(.07)
    with pytest.raises(ValueError, match="handoff"):
        screen(a[:-1], b[:-1], anchor)
    b[-1, 0] += 1./rc.HZ
    with pytest.raises(ValueError, match="120 Hz"):
        screen(a, b, anchor)


def test_archive_verifier_gates_rejected_view_even_with_recorded_motion(tmp_path, monkeypatch):
    (tmp_path/"case.json").write_text(json.dumps(dict(job="K1", seed=123, scene="scene")))
    (tmp_path/"scene.json").write_text("{}")
    (tmp_path/"states.csv").write_text("camera motion, not a grasp")
    (tmp_path/"result.json").write_text('{"ticks":630}')
    def reject(*args):
        raise ValueError("corrupt pose")
    monkeypatch.setattr(rc.check_l1, "check_episode", reject)
    with pytest.raises(ValueError, match="corrupt pose"):
        rc.extract(tmp_path)
    verified = dict.fromkeys(rc.SETTINGS)
    monkeypatch.setattr(rc.check_l1, "check_episode", lambda p: dict(verified, outcome="no_grasp"))
    row, packet, witness = rc.extract(tmp_path)
    assert row["excluded"] == "no_grasp" and row["label"] is packet is witness is None


def test_commands_include_settle_and_stop_before_observation(tmp_path):
    case = dict(base_init_m=[-.95, -.45, 1.8], destination=[.5, .5, .932])
    grasp = dict(yaw=.2, center=[-.5, -.4, .95])
    (tmp_path/"grasp.json").write_text(json.dumps(grasp))
    _, _, xyz, v, yaw, grip = rc.delivery.trajectory(rc.X650Model("tilt"), np.array(case["base_init_m"]),
                                                    rc.ARM, grasp, case["destination"])
    b = np.zeros((rc.HANDOFF+1, 29))
    b[:, 16:21] = np.c_[xyz, yaw, grip][:len(b)]
    refs = rc._prefix(tmp_path, case, b)
    assert refs.shape == (rc.HANDOFF+rc.HZ, 12)
    np.testing.assert_allclose(refs[:, 0], np.arange(-rc.HZ, rc.HANDOFF)/rc.HZ)
    np.testing.assert_allclose(refs[:rc.HZ, 11], rc.l1.OPEN)
    np.testing.assert_allclose(refs[rc.HZ:, 4:7], v[:rc.HANDOFF])
    b[123, 16] += .03
    with pytest.raises(ValueError, match="references"):
        rc._prefix(tmp_path, case, b)


def test_private_export_duplicates_and_controller_confound(tmp_path, monkeypatch):
    records = [tmp_path/name for name in ("empty", "normal", "unattempted")]
    monkeypatch.setattr(rc.stage_trace, "_paths", lambda root, seeds: {0: root})

    def extract(folder):
        row = dict(scene_key="same", setup_key=folder.name, source=str(folder),
                   sha256={"result.json": folder.name}, label=None, excluded=None)
        if folder == records[-1]:
            return dict(row, excluded="no_grasp"), None, None
        height = .14 if folder.name == "normal" else 0.
        a, b, _ = stream(height)
        return dict(row, label="normal" if height else "empty_at_handoff"), rc.observation(a, b), dict(states=a)

    monkeypatch.setattr(rc, "extract", extract)
    export = tmp_path/"pack"
    report = rc.analyze(records, export=export)
    assert report["episodes"] == 3 and report["exclusions"] == dict(no_grasp=1)
    assert report["deviations_with_same_setup_normal"] == report["verified_starts"] == 0
    assert not report["physical_replay_performed"] and not report["policy_called"]
    assert rc._read(export/"operator"/"manifest.json") == report
    public = list((export/"observations").iterdir())
    assert len(public) == 2
    for path in public:
        assert len(bytes.fromhex(path.stem)) == 16
        assert set(rc._read(path)) == {"history", "next_planned_skill"}
        assert (export/"operator"/(path.stem+".npz")).is_file()
    with pytest.raises(FileExistsError):
        rc.analyze(records, export=export)
    with pytest.raises(ValueError, match="Duplicate"):
        rc.analyze(records+[records[0]])
