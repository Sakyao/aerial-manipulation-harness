"""Kinematic paired records for the carry comparison. These are not physics results."""

import json
import numpy as np
import pytest

from ambench_harness.x650 import compare_carry as cc, delivery, stage_trace


def record(offset):
    t = np.arange(cc.TICKS) / cc.HZ
    phases = np.searchsorted(delivery.BOUNDS, t, side="right")
    xyz = np.zeros((cc.TICKS, 3))
    xyz[:, 1] = delivery._blend(t, 17.5, 31.75)
    plan = t, phases, xyz, np.gradient(xyz, 1./cc.HZ, axis=0), t*0., t*0.
    if offset:
        plan = cc.carry_variant.apply(plan, offset_m=offset)
    f = np.zeros((cc.TICKS, 29))
    f[:, 0], f[:, 1], f[:, 8] = t, phases, 1.
    f[:, 16:19] = plan[2]
    s = np.zeros((cc.TICKS, 17))
    s[:, 0], s[:, 7], s[:, 14] = t, 1., 1.
    s[:, 8:11] = s[:, 1:4] = plan[2]
    s[:, 1] -= .01
    s[:, 3] -= .02
    report = dict(anchors={"stock": [.01, 0., 0.]})
    events = {name: stage_trace.snapshot(i, s, f, report, "stock")
              for name, i in (("transport_handoff", 2099), ("place_handoff", 3869), ("retreat_handoff", 4469))}
    camera = dict(depth=np.ones((2, 2)), mask=np.ones((2, 2), bool), camera_to_world=np.eye(4),
                  K=np.eye(3), rgb=np.zeros((2, 2, 3), np.uint8))
    return dict(path="synthetic", sha256={}, settings={"controller": "arc_nmpc"},
                verified=dict(job="I1", seed=201, carry_offset_m=offset, surface_profile="flat",
                              outcome="delivery_success", success=True, stages={"transport": True}),
                evidence=dict(video="not_recorded", audit_passed=True, conflicts=[],
                              unconflicted_delivery=True, successful_delivery_video=False),
                mass_kg=.08, scene_sha256="same", frames=[camera], states=s, flight=f,
                allocation=np.zeros((cc.TICKS, 18)), velocity=plan[3], events=events,
                segments={"transport": {"command_stop_exclusive": 3870}}, dropped=False,
                object=s[:, 1:4] + report["anchors"]["stock"])


def test_measured_motion_is_not_assumed_to_equal_commands():
    a, b = record(0.), record(.08)
    b["frames"][0]["rgb"][0, 1] = 32
    # Left is negative X for a nominal path in positive Y.
    b["states"][cc.MID, 8] += .003
    b["object"][cc.MID, 0] += .005
    pair = cc._pair(a, b)
    assert pair["matched_transport_start"]
    assert pair["prefix"]["status"] == "exact_logged"
    assert pair["camera"]["policy_inputs_exact"] and not pair["camera"]["exact"]["rgb"]
    assert pair["motion"]["reference"]["midpoint_change_mm"] == pytest.approx(80.)
    assert pair["motion"]["tcp"]["midpoint_change_mm"] == pytest.approx(77.)
    assert pair["motion"]["object"]["midpoint_change_mm"] == pytest.approx(75.)
    assert pair["variant"]["relative_change"]["max_mm"] == pytest.approx(2.)
    assert pair["handoffs"]["place_handoff"]["tcp_mm"] == 0.
    json.dumps(cc.summarize([pair]), allow_nan=False)


@pytest.mark.parametrize("field,col", [("states", 2), ("flight", 5), ("flight", 18),
                                       ("flight", 24), ("flight", 27), ("allocation", 17)])
def test_tolerance_never_counts_as_identical(field, col):
    a, b = record(0.), record(.08)
    b[field][cc.START-1, col] += 5e-8
    pair = cc._pair(a, b)
    assert pair["prefix"]["status"] == "within_tolerance_only"
    assert not pair["matched_transport_start"]
    b[field][cc.START-1, col] += 2e-5
    assert cc._prefix(a, b)["status"] == "different"


def test_change_at_intervention_state_or_after_return_matters():
    a, b = record(0.), record(.08)
    b["states"][cc.START, 2] += .001
    pair = cc._pair(a, b)
    assert pair["prefix"]["status"] == "exact_logged" and not pair["matched_transport_start"]
    b["states"][cc.START, 2] -= .001
    b["flight"][-1, 16] += .001
    assert not cc._pair(a, b)["matched_transport_start"]


@pytest.mark.parametrize("field", ["seed", "offset", "profile", "camera", "controller", "scene", "mass"])
def test_incompatible_pair_rejected(field):
    a, b = record(0.), record(.08)
    if field == "seed":
        b["verified"]["seed"] += 1
    elif field == "offset":
        b["verified"]["carry_offset_m"] = 0.
    elif field == "profile":
        b["verified"]["surface_profile"] = "curved"
    elif field == "camera":
        b["frames"][0]["K"][0, 0] += 1.
    elif field == "controller":
        b["settings"]["controller"] = "linear"
    elif field == "scene":
        b["scene_sha256"] = "other"
    else:
        b["mass_kg"] *= 2
    with pytest.raises(ValueError):
        cc._pair(a, b)


def test_rgb_independent_depth_mismatch_and_rejection_stay_in_all_orders():
    a, b = record(0.), record(.08)
    b["frames"][0]["depth"][0, 0] += 1e-7
    pair = cc._pair(a, b)
    assert pair["prefix"]["status"] == "exact_logged" and not pair["matched_transport_start"]
    b["verified"].update(outcome="no_grasp", success=False, stages={"transport": None})
    b["evidence"].update(unconflicted_delivery=False)
    b["events"] = {}
    del b["states"]
    rejected = cc._pair(a, b)
    assert rejected["motion"] is None and rejected["variant"]["relative_change"] is None
    summary = cc.summarize([rejected])
    assert summary["all_orders"]["baseline_only"] == 1 and summary["matched_orders"]["n"] == 0
    assert summary["matched_midpoint_change_mm"]["object"] is None


def test_conflicting_motion_cannot_be_a_success_video_or_erase_a_recorded_score():
    a, b = record(0.), record(.08)
    a["evidence"].update(video="verified", successful_delivery_video=True)
    b["evidence"].update(video="verified", audit_passed=False, conflicts=["audit_passed"],
                         unconflicted_delivery=False)
    pair = cc._pair(a, b)
    summary = cc.summarize([pair])
    assert pair["variant"]["evidence"]["conflicts"] == ["audit_passed"]
    assert summary["all_orders"]["baseline"] == summary["all_orders"]["variant"] == 1
    assert summary["matched_orders"]["n"] == 1
    baseline, variant = [summary["evidence"][k] for k in ("baseline", "variant")]
    assert baseline["videos_verified"] == variant["videos_verified"] == 1
    assert baseline["successful_delivery_videos"] == [
        dict(job="I1", seed=201, path="synthetic/overview.mp4")]
    assert variant["conflicted"] == 1 and not variant["successful_delivery_videos"]


def test_no_partial_intersection_or_bypass_of_precheck(tmp_path, monkeypatch):
    roots = tmp_path/"straight", tmp_path/"bend"
    for seed, root in zip([201, 202], roots):
        root.mkdir()
        (root/"case.json").write_text(json.dumps({"job": "K1", "seed": seed}))
    with pytest.raises(ValueError, match="jobs and seeds"):
        cc.compare(roots[0], peer=roots[1])
    (roots[1]/"case.json").write_text((roots[0]/"case.json").read_text())

    def reject(_path, **_kwargs):
        raise ValueError("Bad baseline")

    monkeypatch.setattr(cc.check_l1, "check_episode", reject)
    with pytest.raises(ValueError, match="Bad baseline"):
        cc.compare(roots[0], peer=roots[1])
