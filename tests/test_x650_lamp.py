"""Synthetic event streams. Passing one of these is not a simulated delivery."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import lamp


def trace(job="I2"):
    case = lamp.make_case(job)
    poses = {"new_lamp": np.array(lamp.SUPPLY)}
    if job == "I3":
        poses["old_lamp"] = np.array(lamp.SEAT)
    rows = []
    marks = {}
    tcp = (poses["old_lamp"] if job == "I3" else poses["new_lamp"]) - [.16, 0., 0.]

    def move(point, hold=None, seconds=1.):
        nonlocal tcp
        for xyz in np.linspace(tcp, point, round(120*seconds), endpoint=True):
            if hold:
                poses[hold] = xyz
            rows.append([*xyz, .0213 if hold else .031, *poses["new_lamp"], *poses.get("old_lamp", [])])
        tcp = np.asarray(point)

    for old in ([True, False] if job == "I3" else [False]):
        key = "old" if old else "new"
        name = key+"_lamp"
        src = poses[name]
        dst = np.array(lamp.RECYCLE if old else lamp.SEAT)
        move(src-[.16, 0., 0.])
        move(src)
        marks[key+"_grasp"] = len(rows)
        move(src, name)
        move(src+([-.14, 0., 0.] if old else [0., 0., .14]), name)
        move(tcp, name)
        move([-.46, tcp[1], tcp[2]], name)
        marks[key+"_transit"] = len(rows)
        move([-.46, dst[1], dst[2]], name, 2.)
        move(dst-[.13, 0., 0.], name)
        marks[key+"_insert"] = len(rows)
        move(dst, name)
        move(dst, name)
        marks[key+"_release"] = len(rows)
        move(dst)
        move(dst-[.17, 0., 0.])
        move(tcp)
    a = np.asarray(rows)
    q = np.tile([0., 0., 0., 1.], (len(a), 1))
    args = dict(case=case, t=np.arange(len(a))/120, tcp=np.c_[a[:, :3], q],
                fingers=np.repeat(a[:, 3:4], 2, axis=1), new_lamp=np.c_[a[:, 4:7], q])
    if job == "I3":
        args["old_lamp"] = np.c_[a[:, 7:10], q]
    return args, marks


@pytest.mark.parametrize("job", ["I2", "I3"])
def test_ordered_measured_delivery(job):
    args, _ = trace(job)
    report = lamp.score(**args)
    assert report["success"] and all(report["stages"].values())
    assert list(report["events_s"].values()) == sorted(report["events_s"].values())
    assert len(report["stages"]) == (8 if job == "I3" else 4)
    assert report["measurements"]["new"]["final_depth_m"] == pytest.approx(.030)
    assert report["contact_verified"] is None and not report["electrical_tested"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("fault", ["half", "reversed", "roll", "offset", "over", "hover",
                                   "open_only", "gripper_support", "shake", "withdraw_short",
                                   "withdraw_soon", "reclose", "drop", "jump", "slip"])
def test_bad_installations(fault):
    args, m = trace()
    p, hand, fingers = args["new_lamp"], args["tcp"], args["fingers"]
    release, enter, carry = m["new_release"], m["new_insert"], m["new_transit"]
    if fault in ("half", "offset", "over", "hover"):
        axis, delta = {"half": (0, -.015), "offset": (1, .009), "over": (0, .008), "hover": (2, .006)}[fault]
        for values in (p, hand):
            values[enter:, axis] += delta
    elif fault in ("roll", "reversed"):
        angle_axis = "x" if fault == "roll" else "z"
        p[enter:, 3:] = hand[enter:, 3:] = Rotation.from_euler(angle_axis, np.pi).as_quat()
    elif fault == "open_only":
        p[:, :3] = lamp.SUPPLY
    elif fault == "gripper_support":
        fingers[release:] = .0213
    elif fault == "shake":
        p[release+140:release+180, 1] += .004
    elif fault == "withdraw_short":
        hand[release:, 0] = lamp.SEAT[0]-.08
    elif fault == "withdraw_soon":
        hand[release:, 0] = lamp.SEAT[0]-.15
        hand[release+80:, 0] = lamp.SEAT[0]
    elif fault == "reclose":
        fingers[release+20:release+45] = .0213
    elif fault == "drop":
        p[carry:carry+65, 2] -= .08
    elif fault == "jump":
        p[carry:carry+15, 0] += .075
        hand[carry:carry+15, 0] += .075
    elif fault == "slip":
        fingers[carry:carry+35] = 0.
    result = lamp.score(**args)
    assert not result["success"] and False in result["stages"].values()


@pytest.mark.parametrize("fault", ["left", "wrong_tray", "disturbed", "spare_moved", "swap", "not_clear"])
def test_no_bypass_of_old_lamp_recovery(fault):
    args, m = trace("I3")
    old, new = args["old_lamp"], args["new_lamp"]
    if fault == "left":
        old[:, :3] = lamp.SEAT
    elif fault == "wrong_tray":
        old[m["old_release"]:, 1] = lamp.SUPPLY[1]
    elif fault == "disturbed":
        old[m["new_insert"]:, 2] -= .1
    elif fault == "spare_moved":
        new[m["old_transit"]:m["old_release"], 0] -= .08
    elif fault == "swap":
        args["old_lamp"], args["new_lamp"] = new, old
    elif fault == "not_clear":
        args["tcp"][m["old_release"]:m["new_grasp"], 0] = lamp.RECYCLE[0]
    assert not lamp.score(**args)["success"]


@pytest.mark.parametrize("fault", ["time", "pose", "finger", "missing", "variant"])
def test_missing_or_damaged_evidence(fault):
    args, _ = trace("I3")
    if fault == "time":
        args["t"][100] += .001
    elif fault == "pose":
        args["new_lamp"][0, 3:] = 0.
    elif fault == "finger":
        args["fingers"][0, 0] = .035
    elif fault == "missing":
        del args["old_lamp"]
    elif fault == "variant":
        args["case"]["version"] = "pin-v6"
    with pytest.raises(ValueError):
        lamp.score(**args)
