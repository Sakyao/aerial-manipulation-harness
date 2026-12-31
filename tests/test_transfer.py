"""Continuous delivery must not be scored on lift or release alone."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.unified import build_cases, missions
from scipy.spatial.transform import Rotation
from ambench_harness.unified.transfer import PlacementJudge


def test_pilot_reset_respects_mpc_height_and_preserves_wrist_orientation():
    pytest.importorskip("pxr")
    from ambench_harness.unified import robot_model
    from ambench_harness.unified.transfer import initialize_hover

    case, = build_cases({"mission": "work_order", "jobs": ["K1"], "seeds": [101]})
    arm = np.deg2rad(case["arm_init_deg"])
    robot = robot_model()
    transform, links = robot.fk(arm)
    previous, _ = robot.fk(np.deg2rad([115., 90., 63., 0.]))
    np.testing.assert_allclose(transform[:3, :3], previous[:3, :3], atol=1e-6)
    assert .10 <= transform[2, 3] <= 2.5
    assert np.all((robot.limits[:, 0] < arm) & (arm < robot.limits[:, 1]))
    chassis = links[robot.base]
    vertices = robot.mesh[robot.base] @ chassis[:3, :3].T + chassis[:3, 3]
    front = vertices[:, 0].max() - transform[0, 3]
    for x in (case["layout"][case["task"]][0], case["destination"][0]):
        assert x + front < -.70 < x - missions.order_for(case).half_side
    writes = {}
    solver = SimpleNamespace(set=lambda k, key, value: writes.update({(k, key): value.copy()}))
    base = [-1., -.5, 1.2]
    initialize_hover(SimpleNamespace(N=2, ocp_solver=solver), base, arm)
    assert len(writes) == 5
    for k in range(3):
        np.testing.assert_allclose(writes[k, "x"], np.r_[base, np.zeros(9), arm])
        if k < 2:
            np.testing.assert_allclose(writes[k, "u"], np.r_[np.zeros(6), arm])


@pytest.mark.parametrize("phase,limit", [("pick", 18.), ("carry", 46.)])
def test_pilot_timeout_stops_before_next_action(tmp_path, phase, limit):
    from ambench_harness.unified.transfer import TransferTrial

    case, = build_cases({"mission": "work_order", "jobs": ["K1"], "seeds": [101]})
    trial = TransferTrial(dict(case=case, method="geometry", output=tmp_path,
                               duration=18., reference=tmp_path))
    trial.phase, trial.carry_start = phase, 10.
    previous = np.zeros(8)
    assert trial.update({"time_s": limit}, {}, None, previous, None, None) is previous
    assert trial.done and not trial.success and trial.outcome == phase + "_timeout"


@pytest.mark.parametrize("spec", [{"mission": "cube_transfer", "seeds": [1]},
                                   {"mission": "station_pick", "tasks": ["lemon"], "seeds": [101]},
                                   {"mission": "work_order", "seeds": [101]}, {"seeds": [101]}])
def test_cli_rejects_obsolete_manifests(tmp_path, spec):
    from ambench_harness.grasp_eval import main
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(SystemExit):
        main(["--unified", "--cases", str(path), "--methods", "geometry", "--dry-run"])


def test_landing_zone_independent_of_spawn_yaw():
    case, = build_cases({"mission": "work_order", "jobs": ["K1"], "seeds": [101]})
    straight = PlacementJudge(case, [.05]*3)
    rotated = PlacementJudge(case, [.05*np.sqrt(2), .05*np.sqrt(2), .05])
    for dx in (.12, .16):
        p = straight.center + [dx, 0., .2]
        assert straight.arrived(p) == rotated.arrived(p) == (dx < .15)


def test_empty_pick_does_not_reveal_judgement_to_controller(tmp_path):
    from ambench_harness.unified.transfer import TransferTrial

    case, = build_cases({"mission": "work_order", "jobs": ["K1"], "seeds": [101]})
    target = case["target"]
    paths = []
    for held in (False, True):
        trial = TransferTrial(dict(case=case, method="geometry", output=tmp_path,
                                   duration=18., reference=tmp_path))
        trial.start_task({}, dict(objects={target: [0., 0., .95]}, sizes={target: [.05]*3},
                                  anchors={target: [0.]*3}, rotations={target: [1., 0., 0., 0.]},
                                  receiver=case["receiver"], destination=case["destination"]))
        trial.adapter = SimpleNamespace(gripper=SimpleNamespace(tip_offset=np.zeros(3)))
        trial.command = np.array([-.25, -.52, 1.1, 1., 0., 0., 0., -1.])
        if held:
            trial._on_hold(3.)
        assert not trial.done
        path = []
        for t in (4., 18., 20., 21.):
            trial._finish_lift(t)
            trial.command = trial.steps.popleft().goal
            path.append(trial.command)
        assert not trial.success
        paths.append(np.stack(path))
    np.testing.assert_array_equal(*paths)
    np.testing.assert_allclose(paths[0][:, -1], [-1., -1., 1., 1.])


@pytest.mark.parametrize("fault,result", [
    (None, "delivery_success"), ("miss", "extraction_not_held"),
    ("drop", "dropped_in_transit"), ("closed", "not_released"),
    ("outside", "outside_tray"), ("floating", "placement_not_stable"),
    ("no_retreat", "placement_not_stable"), ("moving", "placement_not_stable"),
])
def test_ordered_physical_score(fault, result):
    case, = build_cases({"mission": "work_order", "jobs": ["K1"], "seeds": [101]})
    judge = PlacementJudge(case, [.05]*3)
    hand = SimpleNamespace(open_width=.09, closed_width=.002, tip_offset=np.zeros(3))
    judge.attitude = Rotation.identity()

    def tool(xyz):
        return np.r_[xyz, 1., 0., 0., 0.]
    judge.stages["grasp"] = fault != "miss"
    point = judge.center.copy()
    high = point + [0, 0, .14]
    judge.observe("carry", 0., point if fault == "drop" else high, tool(high), .05, hand)
    judge.finish_transport(high)
    judge.observe("lower", 1., high, tool(high), .05, hand)
    width = .05 if fault == "closed" else .09
    judge.observe("open", 2., point, tool(point), width, hand)
    judge.observe("open", 2.6, point, tool(point), width, hand)
    if fault == "outside":
        point[0] += .3
    if fault == "floating":
        point[2] += .12
    for t in (3., 3.25, 3.5):
        if fault == "moving":
            point[1] += .01
        judge.observe("retreat", t, point, tool(point if fault == "no_retreat" else high), width, hand)
    assert judge.outcome() == result
