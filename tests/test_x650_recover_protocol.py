"""Synthetic measurements for the K1 recovery protocol, no Isaac or VLM claims."""
import copy
import itertools
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import delivery, recover_protocol as p, recover_run as run, workcell


def trace(short=False, correction=0.):
    case = workcell.make_case(201, "K1")
    target = case["target"]
    source = np.array([-.50, -.52, .944])
    anchor = [.002, -.001, .010]
    scene = dict(seed=case["seed"], objects={target: source.tolist()}, anchors={target: anchor},
                 rotations={target: [1., 0., 0., 0.]}, sizes={target: [.05, .05, .048]},
                 receiver="tray", destination=case["destination"])
    a = np.zeros((p.LENGTH, 17))
    t = np.arange(p.LENGTH)/p.HZ
    a[:, 0] = t
    goal = np.array(case["destination"]) + [0., -p.SHORT_M if short else 0., .024]
    blend = delivery._blend
    center = source + blend(t, 17.5, 31.75)[:, None]*(goal-source)
    center[:, 1] += correction*blend(t, 32.25, 36.25)
    center[:, 2] = (source[2] + .14*blend(t, 13.1, 15.8)
                    - (.14+source[2]-goal[2])*blend(t, 36.75, 39.))
    a[:, 1:4] = center-anchor
    a[:, 7] = 1.
    a[:, 8:11] = center+[0., 0., .005]
    a[:, 10] += .16*blend(t, 41.75, 45.)
    a[:, 11:15] = Rotation.from_euler("y", np.pi/2).as_quat()
    a[:, 15:] = np.where((t >= 12.) & (t < 39.75), .0218, .031)[:, None]
    b = np.zeros((p.LENGTH, 29))
    b[:, 0] = t
    b[:, 8] = 1.
    return case, scene, dict(states=a, flight=b, velocities=np.zeros((len(a), 3)))


def camera():
    return dict(rgb=np.zeros((6, 8, 3), dtype=np.uint8), depth=np.ones((6, 8)), K=np.eye(3),
                camera_to_world=np.eye(4), frame=15, mask=np.ones((6, 8), dtype=bool))


def test_path_preserves_initial_commands_and_both_have_same_budget():
    nominal = delivery.trajectory(run.X650Model("tilt"), np.array([-1., -.4, 1.78]), run.ARM,
        dict(center=[-.50, -.46, .96], yaw=.8), [-.51, .53, .932])
    base = p.path(nominal, "nominal")
    short = p.path(nominal, "short")
    revised = p.path(nominal, "short", [0., p.SHORT_M])
    for i in range(len(base)):
        assert base[i].shape[0] == revised[i].shape[0] == p.LENGTH == 5580
        np.testing.assert_array_equal(base[i][:p.HANDOFF], nominal[i][:p.HANDOFF])
        np.testing.assert_array_equal(short[i][:p.START], nominal[i][:p.START])
        np.testing.assert_array_equal(short[i][:p.HANDOFF], revised[i][:p.HANDOFF])
        suffix = nominal[i][p.HANDOFF:] + (p.EXTRA/p.HZ if i == 0 else 0)
        np.testing.assert_allclose(base[i][p.HANDOFF+p.EXTRA:], suffix)
        np.testing.assert_allclose(revised[i][p.HANDOFF+p.EXTRA:], suffix)
    for plan in (short, revised):
        np.testing.assert_array_equal(plan[2][:, 2], base[2][:, 2])
        np.testing.assert_array_equal(plan[5], base[5])
        assert np.max(np.linalg.norm(plan[3][p.START:p.HANDOFF+p.EXTRA], axis=1)) < .15
    np.testing.assert_allclose(short[2][p.HANDOFF]-base[2][p.HANDOFF], [0., -p.SHORT_M, 0.])
    np.testing.assert_allclose(short[2][-1]-base[2][-1], [0., -p.SHORT_M, 0.])
    with pytest.raises(ValueError):
        p.path(nominal, "short", [.30, .01])


@pytest.mark.parametrize("condition,agent", list(itertools.product(p.CONDITIONS, p.AGENTS)))
def test_measured_handoff_and_final_delivery_judge(condition, agent):
    short = condition == "short"
    case, scene, raw = trace(short)
    history = raw["states"][:p.HANDOFF+1]
    first = p.classify(case, scene, history, condition)
    assert first["verified"] and first["held"] and first["grasp"]
    assert first["transport"] is (not short)
    packet = p.observation(history, camera(), case["destination"])
    action = p.validate(p.decide(packet, agent))
    assert (action["skill"] == "translate") == (short and agent == "feedback")
    _, _, final = trace(short, action["delta_xy_m"][1])
    np.testing.assert_array_equal(history, final["states"][:p.HANDOFF+1])
    score = p.score(case, scene, final["states"], action)
    assert score["success"] == (not short or agent == "feedback")
    if score["success"]:
        assert all(score["stages"].values())
    else:
        assert score["outcome"] == "transport_missed_zone"
    assert first["transport"] is (not short)


def test_truth_not_requested_condition_controls_eligibility():
    case, scene, raw = trace()
    history = raw["states"][:p.HANDOFF+1]
    assert not p.classify(case, scene, history, "short")["verified"]
    history[-1, 15:] = .031
    assert not p.classify(case, scene, history, "nominal")["verified"]
    with pytest.raises(ValueError):
        p.classify(case, scene, history[:-1], "nominal")


def test_blind_packet_has_only_legal_data_and_rejects_extra_fields_and_wrong_images():
    case, _, raw = trace(True)
    history = raw["states"][:p.HANDOFF+1]
    frame = camera()
    goal = case["destination"]
    packet = p.observation(history, frame, goal)
    assert set(packet) == {"instruction", "next_skill", "destination_m", "wrist", "history",
                           "max_shift_m", "budget_s"}
    assert set(packet["wrist"]) == {"rgb_png", "depth_mm_png", "K", "camera_to_world"}
    assert len(packet["history"]) == 11
    assert all(set(s) == {"ago_s", "tcp_xyz_xyzw", "finger_travel_m"} for s in packet["history"])
    assert packet["history"][0]["ago_s"] == 1. and packet["history"][-1]["ago_s"] == 0.
    history[:, 1:8] = -999.
    frame["mask"][:] = False
    frame["frame"] = 7539
    assert p.observation(history, frame, goal) == packet
    run._verify_packet(json.loads(json.dumps(packet)), history, frame, goal)
    leaked = copy.deepcopy(packet)
    leaked["history"][0]["truth"] = True
    with pytest.raises(ValueError, match="Non-sensor"):
        run._verify_packet(leaked, history, frame, goal)
    frame["rgb"][0, 0, 0] = 201
    with pytest.raises(ValueError, match="image mismatch"):
        run._verify_packet(packet, history, frame, goal)
    with pytest.raises(ValueError):
        p.observation(raw["states"], frame, goal)
    history[-1, 15:17] = .031
    uncertain = p.decide(p.observation(history, frame, goal), "feedback")
    assert uncertain["diagnosis"] == "uncertain" and uncertain["skill"] == "continue"


@pytest.mark.parametrize("changes", [
    dict(skill="translate"), dict(delta_xy_m=[.1, 0.]), dict(skill="translate", delta_xy_m=[.3, .3]),
    dict(delta_xy_m=[False, False]), dict(skill="translate", delta_xy_m=[float("nan"), .1]),
    dict(seed=201), dict(diagnosis="oracle")])
def test_action_budget_and_allowlist(changes):
    with pytest.raises(ValueError):
        p.validate(dict(p.decide({}, "continue"), **changes))


def test_replay_uses_complete_causal_prefix_and_respects_quaternion_sign():
    a = trace(True)[-1]
    b = copy.deepcopy(a)
    b["states"][p.HANDOFF+1:, 1] += .30
    b["states"][:, 4:8] *= -1.
    b["flight"][p.HANDOFF:, 16] += .30
    assert p.compare(a, b, p.HANDOFF)["passed"]
    b["states"][p.HANDOFF, 1] += .004
    assert not p.compare(a, b, p.HANDOFF)["passed"]
    assert p.compare(a, b, p.START)["passed"]
    b["flight"][42, 16] += .001
    assert not p.compare(a, b, p.START)["passed"]
    with pytest.raises(ValueError):
        p.compare(a, dict(b, states=b["states"][:p.START]), p.START)


def test_denominators_gains_and_harm_are_separate():
    def group(seed, normal, short):
        cases = {}
        for condition, row in zip(p.CONDITIONS, (normal, short)):
            cases[condition] = {agent: dict(final=dict(success=ok, recovered=True, detected=i == 1,
                                                     intervened=i == 1))
                                for i, (agent, ok) in enumerate(zip(p.AGENTS, row))}
        return dict(seed=seed, matched=True, cases=cases)
    excluded = dict(seed=202, matched=False)
    assert p.aggregate([excluded])["by_condition"]["short"]["net_gain"] is None
    result = p.aggregate([group(201, (True, False), (False, True)), excluded,
                          group(203, (True, True), (True, True))])
    assert result["matched_seeds"] == 2 and result["excluded_seeds"] == [202]
    normal, short = [result["by_condition"][c] for c in p.CONDITIONS]
    assert (normal["feedback_interventions"], normal["lost"], normal["net_gain"]) == (2, 1, -.5)
    assert (short["n"], short["gained"], short["net_gain"]) == (2, 1, .5)


def test_verify_rejects_duplicate_and_incomplete_schedule(tmp_path):
    record = dict(seed=201, condition="nominal", agent="feedback")
    for jobs in ([record]*4, [record]):
        run.save_json(tmp_path/"schedule.json", dict(config=run._config("cpu", True, False),
                                                   seeds=[201], episodes=jobs))
        with pytest.raises(ValueError, match="four matched runs"):
            run.verify(tmp_path)


def test_a_refused_grasp_never_counts_as_a_recovery_trial(tmp_path):
    frame = camera()
    frame["mask"][:] = False
    np.savez_compressed(tmp_path/"wrist_initial.npz", **frame)
    n = p.HZ
    np.savetxt(tmp_path/"nmpc.csv", np.c_[np.arange(n), np.zeros(n), np.full(n, 10000)],
               delimiter=",", header="tick,status,solve_ns", comments="", fmt="%d")
    record = dict(files={}, detail="geometry_search_viewpoint_no_target_depth",
                  nmpc=dict(solves=n, failures=0, mean_ms=.01, p95_ms=.01, p99_ms=.01))
    model = run.X650Model("tilt")
    run._check_rejection(tmp_path, model, np.zeros(3), record)
    with pytest.raises(ValueError, match="Cannot reproduce"):
        run._check_rejection(tmp_path, model, np.zeros(3), dict(record, detail="fake"))
    with pytest.raises(ValueError, match="unexpected recovery"):
        run._check_rejection(tmp_path, model, np.zeros(3), dict(record, final={}))


def test_last_measured_base_counts_but_next_velocity_command_does_not():
    a = trace(True)[-1]
    b = copy.deepcopy(a)
    b["velocities"][p.HANDOFF] = [.1, 0., 0.]
    assert p.compare(a, b, p.HANDOFF)["passed"]
    b["flight"][p.HANDOFF, 3] += .006
    b["velocities"][p.HANDOFF-1] = [.1, 0., 0.]
    result = p.compare(a, b, p.HANDOFF)
    assert not result["passed"]
    assert set(result["violations"]) == {"base_m", "reference_m_s"}
