"""Synthetic kinematic and scoring counterexamples, never counted as flights."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.unified import missions
from ambench_harness.x650 import side_plan as plan, side_policy, side_score, side_trial
from ambench_harness.x650.flight import HZ
from ambench_harness.x650.model import X650Model


def example(job="K2", seed=101):
    c = side_trial.make_case(job, seed)
    if job.startswith("I"):
        return c, c.copy()
    positions = {"/World/"+k: np.asarray(v[:3], float) for k, v in c["layout"].items()}
    if job.startswith("K"):
        positions[c["target"]][2] += .034
    return c, dict(seed=seed, objects=positions, sizes={k:[.04, .04, .064] for k in positions},
                   anchors={k:[0., 0., 0.] for k in positions}, rotations={k:[1., 0., 0., 0.] for k in positions},
                   receiver=c["receiver"], destination=c["destination"])


@pytest.mark.parametrize("job", plan.JOBS)
def test_seeded_route_envelope(job):
    model = X650Model("tilt")
    offset, arm = plan.posture(model)
    matrix = model.fk(arm=arm)["gripper_tcp_link"]
    np.testing.assert_allclose(matrix[:3, :3], np.eye(3), atol=1e-7)
    np.testing.assert_allclose(matrix[:3, 3], offset, atol=1e-7)
    for seed in range(101, 111):
        c, r = example(job, seed)
        c["station_jitter"] = job.startswith("I")
        last = plan.start(c, r)
        for i, _ in enumerate(plan.targets(c)):
            pre = plan.access(c, r, i, last)
            if pre:
                np.testing.assert_allclose(pre.tcp[0], last)
                assert len(pre)/HZ <= (28 if job == "K3" else 25)
                last = pre.tcp[-1]
            recordings = []
            view = plan.station(c, r, i)
            survey = plan.observation_prefix(c, view)
            if survey is not None:
                recordings.append(survey)
                view = survey.tcp[-1]
            recordings.append(plan.transfer(c, view, plan.nominal_pick(c, r, i), i))
            point = recordings[-1].tcp[-1]
            np.testing.assert_allclose(recordings[0].tcp[0], last)
            for a, b in zip(recordings, recordings[1:]):
                np.testing.assert_allclose(a.tcp[-1], b.tcp[0])
            phase = np.concatenate([rec.phases for rec in recordings])
            tcp = np.vstack([rec.tcp for rec in recordings])
            grip = np.concatenate([rec.grip for rec in recordings])
            assert (phase == "pick").sum()/HZ <= 18
            assert (phase != "pick").sum()/HZ < (42 if job in ("I2", "I3") else 36)
            assert HZ*np.linalg.norm(np.diff(tcp, axis=0), axis=1).max() <= .15001
            assert len(np.flatnonzero(np.diff((grip < .02).astype(int)) > 0)) == 1
            np.testing.assert_allclose(recordings[-1].heading[-1], 0.)
            last = point


def test_lamp_perturbs_only_inspection_station():
    c, r = example("I3")
    plain = [plan.station(c, r, i) for i in range(2)]
    before = plan.nominal_pick(c, r, 1)
    c["station_jitter"] = True
    for i in range(2):
        delta = plan.station(c, r, i) - plain[i]
        assert np.linalg.norm(delta) > 0 and np.all(abs(delta) < [.020, .015, .015])
    np.testing.assert_array_equal(plan.nominal_pick(c, r, 1), before)
    second, scene = example("I2")
    second["station_jitter"] = True
    np.testing.assert_array_equal(plan.station(second, scene, 0), plan.station(c, r, 1))


def test_replay_uses_exact_transmitted_point_only_after_recomputing_decision():
    from ambench_harness.x650.check_side import _command_values
    # x86 and ARM estimates for the very same exposure differed by one ulp.
    sent = np.array([1.5552955301276128, .7953449085846692, 1.2548050019868555])
    estimate = sent.copy()
    estimate[0] = np.nextafter(sent[0], 0.)
    packet = dict(decision=dict(center=sent.tolist(), yaw=.19, diagnostics={"pairs":18}))
    choice = dict(center=estimate, yaw=.19, diagnostics={"pairs":18})
    replay = _command_values(packet, "decision", choice)
    np.testing.assert_array_equal(replay["center"], sent)
    assert choice["center"][0] < sent[0]
    np.testing.assert_array_equal(_command_values(packet, "decision", dict(choice, center=sent+5e-10))["center"], sent)
    with pytest.raises(ValueError, match="Unreproducible"):
        _command_values(packet, "decision", dict(choice, center=sent+2e-8))
    with pytest.raises(ValueError, match="pairs"):
        _command_values(packet, "decision", dict(choice, diagnostics={"pairs":19}))
    with pytest.raises(ValueError, match="yaw"):
        _command_values(packet, "decision", dict(choice, yaw=.19000002))


@pytest.mark.parametrize("selector", ["nominal", "adaptive", "wrist"])
def test_task_specific_selector_cannot_reach_the_worker(selector):
    with pytest.raises(ValueError, match="Unknown side grasp selector"):
        side_policy.cycle(None, {}, {}, 0, selector, None, None)


def test_refusal_cannot_trigger_an_unobserved_second_attempt(monkeypatch):
    c, r = example("A2")
    seen, motions = [], []
    def observe(i, name, second):
        seen.append((name, second))
        return {}, {}
    monkeypatch.setattr(side_policy.cloud_execution, "side",
                        lambda *args: (None, "truncated_target"))
    end, reason = side_policy.cycle(None, c, r, 0, "stable", motions.append, observe)
    assert end is None and reason == "truncated_target"
    assert seen == [(c["target"], False)]
    assert all(np.allclose(s.grip, plan.OPEN) for s in motions)


def pose(xyz):
    return np.column_stack((xyz, np.tile([0., 0., 0., 1.], (len(xyz), 1))))


def cabinet():
    c, r = example()
    pt = plan.nominal_pick(c, r, 0)
    s = plan.transfer(c, plan.start(c, r), pt)
    center = pt - [0., 0., plan.CAN_RAISE]
    x = np.tile(center, (len(s), 1))
    begin = np.flatnonzero(s.segments == "extract")[0]
    opened = np.flatnonzero(s.segments == "open")[0]
    x[begin:opened] = s.tcp[begin:opened]-[0., 0., plan.CAN_RAISE]
    x[opened:] = [s.tcp[opened,0], s.tcp[opened,1], c["destination"][2]+.032]
    measured = np.maximum(s.grip, .0193)
    return c, r, dict(t=np.arange(len(s))/HZ, tcp=pose(s.tcp), base=pose(s.tcp-[.65,0.,-.15]),
                      fingers=np.column_stack((measured, measured)), phase=s.phases, cycle=np.zeros(len(s), int),
                      cabinet_can=pose(x))


def test_actual_states_determine_outcome():
    c, r, d = cabinet()
    result = side_score.score(c, r, d)
    assert result["success"] and result["grasps"] == 1
    d["cabinet_can"][-1, 3:] = Rotation.from_euler("y", .041).as_quat()
    disturbed = side_score.score(c, r, d)
    assert not disturbed["success"] and disturbed["outcome"] == "disturbed_on_retreat"
    assert disturbed["cycles"][0]["stages"]["place"]
    d["cabinet_can"][:] = d["cabinet_can"][0]
    assert not side_score.score(c, r, d)["grasps"]
    d["t"][200] += 1/HZ
    with pytest.raises(ValueError, match="synchronized"):
        side_score.score(c, r, d)


def test_door_not_open_is_a_failed_prerequisite():
    c, r = example("K3")
    s = plan.access(c, r, 0, plan.start(c, r))
    door = np.tile(missions.door_origin(c["initial_open_m"]), (len(s), 1))
    d = dict(t=np.arange(len(s))/HZ, tcp=pose(s.tcp), base=pose(s.tcp-[.65,0.,-.15]),
             fingers=np.full((len(s), 2), .031), phase=s.phases, cycle=np.zeros(len(s), int),
             cabinet_can=pose(np.tile(r["objects"][c["target"]], (len(s), 1))), SlidingDoor=pose(door))
    result = side_score.score(c, r, d)
    assert not result["success"] and result["outcome"] == "door_not_open"
    assert result["cycles"] == []


def test_protected_fruit_is_scored_even_without_a_grasp():
    c, r = example("A3")
    n = 120
    d = dict(t=np.arange(n)/HZ, tcp=pose(np.zeros((n,3))), base=pose(np.zeros((n,3))),
             fingers=np.full((n, 2), .031), phase=np.repeat("pick", n), cycle=np.zeros(n, int))
    d.update({name.rsplit("/",1)[-1]:pose(np.tile(p, (n,1))) for name,p in r["objects"].items()})
    assert side_score.score(c, r, d, refusal="empty")["outcome"] == "no_grasp"
    d["lemon_6"][-1, 1] += .011
    result = side_score.score(c, r, d, refusal="empty")
    assert result["outcome"] == "protected_fruit_moved"
    assert result["cycles"][0]["protected_fruit_moved"] == ["/World/lemon_6"]
