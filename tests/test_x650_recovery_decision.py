"""Periodic policy tests with synthetic measurements, not Isaac Lab scores."""
from contextlib import contextmanager
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.x650 import check_side, recovery_decision as d, side_plan as plan, side_trial
from ambench_harness.x650.flight import HZ


def case_for(edition, seed=1101):
    with d._backend(edition).scene("K3", "geometry"):
        return side_trial.make_case("K3", seed)


@pytest.mark.parametrize("edition", ["v3", "v4"])
@pytest.mark.parametrize("initial", [0., .06, .12])
@pytest.mark.parametrize("condition", d.CONDITIONS)
def test_clock_split_and_offline_reconstruction(edition, initial, condition):
    case = dict(case_for(edition), initial_open_m=initial)
    start = plan.start(case, {})
    original = plan.VERSION, plan.access, side_trial.Recorder.step
    for commands in (["continue"]*d.QUESTIONS, ["observe"]*d.QUESTIONS, ["stop"],
                     ["replan"]+["continue"]*13+["observe", "replan"]+["continue"]*10):
        parts = [d.reach(case, start)]
        replies = []
        def choose(t):
            skill = commands[len(replies)]
            replies.append(dict(tick=t, action=dict(skill=skill)))
            return skill
        live = d._drive(case, {}, condition, choose, parts.append)
        assert [a["tick"] for a in replies] == [d.START+i*d.PERIOD for i in range(len(commands))]
        with d.installed(dict(condition=condition), decisions=replies) as audit:
            path = plan.access(case, {}, 0, start)
            assert audit["motion"].onset == live.onset
        assert original == (plan.VERSION, plan.access, side_trial.Recorder.step)
        assert len(path) <= case["access_budget_s"]*HZ
        np.testing.assert_array_equal(path.velocity, np.vstack([p.velocity for p in parts]))
        np.testing.assert_array_equal(path.tcp[-1], plan.station(case, {}, 0))
        assert np.max(np.linalg.norm(path.velocity, axis=1)) <= .10001 and np.all(path.grip == plan.OPEN)
        if commands[0] == "continue":
            expected = d.GOAL if condition == "nominal" else d._limit(case["seed"])
            assert live.position == pytest.approx(expected, abs=1.e-6) and live.replanned is None
        elif commands[0] == "replan":
            assert live.position == pytest.approx(d.GOAL, abs=1.e-6)
            if condition == "interruption":
                assert d.START < live.onset < live.replanned == replies[15]["tick"]
        else:
            assert live.onset is None
    with d.installed(dict(condition=condition), decisions=replies[:-1]), pytest.raises(ValueError, match="Missing"):
        plan.access(case, {}, 0, start)


def test_public_packet_adapter_and_feedback(tmp_path):
    wrist = dict(rgb=np.zeros((384,384,3), np.uint8), depth=np.ones((384,384)),
                 K=np.eye(3), camera_to_world=np.eye(4), mask="hidden", frame=121)
    tcp = np.tile(np.r_[plan._handle(.27),0,0,0,1], (11,1))
    earlier = dict(tcp_m=plan._handle(.00).tolist(), skill="continue")
    latest = dict(tcp_m=plan._handle(.27).tolist(), skill="continue")
    packet = d.observation(tcp, np.zeros((11,2)), wrist, [earlier, latest])
    assert set(packet) == {"instruction","goal_tcp_m","next_skill","skills","budget_s","history","wrist",
                           "period_s","previous"}
    assert set(packet["wrist"]) == {"rgb_png", "depth_mm_png", "K", "camera_to_world"}
    assert packet["period_s"] == .5 and packet["budget_s"] == 12.
    assert d.decide(packet,"continue") == dict(diagnosis="normal",skill="continue")
    assert d.decide(packet,"feedback") == dict(diagnosis="uncertain",skill="observe")
    packet["previous"].append(dict(latest, skill="observe"))
    assert d.decide(packet,"feedback") == dict(diagnosis="deviation",skill="replan")
    script = tmp_path/"agent.py"
    script.write_text('import json,sys\np=json.load(sys.stdin)\nassert len(sys.argv)==1 and "seed" not in p\n'
                      'print(json.dumps(dict(diagnosis="uncertain",skill="stop")))')
    assert d._action(d.io._external(script,packet)) == dict(valid=True,diagnosis="uncertain",skill="stop")
    for bad in ["timeout", {}, {"diagnosis":"deviation","skill":"replan","label":1}]:
        assert d._action(bad) == dict(valid=False,diagnosis="invalid",skill="continue")


def test_metrics_do_not_reward_repeated_guesses_or_accidental_completion():
    def score(commands, *, onset=500, success=True, open_m=.44):
        answers = [dict(tick=d.START+k*d.PERIOD,action=d._action(cmd)) for k,cmd in enumerate(commands)]
        changed = next((a["tick"] for a in answers if onset and a["tick"]>onset and
                        a["action"]["skill"]=="replan"),None)
        motion = SimpleNamespace(onset=onset,replanned=changed)
        score = dict(success=success,access=dict(opening_m=open_m),outcome="example")
        return dict(d.evaluate(answers,np.full(1200,.29),motion,score),policy="external",
                    condition="interruption" if onset else "nominal")
    go = dict(diagnosis="normal",skill="continue")
    fix = dict(diagnosis="deviation",skill="replan")
    rows = [score([go,fix]), score([go,fix],success=False), score([fix,fix]), score(["timeout",fix]),
            score([go,go]), score([go,fix],onset=None), score([go,go],success=False,open_m=.28)]
    assert rows[0]["detection_delay_s"] == 40/HZ
    assert rows[1]["detected_and_recovered"] and not rows[1]["detected_recovered_delivered"]
    assert rows[2]["unnecessary_replan"] and not rows[2]["detected_and_recovered"]
    assert not rows[3]["valid_delivery"] and rows[3]["delivery_success"]
    assert rows[4]["spontaneous"] and not rows[4]["recovered"]
    assert rows[5]["false_alarm"] and not rows[5]["blocked"]
    s = d.summarize(rows)["external"]["interruption"]
    assert s["flights"] == s["blocked"] == 6 and s["recovered"] == 4
    assert s["detected_and_recovered"] == 2 and s["detected_recovered_delivered"] == 1


def test_manifest_and_evidence(tmp_path):
    meta = d._manifest("v4",[1101],"a"*64,None)
    assert len(meta["cells"]) == 4 and "shelf_v4.py" in meta["sources"]
    assert len(d._manifest("v3",[1,2],"a"*64,"b"*64)["cells"]) == 12
    with pytest.raises(ValueError):
        d._manifest("v4",[1101,1101],"a"*64,None)
    d.io._save(tmp_path/"manifest.json",meta)
    with pytest.raises(ValueError,match="Missing or extra"):
        d.verify(tmp_path)


def test_clocked_live_recorder_to_real_blocked_judge_and_route_replay(tmp_path, monkeypatch):
    """A kinematic stand-in tests the split, state log, sensor sampling and independent offline checks."""
    model = side_trial.X650Model("tilt")
    offset, arm = plan.posture(model)
    cell = dict(condition="interruption", policy="continue", seed=1201)
    backend = d._backend("v4")
    with backend.scene("K3", "geometry"):
        case = side_trial.make_case("K3", 1201)
        start = plan.start(case, {})
        report = dict(objects={case["target"]: [2.315, -1.30, 1.46]})
        base = start-offset
        opening = case["initial_open_m"]
        calls = []

        def state():
            return base.copy(), np.eye(3), None, None, arm, np.full(2, plan.OPEN), np.zeros(4)

        def advance(measured, ref, *args):
            nonlocal opening
            base[:] = ref
            tcp = ref+offset
            if abs(tcp[0]-plan._handle(0.)[0]) < .002:
                opening = max(opening, tcp[1]-plan._handle(0.)[1])
            return SimpleNamespace(thrust=np.ones(4))

        def actor(plant, key):
            xyz = d.missions.door_origin(opening) if key == "SlidingDoor" else report["objects"][case["target"]]
            return np.r_[xyz, 0., 0., 0., 1.]

        def snapshot(sim, scene, model, measured, target):
            calls.append((len(rec.rows["t"]), target))
            return dict(rgb=np.zeros((384, 384, 3), np.uint8), depth=np.ones((384, 384), np.float32),
                        K=np.eye(3), camera_to_world=side_trial.rgbd.wrist_pose(model, measured),
                        mask=np.ones((384, 384), bool), frame=100)

        monkeypatch.setattr(side_trial, "_actor", actor)
        monkeypatch.setattr(side_trial.rgbd, "snapshot", snapshot)
        plant = SimpleNamespace(report=report, state=state, sim=None, scene=None)
        ctrl = SimpleNamespace(model=model, step=advance, compensation=SimpleNamespace(bias=np.zeros(3)))
        rec = side_trial.Recorder(tmp_path, plant, ctrl, case, offset, arm, False)
        with d.installed(cell):
            rec.step(0, plan.access(case, report, 0, start))
        rec.close()
        assert calls == [(d.START+i*d.PERIOD,d.missions.DOOR) for i in range(d.QUESTIONS)]
        assert "mask" not in json.dumps(d.io._read(tmp_path/"input_00.json"))
        data = rec.arrays()
        score = side_trial.side_score.score(case, report, data)
        assert score["outcome"] == "door_not_open" and not score["success"] and not score["cycles"]

    def replay(path, job, seed, video):
        assert (job, seed, video) == ("K3", 1201, True)
        with backend.scene(job, "geometry"):
            assert check_side._verify_route(model, case, report, data, path, "adaptive", True) == ([], None)
        return dict(score=score, video="synthetic")

    @contextmanager
    def audit(method):
        yield SimpleNamespace(_replay=replay)

    stub = SimpleNamespace(audit_context=audit)
    row = d._replay(tmp_path, cell, stub)
    assert row["blocked"] and not row["detected"] and not row["delivery_success"]
    public = tmp_path/"input_07.json"
    public.write_text(json.dumps(dict(d.io._read(public), condition="interruption")))
    with pytest.raises(ValueError, match="Policy input"):
        d._replay(tmp_path, cell, stub)


@pytest.mark.parametrize("condition", d.CONDITIONS)
def test_feedback_uses_only_tool_displacements(condition):
    case = case_for("v4")
    history = []
    push = d.Push(case, condition)
    for _ in range(d.QUESTIONS):
        tcp = plan._handle(push.position).tolist()
        packet = dict(previous=history, goal_tcp_m=plan._handle(d.GOAL),
                      history=[dict(tcp_xyz_xyzw=tcp+[0, 0, 0, 1])])
        response = d.decide(packet, "feedback")
        history.append(dict(d._action(response), tcp_m=tcp))
        push.advance(response["skill"])
    interventions = [a["skill"] for a in history if a["skill"] != "continue"]
    assert interventions == (["observe", "replan"] if condition == "interruption" else [])
    assert push.position == pytest.approx(d.GOAL, abs=1.e-6)
