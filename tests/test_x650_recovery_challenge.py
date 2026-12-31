"""Synthetic controller/observation checks only. No simulator flights or reported success rates."""
from contextlib import contextmanager, nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.x650 import check_side, recovery_challenge as door, side_plan as plan, side_trial
from ambench_harness.x650.flight import HZ


@pytest.mark.parametrize("edition", ["v2", "v3"])
@pytest.mark.parametrize("condition", ["nominal", "short"])
@pytest.mark.parametrize("skill", ["continue", "finish_push"])
def test_same_budget_and_exact_reconstruction(edition, condition, skill):
    backend = door._backend(edition)
    scene = backend.scene("K3", "geometry") if edition == "v3" else nullcontext()
    original = plan.VERSION, plan.access, side_trial.Recorder.step
    with scene:
        case = side_trial.make_case("K3", 1201)
        assert case["target"].endswith("meat_can" if edition == "v3" else "cabinet_can")
        for initial in (0., .06, .12):
            case["initial_open_m"] = initial
            start = plan.start(case, {})
            cell = dict(condition=condition, policy="feedback")
            with door.installed(cell):
                first = plan.access(case, {}, 0, start)
            second = door.tail(case, {}, first.tcp[-1], skill)
            with door.installed(cell, replay_skill=skill):
                path = plan.access(case, {}, 0, start)
            assert len(first) == door.HANDOFF and len(path) <= case["access_budget_s"]*HZ
            np.testing.assert_array_equal(first.tcp[-1], second.tcp[0])
            expected = door.GOAL_M if skill == "finish_push" else door.ENDPOINTS[condition]
            np.testing.assert_array_equal(second.tcp[door.SLOT-1], plan._handle(expected))
            np.testing.assert_array_equal(path.tcp[-1], plan.station(case, {}, 0))
            np.testing.assert_array_equal(path.velocity, np.vstack((first.velocity, second.velocity)))
            assert np.linalg.norm(path.velocity, axis=1).max() <= .10001
            assert np.all(path.grip == plan.OPEN)
    assert original == (plan.VERSION, plan.access, side_trial.Recorder.step)


def test_no_oracle_and_trusted_adapter(tmp_path):
    image = dict(rgb=np.full((384, 384, 3), 12, np.uint8), depth=np.ones((384, 384)),
                 mask="secret", K=np.eye(3), camera_to_world=np.eye(4), frame=555)
    packet = door.observation(np.tile(np.r_[plan._handle(.30), 0, 0, 0, 1], (11, 1)), np.zeros((11, 2)), image)
    assert set(packet) == {"instruction", "goal_tcp_m", "next_skill", "skills", "budget_s", "history", "wrist"}
    assert set(packet["wrist"]) == {"rgb_png", "depth_mm_png", "K", "camera_to_world"}
    assert all(set(t) == {"ago_s", "tcp_xyz_xyzw", "finger_travel_m"} for t in packet["history"])
    assert door.decide(packet, "feedback") == dict(diagnosis="blocked", skill="finish_push")
    assert door.decide(packet, "continue") == dict(diagnosis="normal", skill="continue")
    for row in packet["history"][-3:]:
        row["tcp_xyz_xyzw"][:3] = plan._handle(.48).tolist()
    assert door.decide(packet, "feedback") == dict(diagnosis="normal", skill="continue")
    policy = tmp_path/"adapter.py"
    policy.write_text('import sys,json\np=json.load(sys.stdin)\nassert len(sys.argv)==1 and "seed" not in p\n'
                      'print(json.dumps(dict(skill="continue", diagnosis="normal")))')
    assert door._external(policy, packet) == door.decide(packet, "feedback")
    policy.write_text("print('wrong')")
    assert door._interpret(door._external(policy, packet)) == dict(skill="continue", diagnosis="invalid", valid=False)
    image["depth"][:] = 0.
    with pytest.raises(ValueError, match="depth"):
        door.observation(np.zeros((11, 7)), np.zeros((11, 2)), image)


def test_actual_conditions_decisions_and_final_delivery_are_separate():
    def measure(opening, end, response, success=False):
        score = dict(success=success, outcome="example", access=dict(opening_m=end))
        return dict(door.evaluate(opening, score, door._interpret(response)), condition="short", policy="external")
    yes = dict(skill="finish_push", diagnosis="blocked")
    no = dict(skill="continue", diagnosis="normal")
    rows = [measure(.45, .46, yes, True), measure(.28, .41, yes),
            measure(.31, .32, yes), measure(.36, .38, no), measure(.43, .44, dict(no, pose=[]), True)]
    assert rows[0]["false_intervention"] and rows[0]["delivery_success"] and not rows[0]["recovered"]
    assert rows[1]["recovered"] and not rows[1]["delivery_success"]
    assert rows[2]["correct"] and not rows[2]["recovered"]
    assert rows[3]["spontaneous"] and not rows[3]["recovered"]
    assert not rows[4]["valid"] and not rows[4]["valid_delivery"]
    summary = door.summarize(rows)["external"]
    assert summary["short"] == summary["total"] == dict(
        flights=5, valid=4, blocked=3, normal=2, detected=2, correct=2, false_interventions=1,
        recovered=1, spontaneous=1, access_success=4, recovered_and_delivered=0,
        delivery_success=2, valid_delivery=1)
    with pytest.raises(ValueError):
        door.tail({}, {}, [0, 0, 0], "teleport")


def test_clocked_live_recorder_to_real_blocked_judge_and_route_replay(tmp_path, monkeypatch):
    """A kinematic stand-in tests the split, state log, sensor sampling and independent offline checks."""
    model = side_trial.X650Model("tilt")
    offset, arm = plan.posture(model)
    cell = dict(condition="short", policy="continue", seed=1201)
    backend = door._backend("v3")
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
            xyz = door.missions.door_origin(opening) if key == "SlidingDoor" else report["objects"][case["target"]]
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
        with door.installed(cell):
            rec.step(0, plan.access(case, report, 0, start))
        rec.close()
        assert calls == [(door.HANDOFF, door.missions.DOOR)]
        assert "mask" not in json.dumps(door._read(tmp_path/"public.json"))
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
    row = door._replay(tmp_path, cell, stub)
    assert row["blocked"] and not row["correct"] and not row["delivery_success"]
    public = tmp_path/"public.json"
    public.write_text(json.dumps(dict(door._read(public), condition="short")))
    with pytest.raises(ValueError, match="Policy input"):
        door._replay(tmp_path, cell, stub)


def test_schedule_and_evidence_lock(tmp_path, monkeypatch):
    meta = door._manifest("v3", [101], "a"*64, None)
    assert {(c["condition"], c["policy"]) for c in meta["cells"]} == {
        (c, p) for c in door.ENDPOINTS for p in door.BUILTINS}
    assert len(door._manifest("v2", [101, 102], "a"*64, "b"*64)["cells"]) == 12
    with pytest.raises(ValueError):
        door._manifest("v3", [101, 101], "a"*64, None)
    door._save(tmp_path/"manifest.json", meta)
    with pytest.raises(ValueError, match="Missing or extra"):
        door.verify(tmp_path)
    for cell in meta["cells"]:
        trial = tmp_path/cell["folder"]
        trial.mkdir()
        trial.with_suffix(".log").touch()
        (trial/"sample").write_text("original")
        door._save(trial.with_suffix(".json"), dict(cell=cell, files=door._files(trial), returncode=0,
                   manifest=door.digest(tmp_path/"manifest.json")))

    def replay(folder, cell, backend):
        verdict = dict(success=False, outcome="door_not_open", access=dict(opening_m=.30))
        return dict(cell, prefix_sha256="equal", public_sha256=cell["policy"],
                    **door.evaluate(.30, verdict, door._interpret("timeout")))

    monkeypatch.setattr(door, "_replay", replay)
    result = door.verify(tmp_path)
    assert result["identical_recorded_prefixes"] == 2 and result["identical_public_inputs"] == 0
    door._save(tmp_path/"summary.json", result)
    door.main(["verify", "--input", str(tmp_path)])
    (trial/"sample").write_text("changed")
    with pytest.raises(ValueError, match="altered"):
        door.verify(tmp_path)
    meta["cells"].pop()
    (tmp_path/"manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Schedule"):
        door.verify(tmp_path)
