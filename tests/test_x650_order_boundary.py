"""Command perturbation, feedback isolation, episode accounting and no hidden next motion."""
import inspect
import json

import numpy as np
import pytest

from ambench_harness.x650 import benchmark, benchmark_sequence as seq, side_score
from ambench_harness.recovery.sequence import decide
from scripts import x650_parallel as scheduler, x650_benchmark as batch


def test_only_explicit_feedback_policy_can_continue_and_end_effector_must_be_ready():
    hand = np.full((120, 2), .031)
    def ask(mode, trace, end=hand):
        return decide(mode, trace, end, hz=120, full_travel=.062, remaining=1)
    assert set(inspect.signature(decide).parameters) == {
        "policy", "transit", "end", "hz", "full_travel", "remaining"}
    for mode in ("continue", "stop"):
        assert ask(mode, hand*.95) == dict(skill="next", reason="hand_ready", loss=False)
        assert ask(mode, hand, hand*.5)["skill"] == "stop"
        assert ask(mode, hand[:1])["skill"] == "stop"
        assert ask(mode, hand, hand[:1])["skill"] == "stop"
        spike = hand*.80
        spike[:11] = hand[:11]
        assert not ask(mode, spike)["loss"]
        spike[11] = hand[11]
        assert ask(mode, spike)["loss"]
    for fault in (hand, hand*0):
        assert ask("stop", fault)["skill"] == "stop"
        assert ask("continue", fault) == dict(skill="next", reason="skip_lost_item", loss=True)
    with pytest.raises(ValueError):
        ask("stop", hand*np.nan)
    with pytest.raises(ValueError):
        ask("retry", hand)


def test_interference_is_exactly_one_change_of_grip_reference_and_replay_is_causal():
    t = np.arange(620)/120
    phase = np.repeat(["pick","carry","lower","open","retreat"], [100,240,40,120,120])
    schedule = seq.side_plan.Schedule(np.zeros((620,3)), np.where(t<3.5,0.,.031),
                                      phase, phase, np.zeros(620))
    changed = seq.intervene(schedule, 0, "release")
    for k in ("tcp","segments","heading","phases"):
        assert getattr(changed,k) is getattr(schedule,k)
    assert changed.grip[159] == 0 and np.all(changed.grip[220:] == .031)
    assert np.max(abs(np.diff(changed.grip))) < .0011
    assert seq.intervene(schedule, 0, "nominal") is schedule
    assert seq.intervene(schedule, 1, "release") is schedule
    measured = np.repeat(changed.grip[:,None], 2, axis=1)
    measured[:160] = .021
    first = seq.dispatch("continue", np.zeros(620), phase, measured, 0, 2)
    assert first["skill"] == "next" and first["loss"] and first["tick"] == 620
    assert first == seq.dispatch("continue", np.repeat([0,1],620), np.tile(phase,2),
                                 np.vstack((measured, measured*0)), 0, 2)


def test_unflown_targets_never_become_success_and_first_loss_survives(monkeypatch):
    monkeypatch.setattr(side_score, "_validate", lambda *args: None)
    monkeypatch.setattr(side_score.plan, "targets", lambda _: ["a", "b", "c"])
    monkeypatch.setattr(side_score.workcell, "measured_center", lambda *args: np.zeros(3))
    monkeypatch.setattr(side_score, "_orchard", lambda *a: dict(
        protected_fruit_moved=[], displaced_targets=[]))
    def score(case, *args, **kwargs):
        held = case["target"] != "a"
        return dict(success=held, outcome="delivery_success" if held else "dropped_in_transit",
                    stages={"grasp":True})
    monkeypatch.setattr(side_score.workcell, "score", score)
    case = dict(job="A3", return_budget_s=25.)
    report = dict(objects={k:np.zeros(3) for k in "abc"})
    data = dict(cycle=np.repeat(np.arange(3),3),
                phase=np.array(["pick"]*3+["return","pick","pick"]*2), fingers=np.zeros((9,2)),
                **{k:np.zeros((9,7)) for k in ["tcp", "a","b","c"]})
    ordinary = side_score.score(case, report, data)
    assert len(ordinary["cycles"]) == 1 and not ordinary["success"]
    full = side_score.score(case, report, data, independent_orders=True)
    assert not full["success"] and full["delivered"] == ["b","c"]
    assert full["grasps"] == 3 and full["outcome"] == "dropped_in_transit"
    before = {key:value[:3] for key,value in data.items()}
    assert not side_score.score(case, report, before, independent_orders=True)["success"]


def test_protocol_does_not_leak_into_default_runner(tmp_path, capsys):
    old = benchmark.MODULE, dict(benchmark.VERSIONS), dict(benchmark.SELECTORS), batch.PROTOCOL
    for method, (agent, condition) in seq.CELLS.items():
        with seq.audit_context(method) as api:
            assert api.PROTOCOL["selector"] == "stable" and api.PROTOCOL["continuation"] == agent
            assert api.PROTOCOL["disturbance"] == condition and api.PROTOCOL["retries"] == 0
            assert api.JOBS == ("A3",)
        assert old == (benchmark.MODULE, benchmark.VERSIONS, benchmark.SELECTORS, batch.PROTOCOL)
    args = ["--methods", *seq.CELLS, "--jobs", "A3", "--gpu", "0", "--kit-roots", str(tmp_path/"kit"),
            "--seed", "1", "2", "--arc-solver", str(tmp_path/"build"), "--output", str(tmp_path/"out"),
            "--dry-run"]
    assert scheduler.main(["--track", "sequence", *args]) == 0
    assert len(json.loads(capsys.readouterr().out)["cells"]) == 8
    with pytest.raises(SystemExit):
        scheduler.main(args)
    with pytest.raises(SystemExit):
        scheduler.main(["--track","sequence",*args,"--jobs","A2"])
