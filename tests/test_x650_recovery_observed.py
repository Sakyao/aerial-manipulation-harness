"""Clocked agent boundary tests using measured arrays, without a simulator."""
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.recovery.progress import decide
from ambench_harness.x650 import benchmark_v5, recovery_decision as core, recovery_observed as observed
from ambench_harness.x650 import side_plan as plan, side_trial


def reading():
    return dict(rgb=np.zeros((384,384,3), np.uint8), depth=np.ones((384,384), np.float32),
                K=np.eye(3), camera_to_world=np.eye(4), mask="hidden", frame=121)


def test_packet_whitelists_arrays_and_prior_actions_and_strips_fixture_state():
    tcp = np.tile(np.r_[plan._handle(.24),0,0,0,1], (11,1))
    earlier = dict(tcp_m=plan._handle(.10), skill="continue", valid=True, diagnosis="normal", condition="hidden")
    fingers = np.zeros((11,2))
    packet = observed.observation(tcp, fingers, reading(), [earlier])
    assert set(packet) == {"instruction", "next_skill", "skills", "command_delta_m", "history", "wrist",
                           "previous", "period_s", "budget_s"}
    assert set(packet["previous"][0]) == {"tcp_m","skill","diagnosis","valid"}
    assert set(packet["wrist"]) == {"rgb_png", "depth_mm_png", "camera_to_world", "K"}
    np.testing.assert_allclose(packet["command_delta_m"], plan._handle(core.GOAL)-tcp[-1,:3])
    with pytest.raises(ValueError, match="previous"):
        observed.observation(tcp, fingers, reading(), [dict(earlier, diagnosis="private")])


@pytest.mark.parametrize("axis", [[1.,0.,0.], [0.,-1.,0.], [1.,1.,1.]])
@pytest.mark.parametrize("scale", [.01, 10.])
def test_reference_decisions_rotate_translate_and_rescale(axis, scale):
    direction = np.array(axis)*scale
    start = np.array([9., -11., 4.])
    def action(t):
        return dict(skill="continue", diagnosis="normal", tcp_m=start+t*direction)
    now = start+3.*direction
    packet = dict(previous=[action(t) for t in range(4)], command_delta_m=3*direction,
                  history=[dict(tcp_xyz_xyzw=np.r_[now, 0., 0., 0., 1.])])
    assert decide(packet, "continue")["skill"] == "continue"
    ask = decide(packet, "feedback")
    assert ask == dict(skill="observe", diagnosis="uncertain")
    packet["previous"].append(dict(ask, tcp_m=now))
    assert decide(packet, "feedback") == dict(skill="replan", diagnosis="deviation")
    assert decide(dict(packet, command_delta_m=np.zeros(3)), "feedback")["skill"] == "continue"


@pytest.mark.parametrize("opening", [0., .06, .12])
@pytest.mark.parametrize("condition", ["nominal", "interruption"])
def test_reference_policy_with_causal_command_arrays(opening, condition):
    # Synthetic commanded positions only. The decision function never receives the generator.
    with observed._runtime():
        motion = core.Push(dict(initial_open_m=opening, seed=1301), condition)
        previous = []
        for _ in range(core.QUESTIONS):
            now = plan._handle(motion.position)
            packet = dict(previous=previous, command_delta_m=plan._handle(core.GOAL)-now,
                          history=[dict(tcp_xyz_xyzw=np.r_[now,0.,0.,0.,1.])])
            answer = core.decide(packet, "feedback")
            previous.append(dict(answer, tcp_m=now))
            motion.advance(answer["skill"])
        corrections = [p["skill"] for p in previous if p["skill"] != "continue"]
        assert corrections == ([] if condition == "nominal" else ["observe", "replan"])
        assert motion.position == pytest.approx(core.GOAL, abs=1e-5)


def test_query_uses_no_instance_mask_and_packet_reconstructs_from_raw_measurements(tmp_path, monkeypatch):
    model = side_trial.X650Model("tilt")
    _, arm = plan.posture(model)
    xyz = np.array([1.3, .8, .65])
    state = xyz, np.eye(3), None, None, arm, np.array([.02,.02]), np.zeros(4)
    tcp = side_trial.tcp_pose(model, state)
    original = core._query, core.observation, core.decide, core.PROTOCOL
    def fake_capture(sim, scene, selected_model, state, target):
        assert target is None and selected_model is model
        return dict(reading(), camera_to_world=side_trial.rgbd.wrist_pose(model, state))
    monkeypatch.setattr(side_trial.rgbd, "snapshot", fake_capture)
    tick = core.START
    data = dict(base=np.tile(np.r_[xyz,0.,0.,0.,1.], (tick+1,1)), arm=np.tile(arm, (tick+1,1)),
                tcp=np.tile(tcp, (tick+1,1)), fingers=np.tile(state[5], (tick+1,1)))
    rec = SimpleNamespace(rows=dict(data,t=range(tick)), out=tmp_path,
                          plant=SimpleNamespace(state=lambda:state,sim=None,scene=None),
                          control=SimpleNamespace(model=model))
    with observed._runtime():
        assert core._query(rec, tick, dict(policy="feedback", condition="interruption"), None, []) == "continue"
        with np.load(tmp_path/"view_00.npz") as view:
            assert set(view.files) == {"rgb", "depth", "K", "camera_to_world"}
        answers = core._answers(tmp_path, data, "feedback")
        assert len(answers) == 1 and answers[0]["action"]["valid"]
        data["tcp"][tick,0] += .1
        with pytest.raises(ValueError, match="inconsistent"):
            core._answers(tmp_path, data, "feedback")
    assert original == (core._query, core.observation, core.decide, core.PROTOCOL)


def test_manifest_and_real_v5_worker_dispatch_without_launching_isaac(tmp_path, monkeypatch):
    meta = observed._manifest("v5", [1301], "f"*64, None)
    assert meta["benchmark"] == benchmark_v5.VERSIONS["geometry"]
    assert meta["selector"] == "cloud" and meta["protocol"] != core.PROTOCOL
    assert len(meta["cells"]) == 4
    assert {"benchmark_v5.py","grasp_safety.py","cloud_grasp.py","progress.py"} <= meta["sources"].keys()
    assert len(observed._manifest("v5", [1301], "f"*64, "c"*64)["cells"]) == 6
    observed.io._save(tmp_path/"manifest.json", meta)
    with pytest.raises(ValueError, match="Missing or extra"):
        observed.verify(tmp_path)
    monkeypatch.setattr(observed.io, "_build", lambda _: "f"*64)
    def only_arguments():
        import sys
        argv = sys.argv
        assert argv[argv.index("--selector")+1] == "cloud" and argv[argv.index("--job")+1] == "K3"
        assert core.PROTOCOL == observed.PROTOCOL
        return 0
    monkeypatch.setattr(side_trial, "main", only_arguments)
    args = ["_worker", "0", "--seed", "1301", "--output", str(tmp_path),
            "--kit-root", str(tmp_path), "--arc-solver", str(tmp_path)]
    assert observed.main(args) == 0
    assert core.PROTOCOL != observed.PROTOCOL
