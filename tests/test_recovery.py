"""V5 live retry keeps the same robot, target, case, timeline and score history."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness import grasp_eval
from ambench_harness.unified import HZ, build_cases, missions, recovery
from ambench_harness.unified.experts import EXPERTS, SUPPORT
from ambench_harness.unified.sequence import WorkSequence
from ambench_harness.unified.transfer import TransferTrial

Q = np.array([1., 0., 0., 0.])
TOOL = np.r_[.5, -.3, 1.2, Q]


def trial(tmp_path, job="K1", *, retries=1, full=False, seed=101):
    case, = build_cases(dict(mission="work_order", seeds=[seed], jobs=[job]))
    options = dict(grasp_retries=retries)
    if not full:
        options["stages"] = ["grasp"]
    active = TransferTrial(dict(case=case, method="geometry", output=tmp_path, reference=tmp_path,
                                duration=18., config={"stage_eval": options}))
    names = ["/World/"+k for k in case["layout"]]
    scene = dict(receiver=case["receiver"], destination=case["destination"],
                 rotations={n: Q.tolist() for n in names}, anchors={n: [0.]*3 for n in names},
                 objects={n: [.5, -.3, 1.] for n in names}, sizes={n: [.04]*3 for n in names})
    active.start_task({}, scene)
    hand = SimpleNamespace(open_width=.09, closed_width=.002, tip_offset=np.array([.18, 0., 0.]))
    active.adapter = SimpleNamespace(gripper=hand, policy_to_native=Rotation.identity())
    return active, WorkSequence(active, scene)


def finish(active, t, outcome, *, held=False):
    active.initial = dict(poses=dict(tool=TOOL.tolist()))
    active.success = outcome in {"grasp_success", "delivery_success"}
    active.outcome = outcome
    active.judge.stages["grasp"] = held
    active.current_point = np.array([.5, -.3, 1.])
    active.object_quat = Q
    active.log_tick(t, SimpleNamespace(pose=TOOL, jaw_width=.09), np.zeros(3), np.r_[TOOL, 1.], np.zeros(4), Q)


@pytest.mark.parametrize("job", list(missions.JOBS))
def test_archived_expert_command_excludes_retries(capsys, job):
    scripts = Path(__file__).resolve().parents[1] / "scripts" / "experts"
    assert set(EXPERTS) == set(missions.JOBS)
    assert not list(scripts.glob("*.sh"))
    assert set(EXPERTS) == {f.stem for f in (scripts/"x650").glob("*.sh")}
    assert grasp_eval.main(["--unified", "--expert", job, "--dry-run"]) == 0
    cfg = json.loads(capsys.readouterr().out)
    method, seed = EXPERTS[job]
    assert cfg["run_type"] == "expert_demo" and cfg["video"] and not cfg["baseline"]
    assert cfg["methods"] == [method] and cfg["jobs"] == [job]
    assert len(cfg["cases"]) == 1 and cfg["cases"][0]["seed"] == seed
    assert cfg["stage_eval"]["grasp_retries"] == 0
    assert cfg["stage_eval"]["stages"] == ["grasp", "transport", "place", "retreat"]
    assert (method == SUPPORT) == (job in ("I2", "I3"))


@pytest.mark.parametrize("args", [
    ["--grasp-retries", "1"], ["--unified", "--grasp-retries", "2"],
    ["--unified", "--grasp-retries", "1", "--references-only"],
    ["--unified", "--grasp-retries", "1", "--stages", "approach"],
    ["--unified", "--grasp-retries", "1", "--stages", "access", "--jobs", "K3"],
    ["--unified", "--grasp-retries", "1", "--stages", "transport", "--starts-from", "invalid"],
    ["--unified", "--expert", "K1", "--grasp-retries", "1"],
    ["--unified", "--expert", "K1", "--seeds", "102"],
    ["--unified", "--expert", "I3", "--methods", "geometry"],
    ["--unified", "--methods", "support_88"],
    ["--unified", "--jobs", "I1", "--cases", "configs/work-orders.json"],
])
def test_incompatible_modes(args):
    with pytest.raises(SystemExit):
        grasp_eval.main([*args, "--dry-run"])


def test_default_is_single_attempt(capsys, tmp_path):
    assert grasp_eval.main(["--unified", "--dry-run"]) == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["methods"] == ["geometry"] and cfg["run_type"] == "single_attempt"
    assert cfg["stage_eval"]["grasp_retries"] == 0
    active, seq = trial(tmp_path, retries=0)
    finish(active, 2., "no_grasp")
    assert seq.advance(active, None, 2.) is None
    assert "attempts" not in seq.report(2.)
    assert not (tmp_path / "retry_1").exists()


def test_retry_manifest_records_recovery_rule(capsys):
    assert grasp_eval.main(["--unified", "--grasp-retries", "1", "--dry-run"]) == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["run_type"] == "live_retry" and not cfg["baseline"]
    assert cfg["retry_policy"] == recovery.policy()
    assert cfg["retry_policy"]["geometry_after_missed_approach"] == "symmetric_feasible"
    assert cfg["execution_by_method"]["geometry"]["orientation"] == "legacy"


@pytest.mark.parametrize("outcome", [
    "reset_mismatch", "door_not_open", "pick_timeout", "closure_blocked_contact", "protected_fruit_moved",
    "time_limit", "grasp_success", "dropped_in_transit", "placement_not_stable", "disturbed_on_retreat",
    "extraction_not_held", "close_pose_not_reached",
])
def test_only_observable_pick_failures_trigger(tmp_path, outcome):
    active, seq = trial(tmp_path)
    finish(active, 2., outcome)
    assert seq.advance(active, None, 2.) is None
    assert seq.report(2.)["grasp_scores"]["retries"] == 0


@pytest.mark.parametrize("outcome", ["no_grasp", "approach_not_reached", "empty_gripper"])
@pytest.mark.parametrize("success", [False, True])
def test_one_live_attempt_same_target_and_separate_scores(tmp_path, outcome, success):
    active, seq = trial(tmp_path)
    finish(active, 2., outcome)
    active.diagnostics["observation_sha256"] = "first"
    second = seq.advance(active, None, 2.)
    assert second.adapter is active.adapter and second.case == active.case
    assert second.target == active.target and second.method == active.method
    assert second.output == tmp_path / "retry_1" and seq.start == 2. + 1/HZ
    assert seq.start + second.remaining == pytest.approx(54.)
    assert not second.needs_observation(0.) and second.events[0]["phase"] == "reobserve"
    np.testing.assert_allclose(second.route[0], TOOL[:3]+[0., .03, 0.])
    second.diagnostics["observation_sha256"] = "second"
    finish(second, 7. - seq.start, "grasp_success" if success else "no_grasp", held=success)
    assert seq.advance(second, None, 7.) is None
    row = seq.report(7.)
    assert row["success"] is success and row["scored_s"] == 7.
    assert row["trajectory"] == "retry_1/trajectory.npz" and "eligible_starts" not in row
    a, b = row["attempts"]
    assert a["orientation"] == "legacy"
    assert b["orientation"] == ("symmetric_feasible" if outcome == "approach_not_reached" else "legacy")
    assert a["outcome"] == outcome and b["outcome"] == row["outcome"]
    assert b["start_s"] - a["end_s"] == pytest.approx(1/HZ)
    assert [a["observation_sha256"], b["observation_sha256"]] == ["first", "second"]
    assert (tmp_path / "attempt.json").is_file() and (tmp_path / "retry_1/attempt.json").is_file()
    assert row["grasp_scores"] == dict(first_attempts=1, first_grasp_successes=0, retries=1,
        retry_grasp_successes=int(success), recovered_grasps=int(success), extra_s=pytest.approx(5.),
        cases_with_retry=1, successes_with_retry=int(success), successes_without_retry=0)


def test_retry_uses_live_camera_and_robot_only(tmp_path, monkeypatch):
    active, seq = trial(tmp_path)
    finish(active, 0., "no_grasp")
    second = seq.advance(active, None, 0.)
    command = np.r_[TOOL, -1.]
    calls = []
    pose = lambda _: (np.array([.51, -.28, .95]), Q.copy())
    robot = dict(base_pos=np.zeros(3), base_quat_wxyz=Q, arm_joint_pos=np.zeros(4), gripper_finger_m=.045)
    frame = dict(position_m=np.zeros(3), optical_quat_wxyz=Q)
    observation = dict(robot=robot, cameras=dict(wrist=frame))

    def capture(folder, target, obs, camera, read, pos, rot):
        assert target == active.target and folder == tmp_path / "retry_1/live"
        assert obs["cameras"]["wrist"] is frame and camera == "real_wrist"
        calls.append("capture")
        folder.mkdir()
        state = second._state(robot, frame, read, pos, rot)
        (folder / "grasp.json").write_text(json.dumps(dict(initial_state=state)))
        return "reference_ready"

    def plan(robot, measured, reference):
        assert second.reference == second.output / "live"
        calls.append("plan")
        second.outcome = "no_grasp"

    monkeypatch.setattr(second, "capture_live", capture)
    monkeypatch.setattr(second, "_plan", plan)
    for i in range(100):
        observation["time_s"] = i/HZ
        if not second.needs_observation(i/HZ):
            assert not calls
        step = second.update(observation, {"wrist": "real_wrist"}, pose, command, command[:3], Q)
        assert np.linalg.norm(step[:3] - command[:3]) <= .12/HZ+1e-9
        assert step[-1] == 1.
        command = step
        if second.done:
            break
    assert calls == ["capture", "plan"] and i/HZ > .2


def test_physical_feedback_over_oracle(tmp_path):
    active, _ = trial(tmp_path, full=True)
    active.measured_width = .003
    active._finish_lift(8.)
    assert active.outcome == "empty_gripper"
    active.initial = {"poses": {}}
    assert recovery.may_retry(active)
    active.phase = "carry"
    assert not recovery.may_retry(active)


def test_zero_time_left_never_retries(tmp_path):
    active, seq = trial(tmp_path)
    finish(active, 18., "no_grasp")
    assert seq.advance(active, None, 18., expired=True) is None
    assert len(seq.report(18.)["attempts"]) == 1
    assert not (tmp_path/"retry_1").exists()


@pytest.mark.parametrize("job", ["A3", "I3"])
def test_retry_before_next_target_and_unchanged_order(tmp_path, job):
    active, seq = trial(tmp_path, job, full=True)
    targets = active.case["targets" if job == "A3" else "assembly_steps"]
    pose = lambda _: (np.asarray(active.case["destination"])+[0., 0., .02], Q)
    t = 0.
    for i, target in enumerate(targets):
        assert active.target == target
        assert active.execution.get("orientation", "legacy") == "legacy"
        finish(active, 0., "approach_not_reached")
        t += 1.
        second = seq.advance(active, pose, t)
        assert second.target == target and second.adapter is active.adapter
        assert second.execution["orientation"] == "symmetric_feasible"
        finish(second, 2., "delivery_success", held=True)
        second.events.append(dict(phase="carry", time_s=1.))
        t += 2. + 1/HZ
        active = seq.advance(second, pose, t)
    assert active is None
    row = seq.report(t)
    assert row["success"] and len(row["cycles"]) == len(targets)
    assert row["grasp_scores"]["recovered_grasps"] == len(targets)
    assert row["grasp_scores"]["extra_s"] == pytest.approx(len(targets)*(1+1/HZ))
    assert [a["target"] for a in row["attempts"]] == [p for p in targets for _ in range(2)]


def test_displaced_delivery_stops_before_retry(tmp_path):
    first, seq = trial(tmp_path, "A3", full=True)
    finish(first, 1., "delivery_success", held=True)
    second = seq.advance(first, lambda _: (np.asarray(first.case["destination"])+[0., 0., .02], Q), 1.)
    finish(second, 1., "no_grasp")
    assert seq.advance(second, lambda _: (np.zeros(3), Q), 2.+1/HZ) is None
    row = seq.report(2.+1/HZ)
    assert row["outcome"] == "prior_fruit_outside_bin" and not row["success"]
    assert row["grasp_scores"]["retries"] == 0 and row["harvested_count"] == 0


def test_equivalent_roll_is_specific_to_geometry(tmp_path):
    active, _ = trial(tmp_path)
    active.method = "ggcnn"
    finish(active, 2., "approach_not_reached")
    assert recovery.retry_config(active) is active.request["config"]


def test_report_denominators_and_protocol_label(tmp_path):
    root = tmp_path / "K1-native-101" / "geometry"
    root.mkdir(parents=True)
    active, seq = trial(root)
    finish(active, 1., "no_grasp")
    second = seq.advance(active, None, 1.)
    finish(second, 8. - seq.start, "grasp_success", held=True)
    assert seq.advance(second, None, 8.) is None
    row = dict(seq.report(8.), result_dir=str(root), sim_seconds=8.,
               videos={"overview": str(root / "videos/full.mp4"), "wrist": "videos/wrist.mp4"})
    ref = dict(case_id=active.case["id"], result_dir=str(root.parent/"reference"),
               method="capture", outcome="reference_ready")
    (tmp_path/"manifest.json").write_text(json.dumps(
        dict(run_type="live_retry", stage_eval={"grasp_retries": 1, "stages": ["grasp"]})))
    assert grasp_eval.summarize(tmp_path, [ref], [row], ["geometry"], cases=[active.case], benchmark="unified")
    result = json.loads((tmp_path/"results.json").read_text())
    stats = result["methods"]["geometry"]
    assert result["run_type"] == "live_retry" and stats["entered"] == {"grasp": 1}
    assert stats["successes"] == 1 and stats["grasp_scores"]["first_grasp_successes"] == 0
    assert stats["grasp_scores"]["retries"] == stats["grasp_scores"]["retry_grasp_successes"] == 1
    report = (tmp_path/"report.md").read_text()
    assert "0/1 | 1/1 | 1 | 7.000" in report
    assert "[no_grasp](K1-native-101/geometry/attempt.json)" in report
    assert "[grasp_success](K1-native-101/geometry/retry_1/attempt.json)" in report
    assert "[全景](K1-native-101/geometry/videos/full.mp4)" in report
    assert "[腕视](K1-native-101/geometry/videos/wrist.mp4)" in report
    assert str(tmp_path) not in report


def test_first_success_leaves_retry_rate_undefined(tmp_path):
    root = tmp_path / "K1-native-101" / "geometry"
    root.mkdir(parents=True)
    active, seq = trial(root)
    finish(active, 6., "grasp_success", held=True)
    assert seq.advance(active, None, 6.) is None
    row = dict(seq.report(6.), result_dir=str(root))
    assert row["grasp_scores"]["successes_without_retry"] == 1
    assert len(row["attempts"]) == 1 and not (root / "retry_1").exists()
    ref = dict(case_id=active.case["id"], result_dir=str(root.parent / "reference"),
               method="capture", outcome="reference_ready")
    (tmp_path / "manifest.json").write_text(json.dumps(dict(run_type="live_retry")))
    assert grasp_eval.summarize(tmp_path, [ref], [row], ["geometry"], cases=[active.case], benchmark="unified")
    report = (tmp_path / "report.md").read_text()
    assert "1/1 | — | 0 | 0.000 | 1 | —" in report and "0/0" not in report


def test_recovered_grasp_does_not_erase_later_transport_failure(tmp_path):
    active, seq = trial(tmp_path, full=True)
    finish(active, 2., "no_grasp")
    retry = seq.advance(active, None, 2.)
    retry.phase = "carry"
    retry.events.append(dict(phase="carry", time_s=8.))
    finish(retry, 13., "dropped_in_transit", held=True)
    end = seq.start + 13.
    assert seq.advance(retry, None, end) is None
    row = seq.report(end)
    assert row["stages"]["grasp"] and not row["stages"]["transport"]
    assert not row["success"] and row["outcome"] == "dropped_in_transit"
    scores = row["grasp_scores"]
    assert scores["first_grasp_successes"] == scores["successes_with_retry"] == 0
    assert scores["recovered_grasps"] == scores["cases_with_retry"] == 1
    assert scores["extra_s"] == pytest.approx(8. + 1/HZ)


def test_access_retry_never_pushes_door_again(tmp_path):
    from ambench_harness.unified.sequence import AccessTrial

    original, base = trial(tmp_path, "K3")
    active = AccessTrial(original.request)
    active.start_task({}, base.scene)
    active.adapter = original.adapter
    active.pick_start = 9.
    active.diagnostics["door_travel_m"] = .45
    active.events.append(dict(phase="pick", time_s=9.))
    seq = WorkSequence(active, base.scene)
    finish(active, 10., "no_grasp")
    retry = seq.advance(active, None, 10.)
    assert not retry.door and retry.retrying and len(retry.route) == 1
    assert seq.start + retry.remaining == pytest.approx(9.+54.)
    finish(retry, 3., "grasp_success", held=True)
    assert seq.advance(retry, None, seq.start+3.) is None
    row = seq.report(seq.start+3.)
    assert row["stages"]["access"] and row["stages"]["grasp"]


def test_budget_exhaustion_is_not_another_retry(tmp_path):
    active, seq = trial(tmp_path)
    finish(active, 12., "approach_not_reached")
    second = seq.advance(active, None, 12.)
    pose = lambda _: (np.array([.51, -.28, .95]), Q)
    cmd = np.r_[TOOL, 1.]
    assert second.update({"time_s": second.remaining}, {}, pose, cmd, TOOL[:3], Q) is cmd
    assert second.outcome == "retry_budget_exhausted" and not second.success
