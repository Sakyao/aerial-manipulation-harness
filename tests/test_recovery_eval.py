"""Small deterministic controller fixtures. None of these tests is a simulator score."""

import json
import socketserver
import tempfile
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness import grasp_eval, unified
from ambench_harness.recovery import policy, skills
from ambench_harness.recovery.agent import Handler, TOOLS, vision_action
from ambench_harness.recovery.cases import Scenario, read
from ambench_harness.recovery.cli import request_for, worker_folder
from ambench_harness.recovery.metrics import metrics, summarize
from ambench_harness.recovery.trial import RecoveryTrial, verified_start
from ambench_harness.unified import HZ, missions, stages

Q = [1., 0., 0., 0.]
TIP = np.array([.18, 0., 0.])
PHASES = dict(pick=0, carry=210, lower=655, open=695, retreat=790, finished=962)


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False))


def fixture(root, *, failure=False):
    case, = unified.build_cases(dict(mission="work_order", jobs=["K1"], seeds=[1]))
    target = case["target"]
    origin = [-.51, -.52, .952]
    scene = dict(objects={target: origin}, sizes={target: [.04]*3},
                 rotations={target: Q}, anchors={target: [0.]*3},
                 receiver=case["receiver"], destination=case["destination"])
    job = root / case["id"] / "geometry"
    job.mkdir(parents=True)
    stage = dict(stages=list(stages.STAGES), grasp_retries=0)
    manifest = dict(benchmark="unified", platform="fa_hexa", controller="mpc", methods=["geometry"],
                    stage_eval=stage, cases=[case], physics_hz=HZ, grasp_mpc_hz=HZ,
                    task_catalogue=unified.fingerprint(), success_protocol=missions.PROTOCOL,
                    run_type="single_attempt", room=dict(scenes={case["scene"]: scene}, sources={}),
                    execution_by_method=dict(geometry=unified.execution("geometry")))
    save(root / "manifest.json", manifest)
    n = 125 if failure else 963
    a = np.arange(n)
    point = np.tile(origin, (n, 1))
    if not failure:
        point[:, 2] += np.interp(a, [50, 105, 655, 690], [0., .14, .14, 0.])
        point[:, 1] += np.interp(a, [210, 610], [0., 1.05])
    quat = np.tile(Q, (n, 1))
    tool = np.c_[point-TIP, quat]
    tool[:, 2] += np.interp(a, [790, 880], [0., .16])
    closing = (a >= 35) & (a <= 695) & (not failure)
    command = np.c_[tool, np.where(closing, -1., 1.)]
    data = dict(time_s=a/HZ, object_m=point, command=command, tool_pose=tool,
                jaw_m=np.where(closing, .04, .09), object_quat=quat, base_m=np.zeros((n, 3)),
                base_quat=quat, arm_rad=np.zeros((n, 4)))
    np.savez(job / "trajectory.npz", **data)
    row = dict(target=target, case_id=case["id"], method="geometry", returncode=0,
               protocol=missions.PROTOCOL, success=not failure, close_commanded=not failure,
               outcome="approach_not_reached" if failure else "delivery_success",
               eligible_starts=dict.fromkeys(stages.STAGES[1:], True),
               trajectory_sha256=stages.digest(job / "trajectory.npz"),
               phase_events=[dict(phase=k, time_s=v/HZ) for k, v in PHASES.items()])
    save(job / "grasp.json", row)
    return job


def exercise(source, output, kind="after_pick", agent="continue", mismatch=None, peer=None):
    spec = dict(source=str(source), kind=kind)
    s = Scenario(**spec)
    options = dict(scenario=spec, key=s.key, agent=agent, verify_start=peer)
    request = request_for(s, options, output, False)
    folder = worker_folder(output)
    folder.mkdir(parents=True)
    trial = RecoveryTrial(request)
    save(folder / "request.json", request)
    trial.start_task({}, s.scene)
    trial.adapter = SimpleNamespace(gripper=SimpleNamespace(open_width=.09, closed_width=.002, tip_offset=TIP))
    d = s.cycles[0].data
    image = dict(rgb=np.zeros((6, 6, 3), np.uint8), depth_m=np.ones((6, 6)), intrinsics=np.eye(3),
                 position_m=np.zeros(3), optical_quat_wxyz=np.array(Q), label="secret", mask="secret")
    cmd = d["command"][0]
    for i, sample in enumerate(d["command"]):
        tool, width = d["tool_pose"][i], d["jaw_m"][i]
        obj = d["object_m"][i].copy()
        if kind == "missed_pick" and i > s.check_tick:
            width = .09 if cmd[-1] > 0 else .002
            obj = d["object_m"][0].copy()
        if i == mismatch:
            obj[0] += .01
        robot = dict(gripper_finger_m=width/2, base_pos=d["base_m"][i],
                     base_quat_wxyz=d["base_quat"][i], arm_joint_pos=d["arm_rad"][i])
        obs = dict(robot=robot, time_s=i/HZ)
        if trial.needs_observation(i/HZ):
            obs["cameras"] = dict(wrist=image)
        cmd = trial.update(obs, None, lambda _: (obj, np.array(Q)), cmd, tool[:3], tool[3:])
        trial.log_tick(i/HZ, SimpleNamespace(pose=tool, jaw_width=width), d["base_m"][i], cmd,
                       d["arm_rad"][i], d["base_quat"][i])
        if s.label == "normal" and not trial.done:
            np.testing.assert_allclose(cmd, sample, atol=1e-9)
        if trial.done:
            break
    row = trial.report("time_limit")
    save(folder / "result.json", dict(grasp_trial=row))
    save(output / "manifest.json", dict(s.describe(), agent=agent, agent_id=agent))
    save(output / "score.json", dict(row, agent_id=agent))
    return row


def test_pair_has_same_goal_budget_and_no_fake_contact(tmp_path):
    root = tmp_path / "source"
    fixture(root)
    for a, b in (("after_pick", "missed_pick"), ("after_transport", "off_target")):
        left, right = Scenario(root, a), Scenario(root, b)
        assert left.key != right.key and left.pair == right.pair
        assert left.budget == right.budget and left.handoff == right.handoff
        n = right.check_tick
        np.testing.assert_array_equal(left.prefix[:n], right.prefix[:n])
        assert left.case == right.case and left.scene == right.scene
        if b == "missed_pick":
            np.testing.assert_array_equal(left.prefix[:, :-1], right.prefix[:, :-1])
            assert right.prefix[n, -1] > 0 and right.prefix[-1, -1] < 0
        else:
            assert np.linalg.norm(right.prefix[-1, :3] - left.prefix[-1, :3]) > .15
            assert np.max(np.abs(np.diff(right.prefix[:, 1]))) < .005


@pytest.mark.parametrize("kind", ["after_pick", "after_transport"])
def test_normal_run_follows_commands_and_scores_physical_release(tmp_path, kind):
    source = tmp_path / "demo"
    fixture(source)
    a, b = tmp_path / "a", tmp_path / "b"
    row = exercise(source, a, kind)
    assert row["physical_start_verified"] and row["success"] and row["recovered"] is None
    assert all(row["cycles"][0]["stages"].values())
    matched = exercise(source, b, kind, "feedback", peer=str(worker_folder(a)))
    assert matched["checks"]["peer"]["passed"]
    stats = summarize([a, b])
    assert stats["common_starts"] == 1 and stats["by_agent"]["feedback"]["common"]["false_alarm"]["count"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([a, a])
    msg = read(worker_folder(a) / "view_00.json")
    assert "secret" not in json.dumps(msg) and "mask" not in msg["wrist"]
    assert not {"case", "seed", "label", "object_m", "ground_truth", "outcome", "path", "kind"} & msg.keys()
    assert "depth_mm_png" in msg["wrist"] and len(msg["history"]) == 11


def test_wrong_replay_and_unchanged_transport_are_unscored(tmp_path):
    source = tmp_path / "demo"
    fixture(source)
    bad = exercise(source, tmp_path / "a", mismatch=209)
    assert bad["outcome"] == "prefix_mismatch" and not bad["scored"] and bad["success"] is None
    unrealized = exercise(source, tmp_path / "b", "off_target")
    assert unrealized["outcome"] == "disturbance_not_realized" and not unrealized["decisions"]
    assert summarize([tmp_path / "a", tmp_path / "b"])["common_starts"] == 0


def test_verified_empty_gripper_requires_an_agent_decision(tmp_path, monkeypatch):
    source = tmp_path / "demo"
    fixture(source)
    prep = exercise(source, tmp_path / "p", "missed_pick", "prepare")
    assert prep["physical_start_verified"] and not prep["scored"] and not prep["decisions"]
    row = exercise(source, tmp_path / "c", "missed_pick")
    assert row["scored"] and not row["recovered"] and not row["success"]
    assert [d["action"]["skill"] for d in row["decisions"]] == ["transport", "place", "withdraw", "finish"]
    monkeypatch.setattr(policy, "decide", lambda *args: dict(skill="finish", diagnosis="empty"))
    peer = str(worker_folder(tmp_path / "p"))
    row = exercise(source, tmp_path / "d", "missed_pick", "feedback", peer=peer)
    assert row["diagnosis"] == "empty" and row["scored"] and not row["success"] and not row["recovered"]
    assert row["scored_s"] == 0 and row["cycles"][0]["outcome"] == "extraction_not_held"
    with pytest.raises(ValueError):
        verified_start(peer, Scenario(source, "after_pick"))


def test_natural_failure_must_be_a_real_compatible_trajectory(tmp_path):
    src, fail = tmp_path / "s", tmp_path / "f"
    fixture(src)
    job = fixture(fail, failure=True)
    x = Scenario(src, "failed_approach", failed=fail)
    assert x.handoff == 124 and x.pair == Scenario(src, "after_pick").pair
    with pytest.raises(ValueError):
        Scenario(src, "failed_approach", failed=src)
    (job / "trajectory.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        Scenario(src, "failed_approach", failed=fail)


def test_blind_suite_requires_matched_physical_starts(tmp_path, capsys):
    source = tmp_path / "s"
    fixture(source)
    a, b = tmp_path / "a", tmp_path / "b"
    exercise(source, a, "after_pick", "prepare")
    exercise(source, b, "missed_pick", "prepare")
    packets = [read(worker_folder(p) / "view_00.json") for p in (a, b)]
    assert packets[0].keys() == packets[1].keys()
    assert all(packets[0][key] == packets[1][key] for key in ("remaining_s", "next_planned_skill",
                                                               "instruction", "skills", "planned_ee_wxyz"))
    args = ["recovery", "suite", "--agent", "continue", "--dry-run", "--starts"]
    assert grasp_eval.main([*args, str(a), str(b)]) == 0
    assert capsys.readouterr().out.count('"physical_start_verified": false') == 2
    for missing in ([a], [b], [a, b, b]):
        with pytest.raises(SystemExit):
            grasp_eval.main(args + list(map(str, missing)))


def test_action_validation_and_independent_feedback():
    frame = dict(rgb=np.zeros((6,6,3), np.uint8), depth_m=np.ones((6,6)), intrinsics=np.eye(3),
                 position_m=np.zeros(3), optical_quat_wxyz=Q)
    robot = dict(base_pos=np.zeros(3), base_quat_wxyz=Q, arm_joint_pos=np.zeros(4))
    pose = np.array([0., 0., 1., *Q, -1.])
    obs = policy.packet("Deliver", "transport", pose, [(0.,pose,.002,pose)], frame, robot, 5., 0, 1, [])
    assert policy.decide(obs, "continue")["skill"] == "transport"
    assert policy.decide(obs, "feedback") == dict(skill="reobserve", diagnosis="empty")
    obs["history"][0].update(jaw_m=.04, command=[0., -.12, 1., *Q, -1.])
    move = policy.decide(obs, "feedback")
    assert move["delta_m"] == [0., .12, 0.]
    for action in (dict(skill="reset"), dict(skill="finish", success=True), dict(skill="move"),
                   dict(skill="move", delta_m=[.5, 0., 0.]), dict(skill="move", delta_m=[0., 0., np.nan])):
        with pytest.raises(ValueError):
            skills.validate(action)


def test_socket_and_vision_bridge_only_send_the_public_packet(tmp_path):
    source = tmp_path / "s"
    fixture(source)
    exercise(source, tmp_path / "r")
    packet = read(worker_folder(tmp_path / "r") / "view_00.json")
    assert set(packet["skills"]) == set(TOOLS)
    calls = []

    def decide(context, images, purpose):
        calls.append((context, images, purpose))
        return dict(tool="transport", args=dict(diagnosis="normal")), {}

    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        endpoint = directory + "/a"
        with socketserver.UnixStreamServer(endpoint, Handler) as server:
            server.decide = lambda p: vision_action(SimpleNamespace(decide=decide), p)
            thread = Thread(target=server.handle_request, daemon=True)
            thread.start()
            response = policy.decide(packet, "socket", endpoint)
            thread.join(2.)
    assert not thread.is_alive() and response == dict(skill="transport", diagnosis="normal")
    (context, images, purpose), = calls
    assert purpose == "recovery" and images == {"wrist": packet["wrist"]["rgb_png"]}
    assert context["wrist_depth_mm_4x4"] == [[1000]*4]*4
    assert not {"case", "kind", "ground_truth", "episode", "scene", "agent_id"} & context.keys()


def test_detection_and_completion_use_separate_denominators():
    common = dict(decisions=[], pair="p", scored_s=10., recovery_s=None)
    rows = [dict(common, ground_truth="normal", diagnosis="empty", success=True, recovered=None),
            dict(common, ground_truth="empty", diagnosis="misaligned", success=False, recovered=True, recovery_s=2.),
            dict(common, ground_truth="approach", diagnosis="unknown", success=False, recovered=False)]
    m = metrics(rows)
    assert m["false_alarm"]["rate"] == 1 and m["detection"]["rate"] == .5 and m["diagnosis"]["rate"] == 0
    assert m["recovery"]["rate"] == .5 and m["completion_after_deviation"]["count"] == 0
    assert metrics([])["recovery"]["rate"] is None


def test_dry_run_is_disjoint_from_retry(tmp_path, capsys):
    fixture(tmp_path)
    args = ["recovery", "--source", str(tmp_path), "--kind", "missed_pick", "--agent", "feedback", "--dry-run"]
    assert grasp_eval.main(args) == 0
    assert not json.loads(capsys.readouterr().out)["physical_start_verified"]
    for extra in (["--grasp-retries", "1"], ["--agent", "socket"], ["--failed-from", str(tmp_path)]):
        with pytest.raises(SystemExit):
            grasp_eval.main(args + extra)
