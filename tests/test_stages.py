"""Stage boundaries, instrumentation and separation of oracle inputs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness import grasp_eval
from ambench_harness.perception_eval import score
from ambench_harness.tools.contracts import Detection
from ambench_harness.unified import HZ, build_cases
from ambench_harness.unified.missions import PROTOCOL
from ambench_harness.unified.stages import Prefix, compare, digest, selection


def test_work_order_approach_cli(capsys):
    assert grasp_eval.main(["--unified", "--stages", "approach", "--methods", "geometry", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["stage_eval"]["stages"] == ["approach"]
    assert len(plan["arm_reference_deg"]) == len(plan["cases"]) == 9
    assert all(c["mode"] == "native" for c in plan["cases"])


@pytest.mark.parametrize("stages", [["transport", "retreat"], ["place", "grasp"], ["approach", "place"]])
def test_no_skipping(stages):
    with pytest.raises(ValueError):
        selection(stages)


def test_start_eligibility_and_integrity(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"methods": ["geometry"]}))
    directory = tmp_path / "unit/geometry"
    directory.mkdir(parents=True)
    path = directory / "trajectory.npz"
    quat = np.tile([1., 0., 0., 0.], (20, 1))
    z = np.zeros((20, 3))
    np.savez(path, time_s=np.arange(20)/HZ, base_m=z, tool_pose=np.c_[z, quat], arm_rad=np.zeros((20, 4)),
             object_m=z, object_quat=quat, base_quat=quat, jaw_m=np.zeros(20), command=np.zeros((20, 8)))
    row = dict(case_id="unit", method="geometry", success=False, protocol=PROTOCOL,
               eligible_starts={"transport": True, "place": False}, trajectory_sha256=digest(path),
               phase_events=[dict(phase="pick", time_s=0), dict(phase="carry", time_s=16/HZ)])
    (directory / "grasp.json").write_text(json.dumps(row))
    prefix = Prefix(tmp_path, {"id": "unit"}, "transport")
    assert prefix.commands.shape == (17, 8)
    expected = prefix.expected
    assert compare(expected, dict(expected, base_quat=-expected["base_quat"]))["passed"]
    motion = expected["object_m"].copy()
    motion[-2, 0] += .001
    result = compare(expected, dict(expected, object_m=motion))
    assert result["errors"]["object_m"] < .003 and not result["passed"]
    with pytest.raises(ValueError):
        Prefix(tmp_path, {"id": "unit"}, "place")
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError):
        Prefix(tmp_path, {"id": "unit"}, "transport")


def test_frozen_perception_does_not_replace_misses(tmp_path):
    mask = np.zeros((20, 20), bool)
    mask[4:13, 4:12] = True
    view = SimpleNamespace(depth=np.ones_like(mask))
    methods = {"detection": "det", "segmentation": "seg"}
    registry = SimpleNamespace(detect=lambda *args: [])
    result = score(view, mask, "can", list(methods), methods, registry, tmp_path)
    assert result["outcome"] == "no_detection" and "mask_iou" not in result
    boxes = []
    registry.detect = lambda *args: [Detection([0, 0, 2, 2]), Detection([4, 4, 12, 13])]
    registry.segment = lambda _, v, b: boxes.append(b) or np.zeros_like(mask)
    result = score(view, mask, "can", list(methods), methods, registry, tmp_path)
    assert result["box_iou"] == result["mask_iou"] == 0
    score(view, mask, "can", ["segmentation"], methods, registry, tmp_path)
    assert boxes == [[0, 0, 2, 2], [4, 4, 12, 13]]



def test_motion_plugin_sees_only_public_waypoint_and_robot(monkeypatch):
    import sys
    from collections import deque
    from ambench_harness.tools.contracts import Step
    from ambench_harness.unified.transfer import TransferTrial

    def planner(args, context):
        assert set(args) == {"phase", "nominal", "destination"}
        assert not context.views and not context.landmarks and not context.target_observations
        assert context.observation.jaw_width == .04
        assert context.holding and args["phase"] == "carry"
        return [args["nominal"]]

    monkeypatch.setitem(sys.modules, "stage_test_plugin", SimpleNamespace(plan=planner))
    step = Step(np.array([0., .52, 1., 1., 0., 0., 0., -1.]), .15)
    trial = SimpleNamespace(phase="carry", motion={"transport": "stage_test_plugin:plan"},
                            motion_pose=step.goal, motion_width=.04, command=step.goal,
                            case={"destination": [0., .52, .92], "source": [1., 0., 2., 3.]},
                            adapter=SimpleNamespace(gripper=None), steps=deque())
    TransferTrial._waypoints(trial, step)
    assert trial.steps.popleft() is step


@pytest.mark.parametrize("bad", [None, "broken_hold", "replay_drift", "retry_source", "missing_event"])
def test_transport_replays_actual_hold_before_first_waypoint(tmp_path, bad):
    from ambench_harness.unified.transfer import TransferTrial

    case, = build_cases(dict(mission="work_order", seeds=[101], jobs=["K1"]))
    name = case["target"]
    directory = tmp_path / case["id"] / "geometry"
    directory.mkdir(parents=True)
    (tmp_path / "manifest.json").write_text(json.dumps(
        dict(methods=["geometry"], stage_eval={"grasp_retries": int(bad == "retry_source")})))
    path = directory / "trajectory.npz"
    ticks = 1 + HZ
    quat = np.tile([1., 0., 0., 0.], (ticks, 1))
    xyz = np.zeros((ticks, 3))
    xyz[:, 2] = np.minimum(.14, np.arange(ticks)/HZ)
    jaw = np.full(ticks, .04)
    if bad == "broken_hold":
        jaw[-30] = 0.  # outside the 0.1 s replay window, inside the required 0.5 s hold
    commands = np.c_[xyz, quat, -np.ones(ticks)]
    np.savez(path, time_s=np.arange(ticks)/HZ, base_m=xyz, tool_pose=commands[:, :7],
             arm_rad=quat, object_m=xyz, object_quat=quat, base_quat=quat, jaw_m=jaw, command=commands)
    events = [dict(phase="pick", time_s=0.), dict(phase="carry", time_s=1.)]
    row = dict(case_id=case["id"], method="geometry", protocol=PROTOCOL,
               eligible_starts={"transport": True}, trajectory_sha256=digest(path),
               phase_events=events[1:] if bad == "missing_event" else events)
    (directory / "grasp.json").write_text(json.dumps(row))
    if bad in ("retry_source", "missing_event"):
        with pytest.raises(ValueError):
            Prefix(tmp_path, case, "transport")
        return
    request = dict(case=case, method="quintic", output=tmp_path, reference=directory, duration=18.,
                   config=dict(stage_eval=dict(stages=["transport"], source=str(tmp_path))))
    active = TransferTrial(request)
    active.start_task({}, dict(anchors={name: [0.]*3}, sizes={name: [.05]*3}, objects={name: [0.]*3},
                               receiver=case["receiver"], destination=case["destination"],
                               rotations={name: quat[0]}))
    active.adapter = SimpleNamespace(gripper=SimpleNamespace(open_width=.09, closed_width=.002,
                                                           tip_offset=np.zeros(3)))
    for k in range(ticks):
        pos = xyz[k].copy()
        if bad == "replay_drift" and k == HZ-2:
            pos[0] += .005
        state = SimpleNamespace(pose=commands[k], jaw_width=jaw[k])
        command = active.update({"time_s": k/HZ}, {}, lambda _: (pos, quat[k]),
                                commands[k], pos, quat[k])
        np.testing.assert_array_equal(command, commands[k])
        active.log_tick(k/HZ, state, xyz[k], command, quat[k], quat[k])
    replay = active.diagnostics["replay"]
    assert replay["passed"] is (bad is None)
    if bad:
        assert active.outcome == "stage_start_mismatch" and not active.steps
        if bad == "broken_hold":
            assert not replay["prerequisites"]["grasp"] and not any(replay["errors"].values())
    else:
        assert active.phase == "carry" and not active.judge.lost and active.steps
        assert active.carry_start == 1. and active.hold_started <= .5
        assert active.report("time_limit")["stages"]["grasp"] is None
