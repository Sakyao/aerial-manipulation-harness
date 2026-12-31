"""Executable checks of grasp and recovery interfaces, with no simulator or model service."""
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness import unified
from ambench_harness.recovery import policy
from ambench_harness.recovery.agent import vision_action
from ambench_harness.skills import bind_skill
from ambench_harness.tools.backends import GRASP_POSE_BACKENDS
from ambench_harness.tools.backends.grasp import grasp_steps
from ambench_harness.tools.contact_guard import ContactGuard, DOCK_SPEED, TOUCH, contact_thresholds
from ambench_harness.tools.contracts import (GripperGeometry, Observation, Step, TargetObservation,
                                             ToolContext, ToolUnavailable, View)
from ambench_harness.tools.execution import settings
from ambench_harness.tools.gripper import CalibratedGripper
from ambench_harness.tools.registry import ToolRegistry
from ambench_harness.tools.self_filter import scene_keep

POSE = np.array([0., 0., .235, 1., 0., 0., 0., 1.])


def _context(secret="K3/can"):
    frame = View(np.ones((101, 101, 3), np.uint8), np.full((101,101), .46),
                 np.array([[200.,0.,50.], [0.,200.,50.], [0.,0.,1.]]), np.zeros(3), np.eye(3))
    mask = np.zeros(frame.depth.shape, bool)
    mask[46:55, 38:63] = True
    frame.depth[mask] = .30
    state = Observation(POSE.copy(), .08)
    target = TargetObservation(frame, mask, secret, state)
    landmark = SimpleNamespace(camera=secret, box=(0, 0, 1, 1), point=[99., 99., 99.], label=secret)
    closed = np.array([[[-.05,-.01,-.01], [0.,-.001,.01]], [[-.05,.001,-.01], [0.,.01,.01]]])
    hand = CalibratedGripper(np.zeros(3), .002, .08,
                             np.array([[-.065,-.05,-.015], [-.045,.05,.015]]), closed,
                             closed + [[[0.,-.039,0.]], [[0.,.039,0.]]], secret,
                             wrist=np.array([[-.12,-.01,-.01], [-.08,.01,.01]]))
    return ToolContext(state, {secret: landmark, "receiver": landmark}, {secret: frame}, hand, 1., False,
                       {secret: target, "receiver": target},
                       dict(ground_truth=secret, observation_sha256="a"*64, geometry_anchor="planar_rim"),
                       {"historical": True}, secret, (POSE[:7], np.arange(4)))


def _steps(context):
    return grasp_steps(np.array([0., 0., .325]), np.eye(3)[[1,2,0]],
                       context.target_observations["object"].view, context)


def test_registry_rebuilds_grasp_inputs_before_availability_and_planning():
    seen = []
    registry = ToolRegistry()

    def check(args, context):
        assert args == {"target": "object"}
        assert list(context.landmarks) == list(context.target_observations) == ["object"]
        obj = context.target_observations["object"]
        assert list(context.views) == ["camera"]
        assert context.landmarks["object"].box == (38, 46, 63, 55)
        assert context.gripper.source == "robot_calibration"
        assert np.array_equal(context.landmarks["object"].point, obj.view.origin)
        assert obj.label == context.instruction == ""
        assert not context.execution and not context.diagnostics and context.robot_state is None
        assert np.array_equal(obj.captured_robot.pose, POSE)
        seen.append(obj.mask.copy())
        return True

    def plan(args, context):
        check(args, context)
        context.diagnostics["samples"] = int(context.target_observations["object"].mask.sum())
        context.views["camera"].depth[:] = 0.
        return _steps(context)

    registry.register("grasp_pose", "test", "test", plan, available=check)
    for secret in ("K3/can", "I2/lamp"):
        ctx, args = _context(secret), {"target": secret}
        assert registry.options("grasp_pose", args, ctx) == {"test": "test"}
        assert registry.plan("grasp_pose", "test", args, ctx)[-1].phase == "close"
        assert ctx.diagnostics["samples"] == 225 and ctx.diagnostics["ground_truth"] == secret
        assert ctx.diagnostics["grasp_safety"]["state"] == "observed_clear"
        assert ctx.views[secret].depth.all()
    assert len(seen) == 6 and all(np.array_equal(m, seen[0]) for m in seen)


def test_explicit_language_and_robot_inputs_stay_separate():
    registry = ToolRegistry()
    for name in ("graspmolmo", "gpd", "geometry"):
        def plan(args, ctx):
            assert ctx.instruction == ("user instruction" if name == "graspmolmo" else "")
            assert ctx.diagnostics == ({"observation_sha256": "a"*64} if name == "graspmolmo" else {})
            assert (ctx.robot_state is not None) == (name == "gpd")
            ctx.diagnostics.update(reason="no candidate")
            raise ToolUnavailable("miss")
        registry.register("grasp_pose", name, name, plan)
        source = replace(_context(), instruction="user instruction")
        with pytest.raises(ToolUnavailable, match="miss"):
            registry.plan("grasp_pose", name, {"target": "K3/can"}, source)
        assert source.diagnostics["reason"] == "no candidate"


def test_reject_hidden_inputs_and_unchecked_motion_before_execution():
    registry = ToolRegistry()
    registry.register("grasp_pose", "unsafe", "unsafe", lambda *_: [Step(POSE.copy(), .2)])
    args, ctx = {"target": "K3/can"}, _context()
    assert not registry.options("grasp_pose", {**args, "answer": 2}, ctx)
    with pytest.raises(ToolUnavailable, match="arguments"):
        registry.plan("grasp_pose", "unsafe", dict(args, radius=.01), ctx)
    registry.execution = unified.execution("geometry")
    with pytest.raises(ToolUnavailable, match="dock_and_close"):
        registry.plan("grasp_pose", "unsafe", args, ctx)
    bad = replace(ctx.target_observations["K3/can"], mask=np.ones((2, 3)))
    with pytest.raises(ToolUnavailable, match="target_mask"):
        registry.plan("grasp_pose", "unsafe", args, replace(ctx, target_observations={"K3/can": bad}))


def test_guarded_execution_accepts_docking_and_rejects_unchecked_speed():
    registry = ToolRegistry()
    ctx = _context()
    ctx = replace(ctx, gripper=replace(ctx.gripper, band=(-.045, -.005)))

    def plan(args, context):
        steps = _steps(context)
        steps[-2] = replace(steps[-2], speed=speed)
        context.diagnostics.update(selected_grasp=dict(ee_goal_local=steps[-1].goal.tolist(),
                                                       surface_local_m=[99., 99., 99.],
                                                       pregrasp_aperture_target_m=.08))
        return steps

    registry.register("grasp_pose", "test", "test", plan)
    registry.execution = unified.execution("test")
    speed = DOCK_SPEED
    assert len(registry.plan("grasp_pose", "test", {"target": "K3/can"}, ctx)) == 3
    assert ctx.diagnostics["proposal_reference"]["surface_local_m"] == [99.]*3
    np.testing.assert_allclose(ctx.diagnostics["selected_grasp"]["surface_local_m"], [0., 0., .30])
    assert ctx.diagnostics["selected_grasp"]["planned_tip_insertion_m"] == pytest.approx(.025)
    speed *= 10
    with pytest.raises(ToolUnavailable, match="inconsistent"):
        registry.plan("grasp_pose", "test", {"target": "K3/can"}, ctx)


def test_direct_plugin_cannot_bypass_geometry_even_without_a_force_controller():
    registry, ctx = ToolRegistry(), _context()
    def detour(args, context):
        steps = _steps(context)
        steps[0].goal[0] += .04
        return steps
    registry.register("grasp_pose", "detour", "detour", detour)
    with pytest.raises(ToolUnavailable, match="unchecked_approach"):
        registry.plan("grasp_pose", "detour", {"target": "K3/can"}, ctx)

    def erase_obstacle(args, context):
        context.views["camera"].depth[50, 68] = .46
        return _steps(context)
    registry.register("grasp_pose", "erase", "erase", erase_obstacle)
    ctx.views["K3/can"].depth[50, 68] = .305
    with pytest.raises(ToolUnavailable, match="non_target_in_closing_sweep"):
        registry.plan("grasp_pose", "erase", {"target": "K3/can"}, ctx)
    assert ctx.diagnostics["grasp_safety"]["state"] == "confirmed_collision"


def test_default_guard_has_no_method_exception_even_for_position_or_contact():
    common = unified.execution("geometry")
    assert common["closure_check"] == "measured_contact_region"
    assert all(unified.execution(m) == common for m in GRASP_POSE_BACKENDS)
    for options in (common, dict(common, closure_check="position_or_contact")):
        assert contact_thresholds(GRASP_POSE_BACKENDS, options) == dict.fromkeys(GRASP_POSE_BACKENDS, TOUCH)
        for method in GRASP_POSE_BACKENDS:
            guard = ContactGuard.for_execution(method, options)
            assert not guard.planar and not guard.close_delay
            for link, reason in ((0, "lateral_collision"), (2, "palm_contact"), (3, "wrist_contact")):
                forces = np.zeros((1, 4, 3))
                forces[0, link, 1] = TOUCH
                assert guard.update(forces, POSE, deque(), 0., {}) == reason
            assert guard.update(None, POSE, deque(), 0., {}) == "invalid_contact_sensor"
    for m, value in (("ggcnn", 2.), ("grconvnet_v2", 8.)):
        assert contact_thresholds((m,), unified.execution(m, historical=True)) == {m: value}
    with pytest.raises(ValueError, match="boolean"):
        settings({"historical": "false"})


def test_missing_robot_calibration_never_authorizes_removal():
    ctx = replace(_context(), execution=settings({}), gripper=GripperGeometry(np.zeros(3), 0., .1))
    for m in (*GRASP_POSE_BACKENDS, "safety"):
        assert scene_keep(np.zeros((3, 3)), [0, 1, 0], None, ctx, m).all()
        assert ctx.diagnostics["self_filter_mode"] == "raw"
    with pytest.raises(ToolUnavailable, match="mask"):
        scene_keep(np.zeros((3, 3)), [1], None, ctx, "geometry")
    with pytest.raises(ToolUnavailable, match="geometry"):
        scene_keep(np.zeros((3, 3)), [1, 0, 0], None,
                   replace(ctx, execution={"self_filter": "robot_geometry"}), "geometry")


def test_skill_rejects_unknown_and_inactive_args_and_run_override():
    args = dict(target="object", destination="tray")
    with pytest.raises(ValueError, match="Unknown"):
        bind_skill("acquire_and_place", dict(args, axis=[0, 0, 1]))
    with pytest.raises(ValueError, match="inactive"):
        bind_skill("contact_manipulation", dict(motion="press", target="handle", direction="up"))
    with pytest.raises(ValueError, match="configuration"):
        bind_skill("acquire_and_place", dict(args, retreat_after_release=False), retreat_after_release=True)
    assert bind_skill("acquire_and_place", args, retreat_after_release=True)[-1].tool == "retreat"
    press = bind_skill("contact_manipulation", dict(motion="press", target="button"), retreat_after_release=True)
    assert [s.tool for s in press] == ["locate", "contact"]


def _packet():
    robot = dict(base_pos=POSE[:3], base_quat_wxyz=POSE[3:7], arm_joint_pos=np.zeros(4), answer=42)
    frame = dict(rgb=np.zeros((6, 6, 3), np.uint8), depth_m=np.ones((6, 6)), intrinsics=np.eye(3),
                 position_m=np.zeros(3), optical_quat_wxyz=POSE[3:7], target_mask="private")
    return policy.packet("move", "transport", POSE, [(0, POSE, .08, POSE)], frame, robot, 10., 0, 1,
                         [dict(skill="observe", diagnosis="unknown")])


@pytest.mark.parametrize("path", [(), ("robot",), ("wrist",), ("history", 0), ("prior_actions", 0)])
def test_untrusted_fields_never_reach_recovery_client(path):
    packet = _packet()
    assert policy.public_packet(packet) == packet
    node = packet
    for field in path:
        node = node[field]
    node["ground_truth"] = "failed_pick"
    with pytest.raises(ValueError):
        vision_action(SimpleNamespace(decide=lambda *_: pytest.fail("model received private data")), packet)
