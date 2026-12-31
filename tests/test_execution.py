"""Execution-layer checks. CAD tests read USD only and do not start Kit."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from ambench_harness.tools.gripper import _load, panda_gripper, GripperGeometry

ROOT = Path(__file__).resolve().parents[1]


def load_hand(panda):
    pytest.importorskip("pxr.Usd")
    if panda:
        root = ROOT / "benchmarks/air_vla"
        if not (root / "amg_generated/airvla_quad_panda.usda").is_file():
            pytest.skip("External Panda asset unavailable")
        return panda_gripper(root, GripperGeometry(np.array([.047, 0., 0.]), 0, .08))
    return _load(str(ROOT / "benchmarks/ambench/source/ambench/ambench/assets/robots/hexa_scorpion.usd"),
                 "ee_link", ("arm_lfinger_joint", "arm_rfinger_joint"),
                 tuple(map(tuple, np.eye(3))), (0., 0., 0.), (.18, 0., 0.), ((.001, .001), (.045, .045)))


@pytest.mark.parametrize("panda,expected", [(False, [.194, .144]), (True, [.0473, .0384])])
def test_contact_band(panda, expected):
    hand = load_hand(panda)
    np.testing.assert_allclose([hand.front, hand.center], expected, atol=.0001)
    assert hand.wrist is not None and hand.wrist.shape == (2, 3)
    assert hand.symmetric
    assert hand.center > hand.palm[1, 0] + hand.tip_offset[0]
    print(hand.source, "front, band, wrist bounds", hand.front, hand.band, hand.wrist)

@pytest.mark.parametrize("panda", [True, False])
def test_depth_is_an_execution_only_change(panda):
    from ambench_harness.tools.execution import execution_target, measured_geometry
    hand = load_hand(panda)
    ref = np.array([.3, 0., 0.])
    for method in ("geometry", "graspgen", "gpd", "ggcnn", "grconvnet_v2"):
        options = {"planar_reference": "contact_center"}
        tip = execution_target(method, ref, np.eye(3), hand, options)
        assert execution_target(method, ref, np.eye(3), hand, {}) is ref
        if method not in ("ggcnn", "grconvnet_v2"):
            np.testing.assert_array_equal(tip, ref)
            continue
        pose = np.r_[tip - hand.tip_offset, 1., 0., 0., 0., 1.]
        record = {"ee_goal_local": pose, "surface_local_m": ref}
        info = measured_geometry(hand, pose, [.03, .035], record)
        assert info["actual_pad_insertion_m"] == pytest.approx(0.)
        assert info["actual_tip_insertion_m"] == pytest.approx(hand.front-hand.center, abs=1e-6)
        assert info["lateral_error_m"] == pytest.approx(.0025, abs=2e-6)

@pytest.mark.parametrize("panda", [False, True])
def test_gate_rejects_early_moving_or_misaligned_close(panda):
    from ambench_harness.tools.execution import ClosureGate
    g = load_hand(panda)
    gate = ClosureGate()
    pose = np.array([0., 0., 0., 1., 0., 0., 0., 1.])
    goal = dict(ee_goal_local=pose.tolist(), surface_local_m=[g.center, 0, 0],
                planned_tip_insertion_m=g.front-g.center, pregrasp_aperture_target_m=g.aperture(1.))
    log = {}
    def check(t, delta):
        q = pose.copy()
        q[:3] += delta
        return gate.check(t, g, q, np.array(g.joint_stops)[:, 1], goal, log)
    assert check(0, [-.010,0,0]) == "axial_error"
    assert check(.01, [0,.010,0]) == "lateral_error"
    assert check(.02, [0,0,0]) == "moving"
    assert check(.03, [0,0,0]) is None
    assert check(.04, [0,0,0]) is None
    assert gate.check(.05, g, pose, [0.,0.], goal, log) == "aperture_error"

def test_roll_checks_asymmetric_wrist():
    from ambench_harness.tools.backends.orientation import observed_collision, rotations
    from dataclasses import replace
    hand = replace(load_hand(True), wrist=np.array([[-.4, .05, -.01], [-.3, .1, .01]]))
    context = SimpleNamespace(gripper=hand, observation=SimpleNamespace(pose=np.r_[0,0,0,0,1,0,0]))
    rolls = rotations(np.eye(3), SimpleNamespace(optical_to_local=np.eye(3)), context)
    assert rolls[0][1] and rolls[0][0] == pytest.approx(0.)
    point = np.array([[-.35, -.075, 0.]])
    assert [observed_collision(point @ r[2], np.array([False]), hand, 1., .065)
            for r in rolls] == ["open_gripper_collision", None]
    assert len(rotations(np.eye(3), SimpleNamespace(optical_to_local=np.eye(3)), context, False)) == 1

def test_shared_filter_protects_target_and_outside():
    from ambench_harness.tools.self_filter import scene_keep
    hand = load_hand(False)
    p = hand.fingers_open[0].mean(axis=0)
    p[0] = 0.
    p[1] = hand.fingers_open[0, 1, 1] - .0002
    scene = np.array([p, p, p + [0., .0005, 0.], [1., 2., 3.]])
    target = np.array([True,False,False,False])
    view = SimpleNamespace(optical_to_local=np.eye(3), origin=hand.tip_offset)
    obs = SimpleNamespace(pose=np.r_[0.,0.,0.,1.,0.,0.,0.], jaw_width=hand.open_width)
    ctx = SimpleNamespace(execution={}, observation=obs, gripper=hand, diagnostics={})
    for mode, backend, expected in [("legacy","gpd",[1,1,1,1]),("raw","geometry",[1,1,1,1]),
                                     ("auto","safety",[1,0,1,1]),("auto","gpd_amg",[1,0,1,1]),
                                     ("robot_geometry","gpd",[1,0,1,1]),
                                     ("robot_geometry","geometry",[1,0,1,1])]:
        ctx.execution["self_filter"] = mode
        np.testing.assert_array_equal(scene_keep(scene, target, view, ctx, backend), expected)

def test_guard_latches_goals_preserves_jaw_and_aborts_overload():
    from collections import deque
    from ambench_harness.tools.contracts import GraspStep
    from ambench_harness.tools.contact_guard import ContactGuard
    pose = np.r_[0., 0., 0., 1., 0., 0., 0., 1.]
    steps = deque([GraspStep(np.r_[.1, pose[1:7], jaw], .1, phase=phase)
                   for phase, jaw in (("dock", 1.), ("close", -1.))])
    samples = np.zeros((5, 4, 3))
    log, guard = {}, ContactGuard()
    assert guard.update(None, pose, steps, 0, log) == "invalid_contact_sensor"
    for i, reason in [(0,"lateral_collision"), (2,"palm_contact"), (3,"wrist_contact")]:
        samples[2,i,1] = 1.
        assert guard.update(samples, pose, steps, 0, log) == reason
        samples.fill(0.)
    samples[2,0,0] = -1.
    assert guard.update(samples, pose, steps, 0, log) is None
    assert [s.goal[0] for s in steps] == [0.,0.]
    assert [s.goal[7] for s in steps] == [1.,-1.]
    assert guard.update(samples, pose, steps, .04, log) == "axial_overload"

def test_roll_block_does_not_select_another_candidate(monkeypatch):
    from ambench_harness.tools.backends import grasp, orientation
    from ambench_harness.tools.contracts import ToolUnavailable
    hand = load_hand(False)
    context = SimpleNamespace(gripper=hand, execution={"orientation":"symmetric_feasible"},
                              observation=SimpleNamespace(pose=np.r_[0,0,0,1,0,0,0,1]), diagnostics={})
    seen = []
    def blocked(frame, view, context, target_mask, tip, jaw, allow_flip):
        seen.append(tip[0])
        raise ToolUnavailable("no_feasible_roll_for_selected_grasp")
    monkeypatch.setattr(orientation, "select_roll", blocked)
    candidates = [np.r_[x,0,0,np.eye(3).ravel(),x,.04] for x in (.2,.3)]
    with pytest.raises(ToolUnavailable, match="no_feasible_roll"):
        grasp.plan_ranked_grasps(candidates, None, context, "wrist", "gpd", 0)
    assert seen == [.3]


def test_force_contact_does_not_authorize_close():
    from ambench_harness.airvla_grasp import GraspTrial
    from ambench_harness.tools.contact_guard import ContactGuard
    from ambench_harness.tools.contracts import GraspStep
    from ambench_harness.tools.execution import ClosureGate
    from collections import deque
    trial = object.__new__(GraspTrial)
    hand = load_hand(False)
    goal = np.r_[.02,0.,0.,1.,0.,0.,0.,1.]
    trial.steps = deque([GraspStep(goal.copy(), .02, phase="dock"),
                         GraspStep(np.r_[goal[:7],-1.], .13, phase="close")])
    trial.adapter = SimpleNamespace(gripper=hand)
    trial.gate, trial.guard = ClosureGate(), ContactGuard()
    trial.diagnostics = {"selected_grasp":{"ee_goal_local":goal,"pregrasp_aperture_target_m":hand.aperture(1.)}}
    trial.finger_positions = np.array(hand.joint_stops)[:,1]
    trial.execution, trial.close_commanded = {}, False
    trial.command = goal.copy()
    measured = goal.copy()
    measured[0] = 0.
    trial.force_samples = np.zeros((1,4,3))
    trial.force_samples[0,0,0] = -.25
    assert not trial._check_dock(trial.steps[0], .5, measured)
    assert trial.diagnostics["closure_block"] == "axial_error"
    assert trial._interpolate(trial.steps[0], .7)[0] == pytest.approx(0.)
    assert trial.steps[1].goal[0] == 0.
    assert trial.command[-1] == 1.


@pytest.mark.parametrize("panda", [False, True])
def test_native_gpd_uses_distal_tip_and_real_hand(panda, tmp_path, monkeypatch):
    from ambench_harness.tools.backends.gpd import execute_choice, native_dimensions
    from ambench_harness.tools.backends.gpd.detector import configure_native
    from ambench_harness.tools.contracts import TargetObservation
    hand = load_hand(panda)
    dim = native_dimensions(hand)
    assert dim["hand_outer_diameter"] - 2*dim["finger_width"] == pytest.approx(hand.aperture(1.))
    assert dim["hand_depth"] == pytest.approx(.04630 if panda else .09850, abs=1e-5)
    assert dim["hand_height"] == pytest.approx(.01050 if panda else .013, abs=1e-5)
    lines = configure_native(["hand_geometry_filename = 0", "init_bite = 0.01",
                              "num_samples = 30", "max_aperture = 0.085"], tmp_path, tmp_path, dim)
    assert "num_samples = 30" in lines
    assert "init_bite = 0.01" in (tmp_path / "hand_geometry.cfg").read_text()
    assert f"max_aperture = {hand.aperture(1.)}" in lines
    view = SimpleNamespace(depth=np.ones((1, 1)), intrinsic=np.eye(3),
                           optical_to_local=np.eye(3), origin=np.zeros(3))
    ctx = SimpleNamespace(gripper=hand, observation=SimpleNamespace(pose=np.r_[0,0,0,1,0,0,0,1]),
                          landmarks={"t": SimpleNamespace(camera="wrist")}, diagnostics={},
                          target_observations={"t": TargetObservation(view, np.ones((1,1), bool))})
    ctx.diagnostics["gpd_hand_geometry"] = dim
    tip = np.array([.1, .2, .3])
    axes = np.eye(3)[:, [2, 0, 1]]
    raw = np.array([np.r_[tip, axes.ravel(), .8, .04]])
    goal = np.eye(4)
    goal[:3, :3] = axes
    goal[:3, 3] = tip - hand.front * axes[:, 0]
    win = dict(raw=raw[0].tolist(), goal=goal.tolist(), rank=3, flip=False)
    report = dict(count=5, selector="gpd", selected=win)
    steps = execute_choice(report, ctx, ctx.landmarks["t"], ctx.target_observations["t"], 0.)
    assert ctx.diagnostics["selected_grasp"]["detector_rank"] == 3
    np.testing.assert_allclose(steps[-1].goal[:3] + hand.front * axes[:, 0], tip)
    np.testing.assert_array_equal(raw[0, :3], tip)


def test_graspgen_handoff_preserves_base_and_checked_rotation():
    from ambench_harness.tools.backends.graspgen import pack_grasps, clear_rolls
    transforms = np.repeat(np.eye(4)[None], 4, axis=0)
    scores = np.array([.92,.98,.90,.86])
    poses = pack_grasps(transforms, scores, .065 + .047)
    free = np.array([[True,False],[False,False],[False,True],[True,True]])
    out, allowed = clear_rolls(poses, free)
    np.testing.assert_array_equal(out[:, 12], scores[[0,2,3]])
    np.testing.assert_array_equal(allowed, [False,False,True])
    frame = np.eye(3)[:, [2,0,1]]
    np.testing.assert_allclose(out[0,3:12].reshape(3,3), frame)
    np.testing.assert_allclose(out[1,3:12].reshape(3,3), frame * [1,-1,-1])
    np.testing.assert_allclose(out[0,:3] - frame[:,0] * .047, [0.,0.,.065])
    assert len(clear_rolls(poses, np.zeros_like(free))[0]) == 0


def test_retired_grconvnet_collision_override_is_rejected():
    from ambench_harness.tools.execution import settings
    with pytest.raises(ValueError, match="Unknown grasp_execution option"):
        settings({"grconvnet_collision": "reject"})


@pytest.mark.parametrize("panda", [False, True])
def test_predicted_aperture_round_trip(panda):
    hand = load_hand(panda)
    for width in (.035, .055, .070, .125):
        q = hand.command_for_aperture(width)
        joint_sum = hand.closed_width + (q+1.)/2 * (hand.open_width-hand.closed_width)
        assert hand.aperture_from_measurement(joint_sum) == pytest.approx(min(width,hand.aperture(1.)))


@pytest.mark.parametrize("panda", [False, True])
@pytest.mark.parametrize("method", ["ggcnn", "grconvnet_v2"])
@pytest.mark.parametrize("contact", [False, True])
def test_archived_planar_trial_through_lift(panda, method, contact):
    """Drive the production control ticks. Never advance the waypoint queue in the test."""
    from scipy.spatial.transform import Rotation
    from ambench_harness.airvla_grasp import GraspTrial
    from ambench_harness.ambench_grasp import LemonTrial
    from ambench_harness.tools.backends.grasp import grasp_steps

    hand = load_hand(panda)
    dt = .02 if panda else 1 / 120
    execution = dict(closure_check="position_or_contact", approach="force_guarded", historical=True)
    trial = (GraspTrial if panda else LemonTrial)(dict(
        case=dict(target="object"), method=method, output=".", reference=".",
        config=dict(grasp_execution=execution)))
    trial.adapter = SimpleNamespace(gripper=hand, policy_to_native=Rotation.identity())
    trial.initial = {"poses": {"object": [0., 0., 0.]}}
    trial.max_withdrawal = 0.
    trial.command = np.array([-.10, 0., 0., 1., 0., 0., 0., 1.])
    trial.force_samples = np.zeros((5 if panda else 1, 4, 3))
    trial.finger_positions = np.array(hand.joint_stops)[:, 1]
    ctx = SimpleNamespace(gripper=hand, observation=SimpleNamespace(pose=trial.command), execution=execution)
    view = SimpleNamespace(origin=np.zeros(3), optical_to_local=np.eye(3))
    trial.steps.extend(grasp_steps(hand.tip_offset, np.eye(3), view, ctx,
                                  preshape_joint_sum=hand.open_width if method == "ggcnn" else None))
    trial.diagnostics["selected_grasp"] = dict(ee_goal_local=trial.steps[-1].goal.tolist(),
        surface_local_m=[hand.center, 0., 0.], planned_tip_insertion_m=hand.front-hand.center)
    trial._start_step(0.)
    stop = None
    for tick in range(round(12 / dt)):
        t = tick * dt
        measured = trial.command.copy()
        trial.force_samples.fill(0.)
        phase = getattr(trial.steps[0], "phase", None)
        if phase == "dock" or (phase == "close" and not contact):
            if contact and measured[0] > -.04:
                trial.force_samples[0, 0, 0] = -9.
                trial.force_samples[0, 0, 1] = 2.
                stop = measured[:7].copy()
            elif not contact:
                # Within the public tolerance, beyond the former geometric veto.
                measured[0] = min(measured[0], -.012)
                measured[1] = .007
        if phase == "close" and not trial.close_commanded and contact:
            measured[0] -= .023  # tracking drift must not restart approach
        if trial.close_commanded:
            trial.force_samples[:, 0, 0] = -2.
        if panda:
            obs = {"time_s": t, "robot": {"gripper_finger_m": hand.open_width/2}}
            action = trial.update(obs, None, None, trial.command, measured[:3], measured[3:7])
        else:
            obs = SimpleNamespace(pose=measured, jaw_width=hand.open_width)
            action = trial.advance(t, obs, np.zeros(3), False)
        assert not trial.done, trial.outcome
        if stop is not None:
            np.testing.assert_allclose(action[:7], stop, atol=1e-8)
        assert action[-1] == (-1. if trial.close_commanded else 1.)
        if trial.lifting:
            break
    assert trial.lifting and trial.close_commanded
    log = trial.diagnostics
    assert log["dock_stop"] == ("contact" if contact else "position")
    delay = log["first_close_s"] - log["dock_end_s"]
    assert delay == pytest.approx(.1 if method == "ggcnn" else dt)
    if contact:
        assert log["dock_end_s"] == log["contact_guard"]["stop_s"]
    else:
        assert "stop_s" not in log["contact_guard"]
        assert log["at_close"]["axial_error_m"] == pytest.approx(-.012)
    assert log["contact_guard"]["axial_n"] == pytest.approx(9. if contact else 2.)
    assert log["contact_guard"]["touch_n"] == (2. if method == "ggcnn" else 8.)


@pytest.mark.parametrize("method,limit", [("ggcnn", 2.), ("grconvnet_v2", 8.)])
def test_planar_force_projection_and_stop(method, limit):
    from ambench_harness.tools.contact_guard import ContactGuard
    pose = np.r_[0., 0., 0., 1., 0., 0., 0.]
    guard = ContactGuard(planar_method=method)
    forces = np.zeros((2, 4, 3))
    forces[:, :2, 0] = [[12., -12.], [-limit, 0.]]
    forces[0, 0, 1] = 3.
    forces[0, 2:, 2] = 4.
    log = {}
    assert guard.update(forces, pose, [], 0., log) is None
    assert guard.frozen is None
    state = log["contact_guard"]
    assert state["axial_n"] == state["touch_n"] == limit
    assert state["preclose_side_n"] == 3.
    assert state["palm_n"] == state["wrist_n"] == 4.
    assert "overload_n" not in state
    forces[:, :2, 0] = [[-.01, -limit], [0., 0.]]
    assert guard.update(forces, pose, [], .02, log) is None
    assert guard.frozen is not None
    guard.finish_dock(.02, log)
    assert guard.update(forces, pose, [], .08, log) is None
    assert guard.update(forces, pose, [], .14, log, closing=True) is None
    assert state["stop_s"] == .02
    assert guard.update(None, pose, [], .16, log) == "invalid_contact_sensor"


def test_planar_force_after_position_stop_is_diagnostic_only():
    from ambench_harness.tools.contact_guard import ContactGuard
    pose = np.r_[0., 0., 0., 1., 0., 0., 0.]
    guard = ContactGuard(planar_method="ggcnn")
    log = {}
    guard.finish_dock(0., log)
    forces = np.zeros((1, 4, 3))
    forces[0, 0, 0] = -12.
    assert guard.update(forces, pose, [], .04, log) is None
    assert guard.update(forces, pose, [], .12, log, closing=True) is None
    assert guard.frozen is None and log["dock_stop"] == "position"
    assert log["contact_guard"]["axial_n"] == 12.
    assert "stop_s" not in log["contact_guard"]


@pytest.mark.parametrize("method", ["ggcnn", "grconvnet_v2"])
def test_harness_contact_transition(method):
    from collections import deque
    from ambench_harness.policy import HarnessPolicy, Motion
    from ambench_harness.tools.contact_guard import ContactGuard
    from ambench_harness.tools.contracts import GraspStep
    from ambench_harness.tools.execution import ClosureGate

    hand = load_hand(True)
    actor = object.__new__(HarnessPolicy)
    actor.gripper = hand
    actor.gate, actor.guard = ClosureGate(), ContactGuard(planar_method=method)
    actor.finger_positions = np.array(hand.joint_stops)[:, 1]
    actor.stages, actor.index = [SimpleNamespace(tool="grasp")], 0
    actor.command = np.r_[0., 0., 0., 1., 0., 0., 0., 1.]
    goal = actor.command.copy()
    goal[0] += .04
    steps = deque([GraspStep(goal.copy(), .02, phase="dock"),
                   GraspStep(np.r_[goal[:7], -1.], .13, phase="close", hold_seconds=.38)])
    log = dict(selected_grasp=dict(ee_goal_local=goal.tolist()))
    actor.motion = Motion(method, steps, 0., 0., log, [])
    actor.closing, actor.failure, actor.dt = False, None, .02
    actor.force_samples = np.zeros((1, 4, 3))
    actor.force_samples[0, 0, 0] = -9.
    actor._begin_step()
    for tick in range(7):
        actor.tick = tick
        actor._execute(SimpleNamespace(pose=actor.command.copy(), jaw_width=.08))
        assert not actor.failure
        assert actor.command[0] == pytest.approx(0.)
        assert actor.command[-1] == (-1. if tick >= (5 if method == "ggcnn" else 1) else 1.)
        actor.force_samples.fill(0.)
