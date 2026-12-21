"""Paired first-grasp trials on the native AM-Bench LemonHarvesting scene."""

import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .adapters.ambench_ee_policy import FINETUNED, METHODS as AMBENCH_EE_METHODS, make_ambench_ee_policy, run_grasp
from .airvla_grasp import (
    HOLD_S, LEMON_VLA_PROMPT, MIN_DEPTH_PIXELS,
    SEGMENTATION, GraspTrial, instance_mask, matches_reset,
)
from .adapters.airvla_policy import _quat, _rotation
from .tools.contracts import GraspStep, Step

TASK = "LemonHarvesting"
TARGET = "/World/envs/env_0/lemon"
START_DISTANCE_M = .30
WITHDRAWAL_M = .14


def build_cases(spec):
    seeds = spec["seeds"]
    if (spec["task"] != TASK or not isinstance(seeds, list) or not seeds or any(type(seed) is not int or not 0 <= seed < 2**32
                                                for seed in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("LemonHarvesting trials require distinct non-negative 32-bit seeds")
    return [{"id": f"{TASK}--{seed}", "seed": seed, "target": TARGET} for seed in seeds]


class LemonTrial(GraspTrial):
    def record_reference(self, camera, view):
        from PIL import Image
        from .lab3_observation import to_numpy

        data = camera.data
        info = data.info[0] if isinstance(data.info, list) else data.info
        labels = info[SEGMENTATION]["idToLabels"]
        ids = to_numpy(data.output[SEGMENTATION])[0].squeeze()
        mask, sources = instance_mask(ids, labels, self.target)
        mask &= np.isfinite(view.depth) & (view.depth > 0)
        frame = self.output / "observation.npz"
        np.savez_compressed(frame, mask=mask, rgb=view.rgb, depth_m=view.depth,
                            intrinsics=view.intrinsic, position_m=view.origin,
                            optical_quat_wxyz=_quat(Rotation.from_matrix(view.optical_to_local)))
        Image.fromarray(view.rgb).save(self.output / "initial_rgb.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(self.output / "target_mask.png")
        self.diagnostics.update(target_pixels=int(mask.sum()), target_instance_ids=sources,
                                observation_sha256=hashlib.sha256(frame.read_bytes()).hexdigest())
        self.outcome = "reference_ready" if mask.sum() >= MIN_DEPTH_PIXELS else "insufficient_target_depth"

    def _score_lemon(self, t, target, measured, detached):
        self.max_withdrawal = max(self.max_withdrawal,
                                  self.initial["poses"][self.target][0] - float(target[0]))
        geometry = self.adapter.gripper
        relative = _rotation(measured.pose[3:7]).inv().apply(target - measured.pose[:3])
        held = (detached and geometry.closed_width + .002 < measured.jaw_width <
                geometry.open_width - .002 and np.linalg.norm(relative - geometry.tip_offset) < .10)
        if not held:
            self.hold_started = None
        else:
            if self.hold_started is None or np.linalg.norm(relative - self.held_offset) > .02:
                self.hold_started, self.held_offset = t, relative
            self.max_hold = max(self.max_hold, t - self.hold_started)
            if self.max_hold + 1e-9 >= HOLD_S:
                self.outcome, self.success = "grasp_success", True

    def report(self, reason):
        record = super().report(reason)
        if self.vla is not None and self.outcome is None:
            record["outcome"] = "withdrawn_not_held" if self.close_commanded else "no_close_before_timeout"
        return record

    def advance(self, t, measured, target, detached, policy_observation=None):
        from ambench_learn.policies.vlm_tools.skills import orientation_error

        if self.vla is not None:
            if self.close_commanded:
                self._score_lemon(t, target, measured, detached)
            if self.done:
                return self.command
            if policy_observation is not None:
                command = np.asarray(self.vla(policy_observation), dtype=float)
                if command[-1] < 0 and not self.close_commanded:
                    self.close_commanded = True
                    self.diagnostics["first_close_s"] = t
                    self.close_tool_x = float(measured.pose[0])
                if self.close_commanded:
                    if command[-1] >= 0:
                        self.outcome = "first_grasp_reopened"
                        return self.command
                    self.lifting |= float(command[0]) < self.close_tool_x - .02
                self.command = command
            return self.command
        if self.lifting:
            self._score_lemon(t, target, measured, detached)
        if self.done:
            return self.command
        step = self.steps[0]
        dock_ready = self._check_dock(step, t, measured.pose)
        if self.done or (not dock_ready and getattr(step, "phase", None) == "close"):
            return self.command
        step = self.steps[0]  # may have been latched at measured contact
        self.command = self._interpolate(step, t)
        if getattr(step, "phase", None) == "close" and not self.close_commanded:
            self.diagnostics["first_close_s"] = float(t)
            self._record_closure(measured.pose)
        self._observe_gripper_step(step, measured.jaw_width)
        reached = (dock_ready and t >= self.started_step + self.step_duration
                   and np.linalg.norm(measured.pose[:3] - step.goal[:3]) <= step.tolerance
                   and orientation_error(measured.pose[3:7], step.goal[3:7]) <= .20)
        if isinstance(step, GraspStep):
            reached = reached and step.aperture_reached(measured.jaw_width)
        reached, hold = self._arrival(step, t, reached)
        if reached:
            if self.at_goal_since is None:
                self.at_goal_since = t
            if t - self.at_goal_since + 1e-9 >= hold:
                self.steps.popleft()
                if not self.lifting:
                    self.completed += 1
                    if not self.steps:
                        goal = step.goal.copy()
                        goal[0] -= WITHDRAWAL_M
                        self.steps.append(Step(goal, .10, tolerance=.025, hold_seconds=1.))
                        self.lifting = True
                elif not self.steps:
                    self.outcome = "withdrawn_not_held" if detached else "not_detached"
                if self.steps:
                    self._start_step(t)
        else:
            self.at_goal_since = None
        if not self.done and t > self.deadline:
            if self.diagnostics.get("closure_block"):
                self.outcome = "closure_blocked_" + self.diagnostics["closure_block"]
                return self.command
            self.outcome = ("withdrawal_not_reached" if self.lifting else
                            "close_pose_not_reached" if self.close_commanded else "approach_not_reached")
        return self.command


def worker(request):
    from isaaclab.app import AppLauncher

    requests = request if isinstance(request, list) else [request]
    config = requests[0]["config"]
    cache = Path.home() / ".cache/ambench-harness/grasp-kit"
    cache.mkdir(parents=True, exist_ok=True)
    sys.argv[:] = [sys.argv[0], "--portable-root", str(cache)]
    app = AppLauncher(headless=True, enable_cameras=True, physics="physx", device=config["device"],
                      visualizer=["none"], visualizer_explicit=True, multi_gpu=False).app
    env = None
    try:
        for index, item in enumerate(requests):
            trial = LemonTrial(item)
            trial.max_withdrawal = 0.
            try:
                started = perf_counter()
                if env is None:
                    env = make_environment(trial, batched=isinstance(request, list))
                result = evaluate(trial, app, env, clear_previous=bool(index))
                result["wall_s"] = perf_counter() - started
            except Exception as error:
                traceback.print_exc()
                result = {"execution_reason": "runtime_failed", "error": f"{type(error).__name__}: {error}"}
            result_file = trial.output / "result.json"
            temporary = result_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, allow_nan=False) + "\n")
            temporary.replace(result_file)
            if "grasp_trial" not in result or trial.outcome == "reset_mismatch":
                break
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            app.close()
    return 0


def make_environment(trial, *, batched):
    import gymnasium as gym
    import ambench.tasks  # noqa: F401
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    from ambench_learn.eval.common import configure_env_cfg
    from .ambench_runtime import prepare_scene_config
    from .tools.backends import GRASP_POSE_BACKENDS

    options = trial.request["config"]
    config = {**options, "video_cameras": options["video_cameras"]
              if trial.request["video"] and trial.method != "capture" else []}
    env_id = f"{TASK}-Am-{config['env_profile']}-Direct-v0"
    seed = trial.case["seed"]
    cfg = configure_env_cfg(parse_env_cfg=parse_env_cfg, task=env_id, device=config["device"],
                            num_envs=1, seed=seed, episode_length_s=None, disturbance=False)
    prepare_scene_config(cfg, {"config": config, "output_dir": str(trial.output)})
    if trial.method == "capture":
        profile = cfg.robot_profile
        camera = profile.ee_camera
        cfg.robot_profile = profile.replace(ee_camera=camera.replace(
            data_types=[*camera.data_types, SEGMENTATION], colorize_instance_id_segmentation=False))
    if trial.guard and trial.method in GRASP_POSE_BACKENDS:
        from .tools.contact_guard import install
        install(cfg.scene, cfg.robot_profile.robot.asset, config["platform"], 1)
    if trial.method == "gpd_amg":
        from .tools.backends.gpd.reference import configure_hexa
        configure_hexa(cfg)
    os.chdir(trial.output)
    env = gym.make(env_id, cfg=cfg).unwrapped
    # Only paired planar trials with frozen inputs opt in. Training uses gradients.
    if batched and hasattr(env.controller, "control_only"):
        env.controller.control_only = True
    return env


def clear_attachment(env):
    """Separate fruit from the wall before PhysX recreates the breakable joint."""
    import torch
    from ambench.lab3_io import write_root_pose, write_root_velocity
    from ambench_learn.data.action_semantics import resolve_current_absolute_action
    from .lab3_observation import to_numpy

    if not env.sim.stage.RemovePrim("/World/envs/env_0/lemon_wall_fixed_joint"):
        raise RuntimeError("Could not remove prior lemon attachment")
    # Temporary staging pose between episodes only. The task samples the next
    # attachment in reset(). Teleporting without advancing physics is insufficient.
    pose = torch.tensor([[1.40, -.22, .90, 1., 0., 0., 0.]], device=env.device, dtype=torch.float32)
    write_root_pose(env.lemon_object, pose, env.all_env_ids)
    write_root_velocity(env.lemon_object, torch.zeros((1, 6), device=env.device), env.all_env_ids)
    action = torch.as_tensor(to_numpy(resolve_current_absolute_action(env)),
                             device=env.device, dtype=torch.float32).reshape(1, 8)
    for _ in range(2):
        env.step(action)


def evaluate(trial, app, env, *, clear_previous):
    import torch
    from ambench.lab3_io import asset_data
    from ambench_learn.data.action_semantics import resolve_current_absolute_action
    from ambench_learn.policies.vlm_tools.skills import GripperGeometry, motion_action, orientation_error
    from .tools.backends import GRASP_POSE_BACKENDS
    from .tools.contact_guard import forces
    from .tools.gripper import ambench_gripper
    from .lab3_observation import read_robot, read_views, to_numpy
    from .video import EpisodeVideo

    os.chdir(trial.output)
    cfg = env.cfg
    config = trial.request["config"]
    seed = trial.case["seed"]
    video = None
    tick = 0
    try:
        dt = float(env.dt)
        if trial.request["video"] and trial.method != "capture" and config["video_cameras"]:
            video = EpisodeVideo(trial.output / "videos",
                                 {name: env.scene.sensors[name] for name in config["video_cameras"]},
                                 round(1 / dt), async_encode=True)
        if clear_previous:
            clear_attachment(env)
        raw, _ = env.reset(seed=seed)
        started = perf_counter()
        limits = to_numpy(env.robot_io.compute_gripper_targets(
            torch.tensor([-1., 1.], device=env.device)))
        spec = cfg.robot_profile.robot
        geometry = (ambench_gripper(spec, limits) if trial.method in GRASP_POSE_BACKENDS else
                    GripperGeometry(np.asarray(spec.end_effector.tool_tip_offset_local), *limits.sum(axis=-1)))
        trial.adapter = SimpleNamespace(gripper=geometry)
        command = to_numpy(resolve_current_absolute_action(env)).reshape(8)
        settled = 0
        target = to_numpy(asset_data(env.lemon_object, "root_pos_w")[0]).copy()
        goal = np.r_[target - [START_DISTANCE_M, 0., 0.], [1., 0., 0., 0., 1.]]
        detached = False

        def step(action):
            nonlocal raw, tick, detached
            if not app.is_running() or app.is_exiting():
                raise RuntimeError("Isaac Sim stopped during grasp trial")
            raw, _, terminated, truncated, _ = env.step(
                torch.as_tensor(action, device=env.device, dtype=torch.float32).reshape(1, 8))
            tick += 1
            detached = bool(env._lemon_grasped_and_detached[0].item())
            if video is not None:
                video.capture(tick)
            return bool(terminated[0].item() or truncated[0].item())

        for _ in range(round(12. / dt)):
            command = motion_action(command, goal, .30 * dt, 1.5 * dt)
            if step(command):
                break
            measured = read_robot(env, raw, command[-1])
            if (np.linalg.norm(measured.pose[:3] - goal[:3]) <= .025
                    and orientation_error(measured.pose[3:7], goal[3:7]) <= .12
                    and measured.jaw_width >= geometry.open_width - .005):
                settled += 1
                if settled * dt >= .20:
                    break
            else:
                settled = 0

        ready = perf_counter()
        if detached:
            trial.outcome = "invalid_reference_already_detached"
        elif settled * dt < .20:
            trial.outcome = "startup_settling_failed"
        else:
            trial.command = command
            view = read_views(env, cameras=("wrist",)).get("wrist")
            if view is None:
                raise RuntimeError("No wrist RGB-D frame at the grasp start")
            state = raw["policy"][0]
            poses = {name: to_numpy(asset_data(obj, "root_state_w")[0])[:7].tolist()
                     for name, obj in env.scene.rigid_objects.items()}
            poses[trial.target] = poses.pop("lemon_object")
            poses.update(tool=measured.pose[:7].tolist(),
                         base=np.r_[to_numpy(state["base_pos"]), to_numpy(state["base_quat"])].tolist(),
                         camera=np.r_[view.origin, _quat(Rotation.from_matrix(view.optical_to_local))].tolist())
            trial.initial = {"poses": poses, "joints": to_numpy(state["arm_joint_pos"]).tolist(),
                             "gripper_m": measured.jaw_width}
            if trial.method == "capture":
                trial.record_reference(env.ee_camera, view)
            else:
                first_rgb = None
                reference = json.loads((trial.reference / "grasp.json").read_text())
                if not matches_reset(reference["initial_state"], trial.initial):
                    trial.outcome = "reset_mismatch"
                elif trial.method in AMBENCH_EE_METHODS:
                    frame = trial.reference / "observation.npz"
                    checksum = hashlib.sha256(frame.read_bytes()).hexdigest()
                    if checksum != reference["diagnostics"]["observation_sha256"]:
                        raise ValueError("Reference observation checksum mismatch")
                    with np.load(frame, allow_pickle=False) as saved:
                        first_rgb = saved["rgb"]
                    fine_tuned = trial.method == FINETUNED
                    checkpoint = trial.request["finetuned_checkpoint_id"] if fine_tuned else "pi05_base"
                    trial.vla, metadata = make_ambench_ee_policy(
                        trial.request["policy_url"], LEMON_VLA_PROMPT, trial.output,
                        checkpoint=checkpoint, fine_tuned=fine_tuned)
                    trial.diagnostics.update(metadata, first_observation_sha256=checksum)
                else:
                    trial._plan({"gripper_finger_m": measured.jaw_width / 2}, measured.pose, reference)
                if not trial.done and trial.vla is None:
                    trial._start_step(0.)
                    if trial.method == "gpd_amg":
                        env.controller.posture = trial.posture
                if not trial.done and trial.method in AMBENCH_EE_METHODS:
                    def read_state():
                        measured = read_robot(env, raw, trial.command[-1])
                        fruit = to_numpy(asset_data(env.lemon_object, "root_pos_w")[0])
                        return measured, fruit

                    run_grasp(trial, env, dt, lambda: raw, read_state, step, lambda: detached, first_rgb)
                else:
                    for index in range(round(trial.request["duration"] / dt)):
                        if trial.done:
                            break
                        measured = read_robot(env, raw, trial.command[-1])
                        fruit = to_numpy(asset_data(env.lemon_object, "root_pos_w")[0])
                        trial.finger_positions = to_numpy(asset_data(env.robot, "joint_pos")[0])[env.robot_io.gripper_joint_ids].copy()
                        if trial.guard:
                            trial.force_samples = forces(env.scene)
                        action = trial.advance(index * dt, measured, fruit, detached)
                        if not trial.done and step(action):
                            break

        videos = {name: str(Path(path).relative_to(trial.output))
                  for name, path in video.finish().items()} if video is not None and tick >= 2 else {}
        record = trial.report("grasp_time_limit")
        record.pop("max_lift_m")
        record.update(max_withdrawal_m=trial.max_withdrawal, official_grasp_and_detach=detached,
                      withdrawal_commanded=record.pop("lift_commanded"))
        return {"grasp_trial": record, "simulation_seconds": tick * dt,
                "batch_timing": {"reused_physics": clear_previous, "approach_s": ready - started,
                                 "mpc_control_only": getattr(env.controller, "control_only", False),
                                 "execution_s": perf_counter() - ready},
                "video_timing": video.metrics() if video is not None else {},
                "video": videos.get("base_camera"), "videos": videos}
    finally:
        if video is not None:
            video.close()
        trial.close()
