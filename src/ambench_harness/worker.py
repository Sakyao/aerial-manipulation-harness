"""Run one complete rollout in a registered AM-Bench environment."""

import argparse
import json
import os
import traceback
from collections import deque
from pathlib import Path
from time import monotonic


def main():
    from isaaclab.app import AppLauncher

    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    config = request["config"]

    from .vlm import VlmClient

    model = config["vlm"]
    key_env = model.get("api_key_env")
    client = VlmClient(
        model["url"], backend=model["backend"], model=model.get("model"),
        timeout_s=model.get("timeout_s", 30), api_key=os.getenv(key_env) if key_env else None,
    )
    if not client.health()["ready"]:
        raise RuntimeError("VLM service is not ready")
    app = AppLauncher(
        args, headless=True, enable_cameras=True, physics="physx",
        visualizer=["none"], visualizer_explicit=True, multi_gpu=False,
    ).app
    try:
        try:
            record = evaluate(request, args, app, client, started)
        except Exception as error:
            traceback.print_exc()
            record = {
                **{key: request[key] for key in ("task", "env_id", "seed")},
                "status": "infra_error", "success": False, "official_subtasks": {}, "events": [],
                "error": f"{type(error).__name__}: {error}",
            }
        result_path = Path(request["result_path"])
        temporary = result_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(result_path)
    finally:
        app.close()


def evaluate(request, args, app, client, started):
    import gymnasium as gym
    import numpy as np
    import torch
    import ambench.tasks  # noqa: F401
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    from ambench.evaluation import SuccessCriteriaTracker
    from ambench_learn.data.action_semantics import (
        EE_ABSOLUTE, canonicalize_absolute_action_quaternion_sign,
        resolve_current_absolute_action, resolve_eval_action_semantics,
    )
    from ambench_learn.data.action_resampling import interpolate_absolute_action_for_execution
    from ambench_learn.eval.common import (
        configure_env_cfg, make_scene_camera_cfg, validate_video_camera_names,
    )
    from ambench_learn.eval.run import EvalRun
    from ambench_learn.policies.vlm_tools.skills import GripperGeometry
    from .lab3_observation import read_robot, read_views

    from .ambench_runtime import environment_record, parse_task_config, prepare_scene_config
    from .policy import HarnessPolicy
    from .tools import make_episode_registry
    from .tools.gripper import CALIBRATED_METHODS, ambench_gripper

    env_id = request["env_id"]
    config = request["config"]
    cameras = config.get("video_cameras", [])
    output = Path(request["output_dir"])
    def parse_profile(task, *, device, num_envs):
        return parse_task_config(parse_env_cfg, request, task, device=device, num_envs=num_envs)

    cfg = configure_env_cfg(
        parse_env_cfg=parse_profile,
        task=env_id, device=args.device, num_envs=1, seed=request["seed"],
        episode_length_s=config.get("episode_length_s"), disturbance=config.get("disturbance", False),
        scene_camera_cfg=make_scene_camera_cfg() if "scene_camera" in cameras else None,
    )
    semantics = resolve_eval_action_semantics(cfg)
    if semantics != EE_ABSOLUTE:
        raise ValueError("The worker requires an AM-Bench absolute EE action profile")
    metric_depth = None
    observations = config["observations"]
    if observations["depth_source"] == "estimated":
        from .tools.backends.metric_depth import MetricDepth

        metric_depth = MetricDepth(config["depth_model"], config["device"])
    remaps = prepare_scene_config(cfg, request)
    use_posture = config.get("methods", {}).get("grasp_pose") == "gpd_amg"
    if use_posture:
        from .tools.backends.gpd.reference import configure_hexa
        configure_hexa(cfg)
    profile = cfg.robot_profile

    registry = make_episode_registry(config, output, request["seed"])

    execution = config.get("grasp_execution", {})
    guarded = execution.get("approach") == "force_guarded"
    if guarded:
        from .tools.contact_guard import install, forces
        install(cfg.scene, profile.robot.asset, config["platform"], round(1 / (cfg.sim.dt * config.get("policy_hz", 20))))
    base = gym.make(env_id, cfg=cfg).unwrapped
    env = base
    video = None
    try:
        sim_dt = float(base.dt)
        hz = round(1.0 / sim_dt)
        stride, remainder = divmod(hz, config.get("policy_hz", 20))
        if remainder or not stride:
            raise ValueError(f"The policy rate must divide the simulation step rate ({hz} Hz)")
        actual = environment_record(cfg)
        actual.update(policy_stride=stride, episode_steps=int(base.max_episode_length), asset_cache_remaps=remaps)
        run = EvalRun(
            output_dir=output, policy="VLM-Harness", task=env_id,
            policy_source=config["vlm"].get("model") or config["vlm"]["backend"],
            requested_rollouts=1, num_envs=1, action_semantics=semantics,
            metadata={"Prompt": request["prompt"], "Seed": request["seed"], "Environment": actual,
                      "Methods": config.get("methods", {})},
        )
        if cameras:
            from .video import EpisodeVideo

            selected = validate_video_camera_names(base, cameras)
            video = EpisodeVideo(output / "videos", {name: base.scene.sensors[name] for name in selected}, hz)
        run.print_startup()
        raw, _ = env.reset(seed=request["seed"])
        if video is not None:
            video.capture(0)
        initial = resolve_current_absolute_action(base).detach().cpu().numpy()
        limits = base.robot_io.compute_gripper_targets(
            torch.tensor([-1.0, 1.0], device=base.device, dtype=torch.float32)
        ).detach().cpu().numpy()
        geometry = (ambench_gripper(profile.robot, limits)
                    if (config.get("methods", {}).get("grasp_pose") in CALIBRATED_METHODS or
                        (config["platform"] == "fa_hexa" and config.get("methods", {}).get("grasp_pose")
                         in {"gpd", "gpd_amg", "grconvnet_v2", "graspgen", "graspmolmo"})) else
                    GripperGeometry(np.asarray(profile.robot.end_effector.tool_tip_offset_local), *limits.sum(axis=-1)))
        episode_start = monotonic()
        perception_trace = None
        if config.get("perception_trace"):
            from .perception_trace import PerceptionTrace

            perception_trace = PerceptionTrace(output / "perception")
        policy = HarnessPolicy(
            client, registry, config.get("methods", {}), request["prompt"],
            geometry, initial, stride * sim_dt, episode_start,
            perception_trace=perception_trace,
        )
        criterion = SuccessCriteriaTracker(env_index=0)
        run.start_rollout(rollout_idx=0, batch_env_index=0)
        action = torch.as_tensor(initial, dtype=torch.float32, device=base.device).reshape(1, 8)
        action_queue = deque()
        previous_target = action[0]
        interpolate = config.get("observation_profile") == "wrist_rgb" and stride > 1
        jaw = float(initial[-1])
        status, reason, steps = "timeout", "time_limit", 0
        for tick in range(int(base.max_episode_length)):
            if not app.is_running() or app.is_exiting():
                status, reason = "infra_error", "app_stopped"
                break
            if tick % stride == 0 and not (policy.failure or policy.finished):
                if guarded or execution.get("closure_check") == "measured_contact_region":
                    from ambench.lab3_io import asset_data
                    from .lab3_observation import to_numpy
                    policy.finger_positions = to_numpy(asset_data(base.robot, "joint_pos")[0])[base.robot_io.gripper_joint_ids].copy()
                    if guarded:
                        policy.force_samples = forces(base.scene)
                if config.get("methods", {}).get("grasp_pose") in ("gpd", "gpd_amg"):
                    from .lab3_observation import to_numpy
                    state = raw["policy"][0]
                    policy.robot_state = (np.r_[to_numpy(state["base_pos"]), to_numpy(state["base_quat"])],
                                          to_numpy(state["arm_joint_pos"]).copy())
                target = policy.action(
                    read_robot(base, raw, jaw),
                    lambda: read_views(base, cameras=observations["cameras"], metric_depth=metric_depth),
                )
                if target.shape != (8,) or not np.isfinite(target).all():
                    policy.failure = "invalid_action"
                else:
                    next_action = torch.as_tensor(target, dtype=torch.float32, device=base.device)
                    if guarded and policy.guard and (policy.guard.frozen is not None or policy.failure):
                        action_queue.clear()
                        previous_target = next_action
                        action = next_action.reshape(1, 8)
                    elif interpolate:
                        next_action = canonicalize_absolute_action_quaternion_sign(
                            next_action, base, env_index=0, reference_action=previous_target,
                        )
                        action_queue.extend(interpolate_absolute_action_for_execution(
                            previous_target, next_action, stride,
                        ))
                        previous_target = next_action
                    else:
                        action = next_action.reshape(1, 8)
                    jaw = float(target[-1])
            if action_queue:
                action = action_queue.popleft().reshape(1, 8)

            if use_posture:
                base.controller.posture = policy.posture
            raw, reward, terminated, truncated, info = env.step(action)
            steps = tick + 1
            if video is not None:
                video.capture(steps)
            criterion.update(info)
            if run.tracking_enabled:
                run.record_timestep(
                    env=env, raw_obs=raw, rollout_idx=0, timestep=steps, env_index=0, batch_env_index=0
                )
            if steps % hz == 0:
                print(f"sim={steps * sim_dt:.1f}s skill={policy.skill} stage={policy.index} "
                      f"failure={policy.failure}", flush=True)
            if bool(terminated[0].item()):
                status, reason = "success", "success"
                break
            if bool(truncated[0].item()):
                break

        if status == "timeout" and policy.failure:
            status, reason = "policy_failed", policy.failure
        wall_seconds = monotonic() - episode_start
        policy.close("official_episode_succeeded" if status == "success" else "episode_ended")
        native_progress = criterion.to_record()
        record = run.finish_rollout(
            0, batch_env_index=0, success=status == "success", executed_steps=steps,
            subtask_completion=criterion.completion_fraction, termination_reason=reason,
            extra=native_progress,
        )
        run.print_rollout_finished(record, total=1)
        videos = video.finish() if video is not None else {}
        run.finish(eval_wall_time_s=wall_seconds, video_folder=video.directory if video is not None else None,
                   status="failed" if status == "infra_error" else "completed")

        return {
            "task": request["task"], "env_id": env_id, "seed": request["seed"],
            "status": status, "success": status == "success", "reason": reason,
            "official_subtasks": native_progress["criteria"],
            "official_progress": native_progress,
            "subtask_completion": criterion.completion_fraction,
            "success_protocol": "ambench_native",
            "sim_seconds": steps * sim_dt, "wall_seconds": wall_seconds,
            "startup_seconds": episode_start - started,
            "events": policy.events, "skill": policy.skill, "environment": actual,
            "native_dir": str(output), "videos": videos,
        }
    finally:
        try:
            if video is not None:
                video.close()
        finally:
            env.close()


if __name__ == "__main__":
    main()
