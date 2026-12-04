"""Run one complete rollout in a registered AM-Bench environment."""

import argparse
import importlib
import json
import os
import traceback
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


def _single_env_path(path):
    return path.replace("/World/envs/env_.*/", "/World/envs/env_0/")


def evaluate(request, args, app, client, started):
    import gymnasium as gym
    import numpy as np
    import torch
    import ambench.tasks  # noqa: F401
    import isaaclab_tasks  # noqa: F401
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sensors import SensorBaseCfg
    from isaaclab_tasks.utils import parse_env_cfg

    from ambench.evaluation import SuccessCriteriaTracker
    from ambench_learn.data.action_semantics import (
        EE_ABSOLUTE, resolve_current_absolute_action, resolve_eval_action_semantics,
    )
    from ambench_learn.eval.common import (
        configure_env_cfg, make_scene_camera_cfg, validate_video_camera_names,
    )
    from ambench_learn.eval.run import EvalRun
    from ambench_learn.policies.vlm_tools.skills import GripperGeometry
    from .lab3_observation import read_robot, read_views

    from .assets import use_cached_assets
    from .policy import HarnessPolicy
    from .tools import make_builtin_registry

    env_id = request["env_id"]
    config = request["config"]
    cameras = config.get("video_cameras", [])
    output = Path(request["output_dir"])
    if config["robot"] == "amg":
        from amg.benchmark.ambench_adapter import environment_config, register_suite

        register_suite()

        def parse_profile(_env_id, *, device, num_envs):
            cfg = environment_config(request["task"], device=device)
            cfg.scene.num_envs = num_envs
            return cfg
    else:
        parse_profile = parse_env_cfg
    cfg = configure_env_cfg(
        parse_env_cfg=parse_profile,
        task=env_id, device=args.device, num_envs=1, seed=request["seed"],
        episode_length_s=None, disturbance=config.get("disturbance", False),
        scene_camera_cfg=make_scene_camera_cfg() if "scene_camera" in cameras else None,
    )
    semantics = resolve_eval_action_semantics(cfg)
    if semantics != EE_ABSOLUTE:
        raise ValueError("The worker requires an AM-Bench absolute EE action profile")
    profile = cfg.robot_profile
    sensors = {
        key: sensor.replace(data_types=["rgb", "distance_to_image_plane"], update_latest_camera_pose=True)
        for key, sensor in (("base_camera", profile.base_camera), ("ee_camera", profile.ee_camera))
        if sensor is not None
    }
    if not sensors:
        raise ValueError("The environment must provide a registered robot camera")
    # In Lab 3 the env regex can also match descendants of a spawned USD.
    # Each worker owns exactly one environment.
    asset = profile.robot.asset
    robot = profile.robot.replace(asset=asset.replace(prim_path=_single_env_path(asset.prim_path)))
    cfg.robot_profile = profile.replace(robot=robot, **sensors)
    for value in vars(cfg).values():
        entries = value if isinstance(value, (list, tuple)) else (value,)
        for entry in entries:
            if isinstance(entry, (AssetBaseCfg, SensorBaseCfg)):
                entry.prim_path = _single_env_path(entry.prim_path)
    remaps = []
    if config.get("asset_cache"):
        remaps = use_cached_assets(cfg, Path(config["asset_cache"]), output / "asset_wrappers")
        print(f"Cached asset paths resolved: {len(remaps)}", flush=True)

    from .backends import register_backends

    registry = make_builtin_registry()
    backends = {name: dict(options) for name, options in config.get("backends", {}).items()}
    if backends.get("gpd", {}).get("trace"):
        backends["gpd"]["_trace_dir"] = str(output / "grasp_trace")
    register_backends(registry, backends, config["methods"], config["device"], request["seed"])
    for plugin in config.get("plugins", []):
        module, function = plugin.split(":", 1)
        getattr(importlib.import_module(module), function)(registry)

    backends = registry.backends()
    for tool, backend in config.get("methods", {}).items():
        if tool == "segment" and backend == "none":
            continue
        if tool not in backends or backend not in backends[tool]:
            raise ValueError(f"Unknown tool implementation {tool}={backend}; registered backends: {backends}")

    base = gym.make(env_id, cfg=cfg).unwrapped
    env = base
    video = None
    try:
        sim_dt = float(base.dt)
        hz = round(1.0 / sim_dt)
        stride, remainder = divmod(hz, config.get("policy_hz", 20))
        if remainder or not stride:
            raise ValueError(f"The policy rate must divide the simulation step rate ({hz} Hz)")
        actual = {
            "robot": profile.robot.robot_id,
            "controller": profile.control.controller.class_type.__name__,
            "physics_step_s": sim_dt,
            "episode_steps": int(base.max_episode_length),
            "policy_stride": stride,
            "asset_cache_remaps": remaps,
            "sensors": {key: list(cfg_temp.data_types) for key, cfg_temp in sensors.items()},
            "enable_saturation": bool(cfg.enable_saturation),
            "enable_aerodynamic_effects": bool(cfg.enable_aerodynamic_effects),
            "enable_wind_effect": bool(cfg.enable_wind_effect),
        }
        aerodynamics = getattr(profile.robot.multirotor, "aerodynamics", None)
        actual["wind_force_w"] = list(aerodynamics.wind_force_w) if aerodynamics else None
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
        widths = base.robot_io.compute_gripper_targets(
            torch.tensor([-1.0, 1.0], device=base.device, dtype=torch.float32)
        ).sum(dim=-1)
        geometry = GripperGeometry(
            np.asarray(profile.robot.end_effector.tool_tip_offset_local, dtype=float),
            float(widths[0]), float(widths[1]),
        )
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
        jaw = float(initial[-1])
        status, reason, steps = "timeout", "time_limit", 0
        for tick in range(int(base.max_episode_length)):
            if not app.is_running() or app.is_exiting():
                status, reason = "infra_error", "app_stopped"
                break
            if tick % stride == 0 and not (policy.failure or policy.finished):
                target = policy.action(read_robot(base, raw, jaw), read_views(base))
                if target.shape != (8,) or not np.isfinite(target).all():
                    policy.failure = "invalid_action"
                else:
                    action = torch.as_tensor(target, dtype=torch.float32, device=base.device).reshape(1, 8)
                    jaw = float(target[-1])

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
