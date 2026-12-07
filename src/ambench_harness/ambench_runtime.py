"""Single-environment scene setup shared by Harness and native AM-Bench policies."""

from pathlib import Path

from .observations import CAMERA_FIELDS


def single_env_path(path):
    return path.replace("/World/envs/env_.*/", "/World/envs/env_0/")


def parse_task_config(parse_env_cfg, request, task, *, device, num_envs):
    if request["config"]["platform"] != "amg":
        return parse_env_cfg(task, device=device, num_envs=num_envs)
    from amg.benchmark.ambench_adapter import environment_config, register_suite

    register_suite()
    cfg = environment_config(request["task"], device=device)
    cfg.scene.num_envs = num_envs
    return cfg


def prepare_scene_config(cfg, request):
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sensors import SensorBaseCfg

    from .assets import use_cached_assets

    config = request["config"]
    profile = cfg.robot_profile
    asset = profile.robot.asset
    robot = profile.robot.replace(asset=asset.replace(prim_path=single_env_path(asset.prim_path)))
    effects = config.get("environment", {})
    if "aerodynamic_effects" in effects:
        cfg.enable_aerodynamic_effects = effects["aerodynamic_effects"]
    if "actuator_saturation" in effects:
        cfg.enable_saturation = effects["actuator_saturation"]
    if "wind_force_world_n" in effects:
        wind = tuple(effects["wind_force_world_n"])
        multirotor = robot.multirotor
        if multirotor is None or multirotor.aerodynamics is None:
            raise ValueError("The selected platform does not model wind")
        robot = robot.replace(multirotor=multirotor.replace(
            aerodynamics=multirotor.aerodynamics.replace(wind_force_w=wind),
        ))
        cfg.enable_wind_effect = any(wind)
    observations = config.get("observations")
    if observations is not None and observations["cameras"] is not None:
        for name, field in CAMERA_FIELDS.items():
            camera = getattr(profile, field)
            for_policy = name in observations["cameras"]
            if for_policy and camera is None:
                raise ValueError(f"The selected AM-Bench environment has no {name} camera")
            if (name == "wrist" and for_policy and config.get("observation_profile") == "wrist_rgb"
                    and (camera.width, camera.height) != (384, 384)):
                raise ValueError("The Table II preset requires the native 384×384 wrist camera")
            if for_policy or field in config.get("video_cameras", []):
                if camera is None:
                    raise ValueError(f"The selected AM-Bench environment has no recording camera {field}")
                data_types = ["rgb"]
                if for_policy and observations["depth_source"] == "sensor":
                    data_types.append("distance_to_image_plane")
                camera = camera.replace(data_types=data_types, update_latest_camera_pose=True)
            else:
                camera = None
            profile = profile.replace(**{field: camera})
    cfg.robot_profile = profile.replace(robot=robot)
    for value in vars(cfg).values():
        entries = value if isinstance(value, (list, tuple)) else (value,)
        for entry in entries:
            if isinstance(entry, (AssetBaseCfg, SensorBaseCfg)):
                entry.prim_path = single_env_path(entry.prim_path)

    cache = request["config"].get("asset_cache")
    if cache:
        output = Path(request["output_dir"]) / "asset_wrappers"
        remaps = use_cached_assets(cfg, Path(cache), output)
        print(f"Cached asset paths resolved: {len(remaps)}", flush=True)
        return remaps
    return []


def environment_record(cfg):
    """Record the resolved environment shared by both policy runners."""
    profile = cfg.robot_profile
    aero = getattr(profile.robot.multirotor, "aerodynamics", None)
    return {
        "robot": profile.robot.robot_id,
        "controller": profile.control.controller.class_type.__name__,
        "action_mode": str(profile.control.action_mode),
        "physics_step_s": cfg.sim.dt,
        "decimation": cfg.decimation,
        "episode_length_s": cfg.episode_length_s,
        "seed": cfg.seed,
        "enable_saturation": bool(cfg.enable_saturation),
        "enable_aerodynamic_effects": bool(cfg.enable_aerodynamic_effects),
        "enable_wind_effect": bool(cfg.enable_wind_effect),
        "enable_action_noise": bool(cfg.enable_action_noise),
        "enable_observation_noise": bool(cfg.enable_observation_noise),
        "wind_force_w": list(aero.wind_force_w) if aero else None,
        "sensors": {
            key: {"width": camera.width, "height": camera.height, "data_types": list(camera.data_types)}
            for key, camera in (("base_camera", profile.base_camera), ("ee_camera", profile.ee_camera))
            if camera is not None
        },
    }
