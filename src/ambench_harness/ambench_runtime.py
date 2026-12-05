"""Single-environment scene setup shared by Harness and native AM-Bench policies."""

from pathlib import Path


def single_env_path(path):
    return path.replace("/World/envs/env_.*/", "/World/envs/env_0/")


def parse_task_config(parse_env_cfg, request, task, *, device, num_envs):
    if request["config"]["robot"] != "amg":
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

    profile = cfg.robot_profile
    asset = profile.robot.asset
    robot = profile.robot.replace(asset=asset.replace(prim_path=single_env_path(asset.prim_path)))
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
