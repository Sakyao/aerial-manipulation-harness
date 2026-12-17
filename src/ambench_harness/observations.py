"""Resolve policy input and resource contracts before starting a simulator."""

from pathlib import Path
import os

from .baselines import AIRVLA_HYBRID_ACTIONS

CAMERAS = ("wrist", "front")
DEPTH_SOURCES = ("none", "sensor", "estimated")
AIR_VLA_ORIGINAL_CAMERAS = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
CAMERA_FIELDS = {"wrist": "ee_camera", "front": "base_camera"}

METHOD_INPUTS = {
    "coverage": ["wrist_camera_calibration", "end_effector_pose"],
    "vlm_viewpoint": ["wrist_rgb", "wrist_camera_calibration", "end_effector_pose", "target_text", "vlm"],
    "grounding_dino": ["rgb", "target_text"],
    "sam2": ["rgb", "box_prompt"],
    "gpd": ["metric_point_cloud", "target_region", "parallel_jaw_geometry", "robot_state"],
    "gpd_amg": ["metric_point_cloud", "target_region", "parallel_jaw_geometry", "robot_state"],
    "ggcnn": ["metric_depth", "camera_intrinsics", "target_region", "parallel_jaw_geometry"],
    "geometry": ["metric_depth", "camera_intrinsics", "target_region", "parallel_jaw_geometry"],
    "grconvnet_v2": ["rgb", "metric_depth", "camera_intrinsics", "target_region", "parallel_jaw_geometry"],
    "graspgen": ["metric_point_cloud", "target_mask", "parallel_jaw_geometry"],
    "graspmolmo": ["rgb", "metric_depth", "camera_intrinsics", "camera_extrinsics",
                   "task_instruction", "parallel_jaw_geometry"],
    "native": ["robot_state", "task_geometry"],
    "none": [],
}
ARTIFACT_FIELDS = ("model", "checkpoint", "executable", "config")


def resolve_observations(config, root, *, cameras=None, depth_source=None, depth_model=None):
    policy = config["policy"]
    wrist_only = config.get("observation_profile") == "wrist_rgb"
    wrist_required = policy == "openpi"
    wrist_cap = config["platform"] == "ee_only"
    supplied = config.get("observations", {})
    if not isinstance(supplied, dict) or set(supplied) - {"cameras", "depth_source"}:
        raise ValueError("observations accepts only cameras and depth_source")
    hybrid = config.get("policy_options", {}).get("action_semantics") == AIRVLA_HYBRID_ACTIONS
    if policy == "airvla_vla" or hybrid:
        if supplied or cameras is not None or depth_source is not None:
            if hybrid:
                raise ValueError("AIR-VLA hybrid actions require the original four RGB camera inputs")
            raise ValueError("AIR-VLA's original 12D evaluator uses its original observation contract")
        config["observations"] = {"cameras": list(AIR_VLA_ORIGINAL_CAMERAS), "depth_source": "none"}
        return
    if policy in ("act", "diffusion_policy"):
        if cameras is not None or "cameras" in supplied:
            raise ValueError(f"{policy} loads its camera requirements from the checkpoint")
        if (depth_source if depth_source is not None else supplied.get("depth_source", "none")) != "none":
            raise ValueError(f"{policy} currently accepts RGB and state; its adapter has no depth field")
        config["observations"] = {"cameras": None, "depth_source": "none"}
        return
    selected = cameras if cameras is not None else supplied.get(
        "cameras", ["wrist"] if wrist_only or wrist_cap else list(CAMERAS)
    )
    if not isinstance(selected, list) or not selected or any(name not in CAMERAS for name in selected):
        raise ValueError("Select at least one policy camera from wrist and front")
    if len(set(selected)) != len(selected):
        raise ValueError("Policy camera names must be unique")
    if wrist_cap and selected != ["wrist"]:
        raise ValueError(f"{policy} on {config['platform']} supports only the wrist camera")
    if wrist_required and "wrist" not in selected:
        raise ValueError(f"{policy} requires the wrist camera")
    if policy == "harness" and config.get("methods", {}).get("search", "none") != "none" and "wrist" not in selected:
        raise ValueError("Active search requires the wrist camera")
    default_depth = ("estimated" if wrist_only else "sensor") if policy == "harness" else "none"
    source = depth_source if depth_source is not None else supplied.get("depth_source", default_depth)
    if source not in DEPTH_SOURCES:
        raise ValueError("depth_source must be none, sensor or estimated")
    if policy != "harness" and source != "none":
        raise ValueError(f"{policy} currently accepts RGB and state; its adapter has no depth field")
    if policy == "harness" and source == "none":
        raise ValueError("Current Harness geometry tools need metric depth: choose sensor or estimated")
    model = depth_model or config.get("depth_model") or os.environ.get("HARNESS_METRIC_DEPTH_MODEL")
    if model and source == "estimated":
        config["depth_model"] = str((root / Path(model).expanduser()).resolve())
    else:
        config.pop("depth_model", None)
    config["observations"] = {"cameras": selected, "depth_source": source}


def observation_resources(config):
    observation = config["observations"]
    policy = config["policy"]
    resources = {
        "policy": policy,
        "rgb_cameras": observation["cameras"],
        "depth_source": observation["depth_source"],
        "renderer_depth_for_policy": observation["depth_source"] == "sensor",
        "uses_camera_calibration": policy == "harness",
        "metric_depth_checkpoint": config.get("depth_model"),
        "video_cameras": config["video_cameras"],
    }
    if observation["cameras"] is None:
        resources["camera_selection"] = "checkpoint"
    if config["benchmark"] == "air-vla" and policy != "airvla_vla":
        hybrid = config.get("policy_options", {}).get("action_semantics") == AIRVLA_HYBRID_ACTIONS
        resources["renderer_cameras"] = list(AIR_VLA_ORIGINAL_CAMERAS if hybrid else CAMERAS)
        resources["renderer_produces_depth"] = not hybrid
    if policy != "harness":
        options = config["policy_options"]
        resources["policy_artifacts"] = {key: options[key] for key in ("checkpoint", "id", "url") if key in options}
        if options.get("action_semantics"):
            resources["policy_action_semantics"] = options["action_semantics"]
        return resources

    resources["vlm_model"] = config["vlm"].get("model")
    resources["plugins"] = config["plugins"]
    resources["tools"] = {}
    builtin_motion = dict.fromkeys(("contact", "push_along", "extract", "place", "retreat"), "native")
    declarations = config.get("method_resources", {})
    for stage, name in (builtin_motion | config["methods"]).items():
        backend = config["backends"].get(name, {})
        declared = declarations.get(name, {})
        artifacts = {field: backend[field] for field in ARTIFACT_FIELDS if field in backend}
        resources["tools"][stage] = {
            "method": name,
            "inputs": declared.get("inputs", METHOD_INPUTS.get(name)),
            "artifacts": artifacts | declared.get("artifacts", {}),
        }
    return resources
