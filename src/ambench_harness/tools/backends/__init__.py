"""Optional implementations backed by published robotics and perception methods."""

from importlib import import_module


BACKENDS = {
    "grounding_dino": ("detection", "perception"),
    "sam2": ("segmentation", "perception"),
    "geometry": ("grasp_pose", "grasp_geometry"),
    "gpd": ("grasp_pose", "gpd"),
    "gpd_amg": ("grasp_pose", "gpd"),
    "ggcnn": ("grasp_pose", "ggcnn"),
    "grconvnet_v2": ("grasp_pose", "grconvnet_v2"),
    "graspgen": ("grasp_pose", "graspgen"),
    "graspmolmo": ("grasp_pose", "m2t2_graspmolmo"),
}
GRASP_POSE_BACKENDS = tuple(name for name, (tool, _) in BACKENDS.items() if tool == "grasp_pose")
# CLI parsing must not import the scientific stack or initialize a simulator.
DEFAULT_GEOMETRY_PROFILE = "observed"
GEOMETRY_PROFILES = (DEFAULT_GEOMETRY_PROFILE, "legacy", "rim", "rim-nearest")


def geometry_profile(options):
    """One profile per run. Object- or task-specific overrides are never accepted."""
    if options.keys() - {"profile", "insertion_ranking"}:
        raise ValueError("Geometry Search accepts only profile and insertion_ranking")
    if options.get("insertion_ranking", "deepest") != "deepest":
        raise ValueError("Only insertion_ranking=deepest is supported")
    profile = options.get("profile", DEFAULT_GEOMETRY_PROFILE)
    if profile not in GEOMETRY_PROFILES:
        raise ValueError("Unknown Geometry Search profile")
    return profile


def register_backends(registry, configured, methods, device, seed):
    for name, (tool, module_name) in BACKENDS.items():
        if methods.get(tool) != name or (module_name != "grasp_geometry" and name not in configured):
            continue
        module = import_module(f".{module_name}", __name__)
        module.register(registry, name, configured.get(name, {}), device, seed)
