"""Optional implementations backed by published robotics and perception methods."""

from importlib import import_module


BACKENDS = {
    "grounding_dino": ("detection", "perception"),
    "sam2": ("segmentation", "perception"),
    "geometry": ("grasp_pose", "grasp_geometry"),
    "geometry_depth_difference": ("grasp_pose", "grasp_geometry"),
    "gpd": ("grasp_pose", "gpd"),
    "gpd_amg": ("grasp_pose", "gpd"),
    "ggcnn": ("grasp_pose", "ggcnn"),
    "grconvnet_v2": ("grasp_pose", "grconvnet_v2"),
    "graspgen": ("grasp_pose", "graspgen"),
    "graspmolmo": ("grasp_pose", "m2t2_graspmolmo"),
}
GRASP_POSE_BACKENDS = tuple(name for name, (tool, _) in BACKENDS.items() if tool == "grasp_pose")


def register_backends(registry, configured, methods, device, seed):
    for name, (tool, module_name) in BACKENDS.items():
        if methods.get(tool) != name or (module_name != "grasp_geometry" and name not in configured):
            continue
        module = import_module(f".{module_name}", __name__)
        module.register(registry, name, configured.get(name, {}), device, seed)
