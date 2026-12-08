"""Optional implementations backed by published robotics and perception methods."""

from importlib import import_module


MODULES = {"grounding_dino": "perception", "sam2": "perception", "gpd": "grasp", "ggcnn": "depth_grasp", "geometry": "depth_grasp"}
TOOLS = {"grounding_dino": "detection", "sam2": "segmentation", "gpd": "grasp_pose", "ggcnn": "grasp_pose", "geometry": "grasp_pose"}


def register_backends(registry, configured, methods, device, seed):
    for name, tool in TOOLS.items():
        if methods.get(tool) != name or (name != "geometry" and name not in configured):
            continue
        module = import_module(f".{MODULES[name]}", __name__)
        module.register(registry, name, configured.get(name, {}), device, seed)
