"""Optional implementations backed by published robotics and perception methods."""

from importlib import import_module


MODULES = {"grounding_dino": "perception", "sam2": "perception", "gpd": "grasp"}
TOOLS = {"grounding_dino": "locate", "sam2": "segment", "gpd": "grasp"}


def register_backends(registry, configured, methods, device, seed):
    for name, options in configured.items():
        if methods.get(TOOLS[name], "auto") not in ("auto", "auto_fallback", name):
            continue
        module = import_module(f".{MODULES[name]}", __name__)
        module.register(registry, name, options, device, seed)
