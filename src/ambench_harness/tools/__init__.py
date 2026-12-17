"""Register the native motion tools needed by the skills."""
from importlib import import_module

from .backends import register_backends
from .backends.planar_crop import PLANAR_BACKENDS
from . import contact, extract, place, push_along, retreat, search
from .contracts import Step, ToolContext, ToolUnavailable
from .registry import ToolRegistry


def make_builtin_registry():
    registry = ToolRegistry()
    for module in (contact, extract, place, push_along, retreat, search):
        module.register(registry)
    return registry


def make_episode_registry(config, output, seed):
    """Load only selected backends and validate them for either benchmark."""
    from .execution import settings
    registry = make_builtin_registry()
    registry.execution = settings(config.get("grasp_execution", {}))
    options = {name: dict(values) for name, values in config.get("backends", {}).items()}
    if config["methods"].get("grasp_pose") == "graspgen" and "graspgen" in options:
        if config.get("platform") != "quad_panda" and not options["graspgen"].get("retarget_panda_tcp"):
            raise ValueError("The GraspGen Panda checkpoint requires Quad Panda or explicit TCP retargeting")
    if options.get("gpd", {}).get("trace"):
        options["gpd"]["_trace_dir"] = str(output / "grasp_trace")
    active_grasp = config["methods"].get("grasp_pose")
    if (active_grasp == "grconvnet_v2" and registry.execution["planar_reference"] == "contact_center"
            and options.get(active_grasp, {}).get("projection_depth") == "baxter"):
        raise ValueError("Baxter projection cannot be combined with contact_center")
    if active_grasp in ("gpd", "gpd_amg"):
        options[active_grasp] = {**options["gpd"],
                                 "platform": config["platform"]}
    if active_grasp == "graspmolmo":
        options.setdefault(active_grasp, {})["platform"] = config["platform"]
    if active_grasp in PLANAR_BACKENDS and options.get(active_grasp, {}).get("save_crop_artifacts"):
        options[active_grasp]["_crop_trace_dir"] = str(output)
    register_backends(registry, options, config["methods"], config["device"], seed)
    for plugin in config.get("plugins", []):
        module, function = plugin.split(":", 1)
        getattr(import_module(module), function)(registry)
    backends = registry.backends()
    for tool, backend in config["methods"].items():
        if tool in ("search", "segmentation") and backend == "none":
            continue
        if backend not in backends.get(tool, ()):
            raise ValueError(f"Unknown tool implementation {tool}={backend}; registered backends: {backends}")
    return registry
