"""Physics placement, independent of RTX rendering and the VLM device."""
import re

# The parallel launcher exposes one physical GPU by UUID in each child.
DEFAULT = "cuda:0"
WORKER_DEVICES = ("cpu", DEFAULT)


def normalize(device):
    if device == "cuda":
        return "cuda:0"
    if isinstance(device, str) and re.fullmatch(r"cpu|cuda:(0|[1-9][0-9]*)", device):
        return device
    raise ValueError(f"Invalid physics device {device!r}")


def planned(plan):
    # Pre-device manifests were always CPU. Never infer their device from the new CLI default.
    device = plan.get("physics_device", "cpu")
    if device not in WORKER_DEVICES:
        raise ValueError(f"Invalid worker physics device {device!r}")
    return device


def options(device):
    """Preserve the original plan representation for existing CPU batches."""
    if device not in WORKER_DEVICES:
        raise ValueError(f"Invalid worker physics device {device!r}")
    return {} if device == "cpu" else {"physics_device": device}


def verify(result, expected):
    expected = normalize(expected)
    record = result.get("physx")
    if normalize(result.get("device", "cpu")) != expected:
        raise ValueError("Result device disagrees with the physics plan")
    if record is None and expected == "cpu" and "physx" not in result:
        return  # Legacy CPU side trials did not write a device.
    gpu = expected.startswith("cuda:")
    if (not isinstance(record, dict) or record.get("gpu_dynamics") is not gpu
            or record.get("broadphase") != ("GPU" if gpu else "MBP")
            or record.get("tensor_device") != expected):
        raise ValueError("PhysX scene or tensor device disagrees with the physics plan")


def inspect_scene(sim, tensor, device):
    """Read back the active scene after reset. Never silently fall back to CPU."""
    scene = sim.stage.GetPrimAtPath(sim.cfg.physics_prim_path)
    record = dict(gpu_dynamics=scene.GetAttribute("physxScene:enableGPUDynamics").Get(),
                  broadphase=scene.GetAttribute("physxScene:broadphaseType").Get(),
                  tensor_device=normalize(str(tensor.device)))
    verify(dict(device=device, physx=record), device)
    return record
