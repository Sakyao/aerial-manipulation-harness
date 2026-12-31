"""Public work orders and physical receivers shared by the scene, runner and audit."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import random

import numpy as np
from scipy.spatial.transform import Rotation

from . import assembly

PROTOCOL = "unified_work_orders_v5"
OVERHEAD_ARM = (115., 90., 63., 0.)
STATION_JITTER_M = .035
_MESH_RECEIVER = ContextVar("mesh_receiver", default=False)


@contextmanager
def mesh_receiver():
    """Use measured fruit hulls for receiver walls in this run or audit only."""
    token = _MESH_RECEIVER.set(True)
    try:
        yield
    finally:
        _MESH_RECEIVER.reset(token)


@dataclass(frozen=True)
class Order:
    zone: str
    operation: str
    receiver: str
    destination: tuple
    half_side: float
    rim: float
    instruction: str


# Fixed for an operation, including all targets, seeds and methods.
OVERVIEWS = {
    "tray": ([-3.46, -2.36, 2.84], [-.12, .06, 1.18]),
    "shelf_tray": ([-1.58, -2.32, 2.22], [1.82, -1.12, 1.39]),
    "jig": ([-3.32, -1.82, 2.65], [-.30, 0., 1.14]),
    "bin": ([-3.54, -2.38, 2.06], [.75, 0., 1.25]),
}

TRAY = ("pick_place", "tray", (-.51, .53, .932), .15, .014)
BIN = (1.06, .78, .77), .18, .115
FAMILIES = {"breakfast": "indoor", "pantry": "indoor", "orchard": "agriculture", "workshop": "industrial"}

# Public identifiers describe goals, independent of the USD object name.
# The three standard cells share the same source/receiver coordinates and robot reset.
# Two adjacent lower bays of the cooking wall. The first bay is the pickup
# location and the second provides parking space for the sliding panel.
BAY_Y = -1.30
SHELF_FRONT = 2.25
SHELF_TOP = 1.416
CAN_X = SHELF_FRONT + .065
SHELF = ("pantry", "retrieve", "shelf_tray", (2.455, -.78, .932), .15, .014)
# Opt-in X650 kitchen. The worktop spans X = 2.000 .. 2.650 m.
MEAT_SHELF = (*SHELF[:3], (2.325, -.78, .932), *SHELF[4:])
DOOR = "/World/SlidingDoor"
DOOR_ORIGIN = (SHELF_FRONT-.035, BAY_Y, 1.633)
DOOR_TRAVEL = .52
# Worst-case can offset, opened finger half-span and 16 mm docking tolerance.
MIN_OPEN = .516/2 + .035 + .066 + .016


def door_origin(initial):
    x, y, z = DOOR_ORIGIN
    return (x, y+initial, z)


# Nine observable bays, three on each tree. The bay is public, the fruit pose is not.
FRUIT_LANES = tuple(i/5 for i in range(-4, 5))
JOBS = {
    "K1": ("breakfast", "meat_can"),
    "K2": ("pantry", "cabinet_can"),
    "K3": ("pantry", "cabinet_can"),
    "A1": ("orchard", "lemon"),
    "A2": ("orchard", "lemon"),
    "A3": ("orchard", "lemon"),
    "I1": ("workshop", "stock"),
    "I2": ("workshop", "pin"),
    "I3": ("workshop", "plate"),
}


def order_for(case):
    job = case["job"]
    if job.endswith("1"):
        target = {"meat_can": "meat can", "lemon": "loose lemon",
                  "stock": "metal block", "cabinet_can": "red can"}[case["task"]]
        return Order(JOBS[job][0], *TRAY,
                     f"Move the {target} to the green tray, release it and withdraw.")
    if job in ("K2", "K3"):
        meat = case.get("task") == "meat_can"
        shelf = MEAT_SHELF if meat else SHELF
        target = "meat can" if meat else "red can"
        instruction = f"Take the {target} from the shelf and deliver it to the green tray."
        if job == "K3":
            return Order("pantry", "open_retrieve", *shelf[2:],
                         "Slide the door open. " + instruction)
        return Order(*shelf, instruction)
    if job in ("I2", "I3"):
        if case["task"] == "plate":
            return Order("workshop", "place_and_pin", "jig", assembly.BASE, .04, .01,
                         "Place the perforated block inside the green stops, then insert the locating pin.")
        return Order("workshop", "insert_pin", "jig", assembly.BASE, .028, .042,
                     "Insert the pin through the plate into the socket and withdraw.")
    if job == "A2":
        return Order("orchard", "harvest", "bin", *BIN,
                     "Pick the only yellow lemon into the green bin. Leave green fruit attached.")
    if job == "A3":
        return Order("orchard", "continuous_harvest", "bin", *BIN,
                     "Collect all three yellow lemons in the green bin. Leave green fruit attached.")
    raise ValueError(f"Unknown job: {job}")


def observation_station(lane):
    # The wrist is 40 mm above the tool. Aim at the centre of the height range.
    return (1.05, lane, 1.22)


def fruit_layout(seed, job, ordering="seeded"):
    """Keep geometry and ripeness independent of the requested visiting order."""
    rng = random.Random(f"fruit-{seed}")
    bays = list(FRUIT_LANES)
    rng.shuffle(bays)
    layout = {}
    for i, lane in enumerate(bays):
        # Separate adjacent jaw corridors even at the extreme lateral offsets.
        x = rng.uniform(1.48, 1.57)
        y = lane + rng.uniform(-.025, .025)
        z = rng.uniform(1.18, 1.34) if i < 3 else rng.uniform(1.06, 1.56)
        layout["lemon" if not i else f"lemon_{i+1}"] = [x, y, z, rng.uniform(-60., 60.)]
    names = ["/World/lemon", "/World/lemon_2", "/World/lemon_3"]
    indices = [0] if job == "A2" else list(range(3))
    if job == "A3" and ordering == "nearest_bin":
        # This policy only sees the public stations, never the hidden sampled offsets.
        indices.sort(key=lambda i: abs(bays[i]-BIN[0][1]))
    targets = [names[i] for i in indices]
    lanes = [bays[i] for i in indices]
    first = targets[0].split("/")[-1]
    return dict(layout=layout, targets=targets, target=targets[0], inspection_lanes=lanes,
                harvest_order=ordering if job == "A3" else "single",
                tool_offset_m=(np.asarray(observation_station(lanes[0]))-layout[first][:3]).tolist(),
                protected_fruit=["/World/"+n for n in layout if "/World/"+n not in targets])


def _start(seed, side):
    # Keep the V5 draw order. K2/K3 use a front view but extract vertically.
    rng = random.Random(seed)
    a, b = (rng.uniform(-STATION_JITTER_M, STATION_JITTER_M) for _ in range(2))
    d = rng.uniform(.38, .43)
    return dict(tool_offset_m=[-d, a, b] if side else [a, b, d],
                arm_init_deg=[130., 104., -26., 0.] if side else list(OVERHEAD_ARM),
                offset=[0., 0., 0.])


def suite(spec):
    if spec.get("mission") != "work_order" or "jobs" not in spec:
        raise ValueError("Use configs/work-orders.json with current job identifiers")
    if set(spec) - {"mission", "jobs", "seeds", "l1_modes", "harvest_order"} or "seeds" not in spec:
        raise ValueError("Specify jobs, seeds and optionally l1_modes")
    jobs = spec["jobs"]
    seeds = spec["seeds"]
    modes = spec.get("l1_modes", ["native"])
    for items, allowed in ((jobs, JOBS), (modes, ("standard", "native"))):
        if (not isinstance(items, list) or not items or any(not isinstance(v, str) or v not in allowed for v in items)
                or len(items) != len(set(items))):
            raise ValueError(f"Expected unique selections from {list(allowed)}")
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("Expected unique non-negative integer seeds")
    ordering = spec.get("harvest_order", "seeded")
    if ordering not in ("seeded", "nearest_bin") or ("harvest_order" in spec and "A3" not in jobs):
        raise ValueError("harvest_order requires A3 and must be seeded or nearest_bin")
    cases = []
    for job in jobs:
        zone, native = JOBS[job]
        for mode in modes if job.endswith("1") else ["native"]:
            task = "cabinet_can" if mode == "standard" else native
            side = job in ("K2", "K3", "A2", "A3")
            for seed in seeds:
                c = _start(seed, side)
                key = f"{job}-{mode}-{seed}"
                c.update(id=key, seed=seed, scene=key.replace("-", "_"), job=job, level="L"+job[-1],
                         condition=f"{job}-{mode}", axis=[-1., 0., 0.] if job in ("A2", "A3") else [0., 0., 1.],
                         mode=mode, task=task, target="/World/"+task, family=FAMILIES[zone],
                         zone=zone, mission="work_order", carry_budget_s=36., layout=None)
                order = order_for(c)
                c.update(operation=order.operation, receiver=order.receiver, instruction=order.instruction,
                         destination=list(order.destination))
                if job.endswith("1"):
                    c["layout"] = table_layout(task, seed)
                elif job in ("K2", "K3"):
                    rng = random.Random(f"shelf-{seed}")
                    c.update(layout={task: [CAN_X, BAY_Y+rng.uniform(-.035, .035), SHELF_TOP,
                                            0. if task == "meat_can" else rng.uniform(-175., 175.)]})
                    if job == "K3":
                        c["access_budget_s"] = 28.
                        c["initial_open_m"] = random.Random(f"door-{seed}").choice([0., .06, .12])
                elif job in ("A2", "A3"):
                    c.update(fruit_layout(seed, job, ordering))
                    if job == "A3" and ordering != "seeded":
                        c.update(id=key+"-"+ordering, scene=c["scene"]+"_"+ordering,
                                 condition=c["condition"]+"-"+ordering)
                    if job == "A3":
                        c["return_budget_s"] = 25.
                elif job in ("I2", "I3"):
                    c["layout"] = assembly.layout(seed, assembled=job == "I2")
                    if job == "I3":
                        c.update(assembly_steps=[assembly.PLATE, assembly.PIN], return_budget_s=22.)
                    else:
                        c.update(assembly.pin_start())
                cases.append(c)
    return cases


def duration(case, grasp_s):
    cycles = len(case.get("assembly_steps", case.get("targets", [case["target"]])))
    return (cycles * (grasp_s + case.get("carry_budget_s", 0.))
            + (cycles-1)*case.get("return_budget_s", 0.) + case.get("access_budget_s", 0.))


def table_layout(task, seed):
    rng = random.Random(f"serve-{seed}")
    return {task: [-.51 + rng.uniform(-.026, .026), -.52 + rng.uniform(-.065, .065), .92, rng.uniform(-175., 175.)]}


def build_receiver(kit, order):
    """All support faces and dividers participate in collision."""
    x, y, z = order.destination
    green, steel = "217265", "546672"
    if order.receiver == "jig":
        assembly.fixture(kit)
        return
    if order.receiver == "bin":
        kit.box("Collector", (x, y, (z-.012)/2), (.32, .32, z-.012), steel, True)
    h, a = order.rim, order.half_side
    kit.box("ReceiverFloor", (x, y, z-.006), (2*a+.01, 2*a+.02, .012), green, True)
    for sign in (-1, 1):
        kit.box("Rim", (x, y+sign*(a+.005), z+h/2), (2*a+.01, .01, h), green, True)
    for sign in (-1, 1):
        kit.box("Divider", (x+sign*(a+.005), y, z+h/2), (.01, 2*a, h), green, True)


def rotation(quat):
    return Rotation.from_quat(np.roll(quat, -1))


def support_height(point, rotation, extent, vertices):
    # A tilted bounding box has corners below the actual curved fruit.
    if vertices is None:
        return point[2] - extent[2]
    return point[2] + np.min(np.asarray(vertices) @ rotation.as_matrix()[2])


def receiver_vertices(case, vertices):
    """Require a three-dimensional collision hull only for opted-in lemon targets."""
    if not (_MESH_RECEIVER.get() and case["job"] in ("A1", "A2", "A3") and case["task"] == "lemon"):
        return None
    v = np.asarray(vertices)
    if (v.ndim != 2 or v.shape[1] != 3 or len(v) < 4 or v.dtype.kind not in "fiu"
            or not np.isfinite(v).all() or np.linalg.matrix_rank(v.astype(float, copy=False) - v[0]) < 3):
        raise ValueError("Expected finite, nondegenerate lemon support_vertices (N, 3)")
    return v


def receiver_clearance(case, point, center, rotation, extent, vertices, half_side):
    """Signed distance to the nearest wall. Match support_height's landmark and axes."""
    hull = receiver_vertices(case, vertices)
    offset = point[:2] - center[:2]
    if hull is None:
        return float(half_side - max(abs(offset) + extent[:2]))
    return float(half_side - np.max(np.abs(offset + rotation.apply(hull)[:, :2])))


def motion(case, phase, command, tip_offset):
    """Public nominal motion only. Never receives measured object pose, yaw or contact state."""
    order = order_for(case)
    goal = np.array(command, dtype=float, copy=True)
    x, y, z = order.destination
    tip = goal[:3] + rotation(goal[3:7]).apply(tip_offset)
    if phase == "carry":
        if order.receiver == "shelf_tray":
            # Leave the shelf through its front before crossing the side panel.
            back = goal.copy()
            back[0] += SHELF_FRONT-.30-tip[0]
            across = back.copy()
            across[1] += y-tip[1]
            # Descend in the aisle before moving under the wall unit. A
            # diagonal shortcut from the high shelf crosses the lower rail.
            below = across.copy()
            below[2] += z+.25-tip[2]
            goal[:3] += np.array([x, y, z+.20])-tip
            return [back, across, below, goal]
        if order.receiver == "bin":
            goal[:3] += np.array([x, y, max(tip[2], z+order.rim+.15)]) - tip
        else:
            goal[:2] += np.array([x, y]) - tip[:2]
    elif phase == "lower":
        if order.receiver == "jig":
            # Relative to pickup, the socket raises the plate by 32 mm.
            # Move the shoulder from the feed forks to the top face of the plate.
            delta = (z-assembly.BENCH if case["task"] == "plate" else
                     z+assembly.PLATE_SIZE[2]-assembly.SUPPORT_Z)
            goal[2] += delta - .14 + .008
        elif order.receiver == "shelf_tray":
            goal[2] += z+.055-tip[2]
        elif order.receiver == "bin":
            # Side grasp releases above the rim so the fingers need not enter the bin.
            goal[2] += z+order.rim+.07-tip[2]
        else:
            goal[2] -= .14-.012-.015
    elif phase == "open":
        goal[-1] = 1.
    elif phase == "retreat":
        if order.receiver in ("bin", "shelf_tray"):
            goal[0] -= .23
        else:
            goal[2] += .16
    else:
        raise ValueError(phase)
    return [goal]
