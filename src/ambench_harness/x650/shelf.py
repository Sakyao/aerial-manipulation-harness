"""Meat-can shelf work orders, release reference and physical evidence."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np

from ..unified import missions
from . import side_plan, side_trial

VERSION = "meat-can-shelf"
JOBS = ("K2", "K3")
TARGET = "/World/meat_can"
# Unscaled AIR-VLA bounds, long horizontal axis pointing into the bay.
SIZE = (.101647, .057601, .083543)
RELEASE = (.020, SIZE[2]/2 + .015 + .005)


LIFT_M = .085
SPEED_M_S = .10
RAMP_S = .30


def _clear_lid(route):
    """Replace part of the existing stationary open-hand hold, keeping its duration."""
    opened = np.flatnonzero(route.phases == "open")
    ready = opened[route.grip[opened] == side_plan.OPEN]
    if not len(ready) or not np.all(route.grip[ready[0]:] == side_plan.OPEN):
        raise ValueError("Expected one full release before clearing the lid")
    start, stop = int(ready[0]), int(opened[-1])+1
    if (not np.all(route.phases[start:stop] == "open")
            or not np.all(route.phases[stop:] == "retreat")
            or not np.all(route.tcp[start:stop] == route.tcp[start])):
        raise ValueError("Unexpected shelf release sequence")
    shift = np.array([0., 0., LIFT_M])
    clear = side_plan.Route(route.tcp[start], grip=side_plan.OPEN)
    clear.move("open", "clear_lid", route.tcp[start]+shift, SPEED_M_S, hold=0., ramp=RAMP_S)
    lift = clear.finish()
    if len(lift) >= stop-start:
        raise ValueError("Insufficient open-hand hold for lid clearance")
    tcp = route.tcp.copy()
    end = start+len(lift)
    tcp[start:end] = lift.tcp
    tcp[end:] += shift
    labels = np.concatenate((route.segments[:start], lift.segments,
                             np.repeat("hold_clear", stop-end), route.segments[stop:]))
    return replace(route, tcp=tcp, segments=labels)


@contextmanager
def work_orders():
    """Use the benchmark assets and work orders without installing an expert transfer."""
    original_case = side_trial.make_case

    def make_case(job, seed, *, industrial_layout="fixed"):
        case = original_case(job, seed, industrial_layout=industrial_layout)
        if job in JOBS:
            case["version"] = VERSION
            # Retain K2's seeded 3-D perturbation. See over the lid even at
            # the lowest station. The post-push K3 station is already fixed.
            if job == "K2":
                case["tool_offset_m"][2] += .030
        return case

    jobs = dict(missions.JOBS, **{job: ("pantry", "meat_can") for job in JOBS})
    with patch.object(missions, "JOBS", jobs), patch.object(side_trial, "make_case", make_case):
        yield


@contextmanager
def installed(method):
    """Bind the same work order, route and physical judge for run and replay."""
    if method not in ("geometry", "mask"):
        raise ValueError("Unknown shelf proposal method")
    original_transfer = side_plan.transfer

    def transfer(case, *args, **kwargs):
        route = original_transfer(case, *args, shelf_release=RELEASE, **kwargs)
        return _clear_lid(route) if case["job"] in JOBS else route

    with work_orders(), patch.object(side_plan, "transfer", transfer):
        yield


def evidence(folder, job, seed):
    """Check the saved layer, without dereferencing an external server path."""
    folder = Path(folder)
    if job not in JOBS or type(seed) is not int or seed < 0:
        raise ValueError("Invalid shelf identity")
    name = f"{job}_native_{seed}"
    case, scene, report, layer = (folder/f for f in ("case.json", "scene.json", name+".json", name+".usda"))
    if any(p.is_symlink() for p in (case, scene, report, layer)):
        raise ValueError("Unexpected shelf link")
    case = json.loads(case.read_text())
    scene = json.loads(scene.read_text())
    raw = layer.read_bytes()
    target = case.get("layout", {}).get("meat_can", [])
    dest = list(missions.MEAT_SHELF[3])
    if ((case.get("job"), case.get("seed"), case.get("scene"), case.get("version")) !=
            (job, seed, name, VERSION) or case.get("target") != TARGET or case.get("task") != "meat_can"
            or case.get("destination") != dest or len(target) != 4 or target[3] != 0.
            or target[0] != missions.CAN_X or target[2] != missions.SHELF_TOP
            or abs(target[1]-missions.BAY_Y) > .035 or scene.get("seed") != seed
            or scene.get("destination") != dest or scene.get("receiver") != "shelf_tray"
            or set(scene.get("objects", {})) != {TARGET} or set(scene.get("sizes", {})) != {TARGET}
            or not np.allclose(scene["sizes"][TARGET], SIZE, atol=1.e-6, rtol=0.)
            or scene != json.loads(report.read_text())
            or scene.get("layer_sha256") != hashlib.sha256(raw).hexdigest()):
        raise ValueError("Inconsistent meat-can shelf or tray evidence")
    text = raw.decode("utf-8")
    floor = re.findall(r'def Cube "ReceiverFloor_\d+"[^{}]*\{([^{}]*)\}', text)
    if (text.count("/amg_generated/manipulation_room.usda@</World/meat_can>") != 1
            or "cabinet_can" in text or ('def Xform "SlidingDoor"' in text) != (job == "K3")
            or len(floor) != 1 or "M217265" not in floor[0]
            or "xformOp:translate = (2.325, -0.78, 0.926)" not in floor[0]):
        raise ValueError("Wrong kitchen layer, can or receiver")
    return dict(version=VERSION, target=TARGET, size_m=scene["sizes"][TARGET],
                shelf_yaw_deg=target[3], tray_m=dest, clear_lid_m=LIFT_M,
                clear_lid_speed_m_s=SPEED_M_S, clear_lid_ramp_s=RAMP_S, clear_after="fully_open_reference",
                release_inset_height_m=list(RELEASE), sliding_door=job == "K3")
