"""Opt-in K2/K3 work orders with the same AIR-VLA meat can used in K1.

Installed only in a serial worker or its corresponding offline replay. Both
proposal methods consume a single calibrated wrist cloud and must pass the
same side-entry, bilateral contact, closing, extraction and free-ray checks.
"""
from contextlib import contextmanager, ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np

from ..unified import missions
from . import side_plan, side_trial, side_vision

VERSION = "shelf-meat-v3"
JOBS = ("K2", "K3")
TARGET = "/World/meat_can"
# Unscaled AIR-VLA bounds, long horizontal axis pointing into the bay.
SIZE = (.101647, .057601, .083543)
# Pads engage the broad parallel sidewalls at the visible end. The raised
# palm can pass back over the 14 mm tray rim after opening.
BIAS = (-.020, 0., .015)
RELEASE = (-BIAS[0], SIZE[2]/2 + BIAS[2] + .005)


def _fit(points, *, method):
    """Locate an upright oblong can. No seed, fixture position or report input."""
    require = side_vision._require
    low, high = np.quantile(points, [.005, .995], axis=0)
    span = high-low
    # The lip projects beyond the rounded body. Require the visible top,
    # front and both shoulders before using a public can shape prior.
    require(np.all(np.abs(span-SIZE) < [.012, .010, .010]), "incomplete_meat_can")
    wall = points[(points[:, 2] > low[2]+.015) & (points[:, 2] < high[2]-.015)]
    require(len(wall) >= 48, "insufficient_sidewall")
    y0, y1 = np.quantile(wall[:, 1], [.005, .995])
    require(.044 < y1-y0 < .056, "incomplete_meat_can_wall")
    front = np.quantile(wall[:, 0], .01)
    mid = wall[np.abs(wall[:, 1]-(y0+y1)/2) < .008, 0]
    require(len(mid) >= 24 and np.median(np.abs(mid-front)) <= .002, "unstable_meat_can_front")
    if method == "geometry":
        # The vertical end wall sits 48 mm in front of the centre, inside
        # the projecting lip. Fit the centreline to the body, not the lid.
        center = np.array([front+.048, (y0+y1)/2, high[2]-SIZE[2]/2])
        fit = "meat_can_sidewall"
    else:
        center = (low+high)/2
        fit = "mask_midpoint_v1"
    return center, dict(fit=fit, visible_span_m=span.tolist(), body_span_m=float(y1-y0),
                        pad_offset_m=list(BIAS))


@contextmanager
def installed(method, *, historical=True):
    """Bind the same work order, route and physical judge for run and replay."""
    if method not in ("geometry", "mask"):
        raise ValueError("Unknown shelf proposal method")
    original_case = side_trial.make_case
    original_pick = side_plan.nominal_pick

    def make_case(job, seed):
        case = original_case(job, seed)
        if job in JOBS:
            case["version"] = VERSION
            # Retain K2's seeded 3-D perturbation. See over the lid even at
            # the lowest station. The post-push K3 station is already fixed.
            if job == "K2":
                case["tool_offset_m"][2] += .030
        return case

    def nominal(case, report, index):
        center = original_pick(case, report, index)
        if case["job"] in JOBS:
            center = center - [0., 0., side_plan.CAN_RAISE] + BIAS
        return center

    jobs = dict(missions.JOBS, **{job: ("pantry", "meat_can") for job in JOBS})
    with ExitStack() as stack:
        for mod, name, value in (
                (missions, "JOBS", jobs),
                (side_trial, "make_case", make_case),
                (side_plan, "transfer", partial(side_plan.transfer, shelf_release=RELEASE))):
            stack.enter_context(patch.object(mod, name, value))
        if historical:
            stack.enter_context(patch.object(side_plan, "nominal_pick", nominal))
            stack.enter_context(patch.object(side_vision, "evaluate", partial(
                side_vision.evaluate, can_offset=BIAS, can_fit=partial(_fit, method=method))))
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
                shelf_yaw_deg=target[3], tray_m=dest, pad_offset_m=list(BIAS),
                release_inset_height_m=list(RELEASE), sliding_door=job == "K3")
