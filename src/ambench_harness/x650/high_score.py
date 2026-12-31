"""Passive measurements of plug, carrier and tray. No command or segment inputs."""

import numpy as np
from scipy.spatial.transform import Rotation

from . import high_lamp
from ..unified import HZ
from .model import X650Model
from .high_layout import WALL

WINDOW = HZ//2 + 1  # Count 60 complete intervals at 120 Hz.
FIT_ALLOWANCE = .0005


def _first(mask, start=0, count=1):
    """Return the start of the first sufficiently long continuous run."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask[start:], False]))
    i = edges[::2][edges[1::2]-edges[::2] >= count]
    return int(i[0]+start) if len(i) else None


def _pose(a, n):
    a = np.asarray(a, float)
    if (a.shape != (n, 7) or not np.isfinite(a).all()
            or not np.allclose(np.linalg.norm(a[:, 3:], axis=1), 1., atol=1.e-4, rtol=0)):
        raise ValueError("Expected synchronized finite N x 7 XYZ and unit XYZW")
    return a[:, :3], Rotation.from_quat(a[:, 3:])


def _stable(p, r, placed, start):
    """First stable interval. A later disturbance cannot be hidden by resettling."""
    i = _first(placed, start, WINDOW)
    while i is not None:
        ix = slice(i, i+WINDOW)
        if (np.max(np.linalg.norm(p[ix]-p[i], axis=1)) <= .003
                and (r[i].inv()*r[ix]).magnitude().max() <= .04):
            return i
        i = _first(placed, i+1, WINDOW)
    return None


tool_rotation = Rotation.from_euler("y", np.pi/2)


def geometry(p, r):
    # Outer envelope of the three pins. The plastic plug stops at x = 32 mm.
    mat = r.as_matrix()
    axis = mat[:, :, 0]
    center = p-WALL+.0395*axis
    half = np.abs(mat) @ [.0075, .008, .0025]
    gap = np.min([.014, .0075]-np.abs(center[:, 1:])-half[:, 1:], axis=1)
    depth = p[:, 0]-WALL[0]+.047*axis[:, 0]-.0322
    angle = np.arccos(np.clip(axis[:, 0], -1., 1.))
    channel = ((gap >= -FIT_ALLOWANCE) & (angle <= np.deg2rad(6))
               & (mat[:, 1, 1] >= np.cos(np.deg2rad(8)))
               & (center[:, 0]+half[:, 0] <= .048+FIT_ALLOWANCE))
    inserted = channel & (depth >= .012) & (depth <= .0158+FIT_ALLOWANCE)
    return depth, gap, angle, channel, inserted, np.abs(mat) @ [.022, .020, .020]


def in_tray(p, r, target):
    d = p-target
    # Require the holder in the nest and the whole assembly inside the rails.
    axis = r.as_matrix()[:, :, 0]
    globe, tip = d-.059*axis, d+.047*axis
    return ((abs(d[:, 0]) <= .014) & (abs(d[:, 1]) <= .006)
            & (globe[:, 0]-.0225 >= -.130) & (tip[:, 0]+.008 <= .088)
            & (abs(globe[:, 1])+.0225 <= .086) & (abs(tip[:, 1])+.008 <= .086)
            & (r.magnitude() <= .14))


def evaluate(case, t, tcp, fingers, new_lamp, old_lamp=None):
    high_lamp._validate(case, high_lamp.make_case(case["job"], case["seed"]))
    steps = []
    for key, trace, action in (("old", old_lamp, "recycle"), ("new", new_lamp, "insert")):
        if (key+"_lamp" in case["objects"]) != (trace is not None):
            raise ValueError("Unexpected or missing high lamp trace")
        if trace is not None:
            steps.append((key, action))
    t, fingers = np.asarray(t, float), np.asarray(fingers, float)
    if (t.ndim != 1 or len(t) < 2 or not np.allclose(t, np.arange(len(t))/HZ, rtol=0, atol=1.e-6)
            or fingers.shape != (len(t), 2) or not np.isfinite(fingers).all()
            or np.any(fingers < -.0005) or np.any(fingers > .0315)):
        raise ValueError("Expected consecutive 120 Hz samples from zero and both X650 finger travels")
    tool, wrist = _pose(tcp, len(t))
    gap = X650Model("tilt").opening(0.) + fingers.sum(axis=1)
    full = fingers.min(axis=1) >= .0285
    poses = {name: _pose(new_lamp if name == "new" else old_lamp, len(t)) for name, _ in steps}
    seat, width = np.asarray(case["seat"]), case["width_m"]
    stages = {key: None for label, action in steps
              for key in (label+"_grasp", action, label+"_release", label+"_retreat")}
    events, metrics = {}, {}
    result = dict(success=False, version=case["version"], job=case["job"], stages=stages,
                  events_s=events, measurements=metrics, contact_verified=None, electrical_tested=False)

    def fail(reason):
        stages[next_event] = False
        return dict(result, outcome=reason)

    def passed(tick):
        stages[next_event] = True
        events[next_event] = float(t[tick])

    start = 0
    for name, action in steps:
        p, r = poses[name]
        spare = name == "new"
        installing = action == "insert"
        source = case["supply"] if spare else seat
        target = seat if installing else case["recycle"]
        depth, clearance, angle, channel, inserted, _ = geometry(p, r)
        dz = p[:, 2] - target[2]
        extraction = p[:, 2]-source[2] if spare else source[0]-p[:, 0]
        info = metrics[name] = dict(extraction_axis="+Z" if spare else "-X",
                final_support_error_m=float(dz[-1]), final_xyz_m=p[-1].tolist())
        if installing:
            info.update(final_depth_m=float(depth[-1]), final_axis_error_deg=float(np.rad2deg(angle[-1])),
                        final_channel_clearance_m=float(clearance[-1]))
        next_event = name+"_grasp"
        local = wrist.inv().apply(p-tool)
        orientation = wrist.inv()*r
        orientation = tool_rotation * orientation
        centred = np.abs(local[:, 1] - (fingers[:, 0]-fingers[:, 1])/2) <= .005
        held = ((np.abs(gap-width) <= .004) & centred & (np.abs(local[:, 0]) <= .014)
                & (np.abs(local[:, 2]) <= .011) & (orientation.magnitude() <= .14))
        grasp = _first(held, start, HZ//20+1)
        if grasp is None or not full[start:grasp].any():
            return fail(name+"_no_grip")
        # Includes the entire old-lamp transfer while the spare waits on its support.
        if (np.max(np.linalg.norm(p[:grasp+1]-source, axis=1)) > .006
                or r[:grasp+1].magnitude().max() > .10 or not spare and not inserted[0]):
            return fail(name+"_moved_before_grip")
        info["grip_s"] = float(t[grasp])
        drift = np.linalg.norm(local-local[grasp], axis=1)
        turn = (orientation[grasp].inv()*orientation).magnitude()
        held &= (drift <= .010) & (turn <= .12)
        extracted = _first(held & (extraction >= .100), grasp, WINDOW)
        if extracted is None:
            return fail(name+"_not_extracted")
        complete = extracted+WINDOW-1
        if not held[grasp:complete+1].all():
            return fail(name+"_lost_before_extraction")
        if not spare and np.any((depth[grasp:complete] > 0.) & ~channel[grasp:complete]):
            return fail("old_not_withdrawn_axially")
        passed(complete)

        next_event = action
        if installing:
            located = inserted
        else:
            located = in_tray(p, r, target)
        arrived = _first(held & located & (dz >= -.003) & (dz <= .018), complete)
        if arrived is None:
            return fail(action+"_not_aligned")
        if not held[grasp:arrived+1].all():
            return fail(name+"_lost_in_transit")
        if installing and np.any((depth[complete:arrived] > 0.) & ~channel[complete:arrived]):
            return fail("new_not_inserted_axially")
        for positions in (p, tool):
            if np.max(np.linalg.norm(np.diff(positions[grasp:arrived+1], axis=0), axis=1)) > .020:
                return fail(name+"_discontinuous_motion")
        info.update(peak_relative_drift_m=float(drift[grasp:arrived+1].max()))
        if installing:
            info["arrival_depth_m"] = float(depth[arrived])
        passed(arrived)

        next_event = name+"_release"
        opened = _first(full, arrived)
        if opened is None:
            return fail(name+"_not_released")
        on_support = located & (np.abs(dz) <= .003)
        # Do not count a throw, re-grasp or corrected partial insertion as a successful release.
        if not (located[arrived:opened+1] & (np.abs(dz[arrived:opened+1]) <= .018)).all():
            return fail(name+"_lost_before_release")
        stable = _stable(p, r, full & on_support, opened)
        if stable is None or not full[opened:stable+WINDOW].all():
            return fail(name+"_release_unstable")
        released = stable+WINDOW-1
        passed(released)

        next_event = name+"_retreat"
        retired = _first(full & (tool[:, 0] <= target[0]-.100), released, WINDOW)
        if retired is None:
            return fail(name+"_insufficient_retreat")
        end = retired+WINDOW-1
        if (not full[opened:(len(t) if spare else end+1)].all()
                or not on_support[stable:].all()
                or np.linalg.norm(p[stable:]-p[stable], axis=1).max() > .003
                or (r[stable].inv()*r[stable:]).magnitude().max() > .04
                or np.min(np.linalg.norm(tool[retired:]-p[retired:], axis=1)) < .085):
            return fail(name+"_disturbed_after_release")
        passed(end)
        start = end
    outcomes = {"I1": "lamp_recovered", "I2": "lamp_installed", "I3": "lamp_exchanged"}
    result.update(success=True, outcome=outcomes[case["job"]])
    return result
