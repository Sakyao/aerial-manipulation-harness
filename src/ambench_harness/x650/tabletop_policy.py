"""Observation-only tabletop manipulation with optional RGB grounding.

Works in a gravity-aligned odometry frame. The inputs contain no scene
registry, instance channel, desired pose, teacher waypoint or judge feedback.
"""
from dataclasses import dataclass
import json
import re

import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

from . import cloud_execution, grasp_safety, point_region
from .targets import base_for_pad_center


ARM = np.deg2rad([-55., 35., -70.])
HZ = 120
OPEN = .031
SPEED = .150
FIELDS = frozenset(("rgb", "depth", "K", "camera_to_world"))
OBSERVATION_HEIGHT = .35
MAX_NAVIGATION_S = 28.
MAX_COMMANDS = 2
GOAL_TOLERANCE_M = .06
MODES = ("depth", "vlm")
RESPONSES = ("single", "feedback")


class Abstain(ValueError):
    """No sufficiently supported action from the current observations."""


def require(ok, reason):
    if not ok:
        raise Abstain(reason)


def public_frame(packet):
    """Fail closed if a caller adds privileged fields to the policy interface."""
    if set(packet) != FIELDS:
        raise ValueError("Unexpected sensor fields")
    rgb, depth, K, T = (np.array(packet[k], copy=True) for k in ("rgb", "depth", "K", "camera_to_world"))
    if (depth.ndim != 2 or min(depth.shape) < 16 or depth.dtype.kind != "f"
            or rgb.shape != depth.shape+(3,) or rgb.dtype != np.uint8 or T.shape != (4, 4)
            or K.shape != (3, 3) or not np.all(np.isfinite(K)) or not np.all(np.isfinite(T))
            or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], [0., 0., 1.])
            or not np.allclose(T[3], [0., 0., 0., 1.])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1., atol=1e-5)):
        raise ValueError("Invalid calibrated optical frame")
    return dict(rgb=rgb, depth=depth, K=K, camera_to_world=T)


def project(frame):
    depth = frame["depth"]
    pose = frame["camera_to_world"]
    y, x = np.indices(depth.shape)
    rays = np.stack((x, y, np.ones_like(x)), -1) @ np.linalg.inv(frame["K"]).T
    valid = np.isfinite(depth) & (depth > .16) & (depth < 4.)
    cloud = np.where(valid, depth, 0.)[..., None] * (rays @ pose[:3, :3].T) + pose[:3, 3]
    return cloud, valid


def ground_prompt(instruction):
    if type(instruction) is not str or not (1 <= len(instruction.strip()) <= 500):
        raise ValueError("Expected a short instruction")
    return ("You are looking down at a work surface. " + instruction +
            " Locate the movable item and the inside of its destination. "
            "Return exactly [item_x, item_y, destination_x, destination_y] "
            "using image coordinates from 0 to 1000, origin top left. "
            "Point inside each object, not at the red robot fingers. "
            "If either cannot be seen, return []. No prose.")


def coordinate_list(text, reason, *, record_width=None):
    """Parse an unambiguous list of integer points and symbolic actions.

    A model may group x and y together. A caller accepting a sequence of
    fixed-width records can also opt into one list per complete record.
    Never join partial records, reorder fields, or interpret prose.
    The individual tools validate counts, verbs, ranges and spatial separation.
    """
    require(type(text) is str and 0 < len(text) <= 256, reason)
    payload = text.strip()
    if payload.startswith("```"):
        fenced = re.fullmatch(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60", payload, re.S)
        require(fenced, reason)
        payload = fenced[1]
    try:
        values = json.loads(payload)
    except ValueError:
        try:
            # A comma-delimited sequence of grouped fields, with no outer list.
            values = json.loads("["+payload+"]")
        except ValueError:
            raise Abstain(reason) from None
        require(len(values) >= 2 and type(values[0]) is list, reason)
    require(type(values) is list, reason)
    if not any(type(v) is list for v in values):
        return values
    if record_width is not None and all(
            type(row) is list and len(row) == record_width
            and all(type(field) in (int, str) for field in row) for row in values):
        return [field for row in values for field in row]
    flat = []
    for part in values:
        if type(part) is str:
            flat.append(part)
        else:
            require(type(part) is list and len(part) == 2 and all(type(n) is int for n in part), reason)
            flat.extend(part)
    return flat


def parse_points(text, shape):
    points = coordinate_list(text, "invalid_model_reply")
    require(points, "model_abstained")
    require(len(points) == 4 and all(type(n) is int and 0 <= n <= 1000 for n in points),
            "invalid_model_reply")
    h, w = shape
    uv = np.rint(np.reshape(points, (2, 2)) * [w-1, h-1] / 1000.).astype(int)
    require(np.linalg.norm(uv[0]-uv[1]) > 3, "ambiguous_model_reply")
    return uv


def supports(cloud, valid):
    """Return well-supported horizontal levels. A large plane might be the floor."""
    heights = cloud[..., 2][valid]
    require(len(heights) >= 256, "not_enough_depth")
    resolution = .003
    levels, counts = np.unique(np.rint(heights/resolution).astype(np.int64), return_counts=True)
    found = []
    # Only histogram bins with substantial support can define a usable plane.
    # Keep adjacent bins together when the physical surface straddles a boundary.
    for i in np.argsort(-counts, kind="stable"):
        if counts[i] < len(heights)*.04:
            break
        peak = levels[i]*resolution
        if any(abs(peak-height) < 2*resolution for height in found):
            continue
        inlier = np.abs(heights-peak) < .0035
        if inlier.mean() >= .14:
            found.append(float(np.median(heights[inlier])))
    require(found, "insufficient_planar_support")
    return found


@dataclass(frozen=True)
class Region:
    center: np.ndarray
    extent: np.ndarray
    height: float
    floor: float
    pixels: np.ndarray
    depths: np.ndarray

    def distance(self, uv):
        return float(np.min(np.linalg.norm(self.pixels - uv, axis=1)))


def regions(cloud, valid, surface):
    """Extract protrusions and support receptacles from measured axial depth."""
    z = cloud[..., 2]
    foreground = valid & (z > surface+.003) & (z < surface+.30)
    labels, count = label(foreground)
    for i, n in enumerate(np.bincount(labels.ravel())[1:], start=1):
        if n < 16:
            continue
        y, x = np.nonzero(labels == i)
        xyz = cloud[y, x]
        lo, hi = np.percentile(xyz[:, :2], [.5, 99.5], axis=0)
        extent = hi - lo
        if min(extent) < .012 or max(extent) > .70:
            continue
        center = (lo+hi)*.5
        inside = (np.abs(xyz[:, :2]-center) < .25*extent).all(axis=1)
        if inside.sum() < 4:
            continue
        top = float(np.percentile(xyz[:, 2], 98))
        floor = float(np.median(xyz[inside, 2]))
        yield Region(center, extent, top, floor, np.column_stack((x, y)), xyz[:, 2])


def candidates(frame, *, observed_support=None):
    """Select the plane by observed affordances or a previous measured support."""
    cloud, valid = project(frame)
    planes = supports(cloud, valid)
    if observed_support is not None:
        close = [s for s in planes if abs(s-observed_support) < .015]
        require(close, "different_support")
        require(len(close) == 1, "ambiguous_support")
        return close[0], list(regions(cloud, valid, close[0]))
    groups = [(s, list(regions(cloud, valid, s))) for s in planes]
    feasible = [(s, items) for s, items in groups if all(affordances(s, items))]
    require(len(feasible) <= 1, "ambiguous_support")
    # Preserve a specific abstention reason for a scene missing one or both roles.
    return feasible[0] if feasible else groups[0]


def affordances(support, items):
    # Geometric affordances expressed in jaw spans. No class-dependent sizes.
    movable = [p for p in items if p.extent.max() < 2.5*2*OPEN and
               p.height-support > .01 and p.extent.min() <= 1.75*2*OPEN]
    landing = [p for p in items if p.extent.min() > 2.5*2*OPEN and
               p.floor-support < 2*OPEN and p.height-p.floor > .004]
    return movable, landing


def _choose(items, point, role):
    require(items, "no_"+role+"_proposal")
    if point is None:
        # A proposal-only baseline may proceed only for a unique geometric match.
        require(len(items) == 1, "ambiguous_"+role)
        return items[0]
    matches = sorted(((row.distance(point), index) for index, row in enumerate(items)))
    require(matches[0][0] <= 6., "unmatched_"+role+"_point")
    require(len(matches) < 2 or matches[1][0]-matches[0][0] > 3., "ambiguous_"+role+"_point")
    return items[matches[0][1]]


def locate(frame, mode, reply=None):
    if mode not in MODES or (mode == "depth") != (reply is None):
        raise ValueError("Mismatched perception inputs")
    packet = public_frame(frame)
    pixels = parse_points(reply, packet["depth"].shape) if mode == "vlm" else (None, None)
    support, items = candidates(packet)
    movable, landing = affordances(support, items)
    src = _choose(movable, pixels[0], "pickup")
    dst = _choose(landing, pixels[1], "receiver")
    require(np.linalg.norm(src.center-dst.center) > .5*max(dst.extent), "overlapping_regions")
    require(np.all(dst.extent > np.linalg.norm(src.extent)+2*OPEN), "insufficient_destination_room")
    # Reject a visible obstruction in the planned carry corridor. This does
    # not certify hidden surfaces or the complete airframe.
    xyz, valid = project(packet)
    direction = dst.center - src.center
    delta = xyz[..., :2] - src.center
    along = np.clip((delta @ direction)/(direction @ direction), 0., 1.)
    lateral = np.linalg.norm(delta-along[..., None]*direction, axis=2)
    field = valid & (lateral < np.linalg.norm(src.extent)*.5+.03)
    require(not np.any(field & (xyz[..., 2] > max(src.height, dst.height)+.06)),
            "observed_carry_obstacle")
    return dict(source_xy=src.center.tolist(), source_top=src.height, support_z=support,
                receiver_xy=dst.center.tolist(), receiver_floor=dst.floor,
                observed_rim=dst.height, observed_extent=src.extent.tolist(),
                points=None if reply is None else pixels.tolist())


def approach(model, observation):
    aim = np.r_[observation["source_xy"], observation["source_top"]+OBSERVATION_HEIGHT]
    return base_for_pad_center(model, aim, yaw=0., arm=ARM)


def _blend(t, begin, end):
    u = np.clip((t-begin)/(end-begin), 0., 1.)
    return u**3 * (10. - 15.*u + 6.*u*u)


def navigate(start, goal, *, speed_factor=1.):
    if not 0 < speed_factor <= 1:
        raise ValueError("Invalid approach speed")
    delta = np.subtract(goal, start)
    duration = max(2., 1.875*np.linalg.norm(delta)/(SPEED*.98*speed_factor))
    ticks = int(np.ceil((duration+.75)*HZ))
    require(ticks/HZ <= MAX_NAVIGATION_S, "approach_budget")
    t = np.arange(ticks)/HZ
    p = start + _blend(t, 0., duration)[:, None] * delta
    return np.column_stack((p, np.gradient(p, 1./HZ, axis=0), np.zeros(ticks), np.full(ticks, OPEN)))


def check_approach(model, frame, base, commands):
    """Apply the wrist gate to every open transit, including a decision to replan."""
    from . import cloud_grasp
    packet = public_frame(frame)
    z = packet["depth"]
    mask = np.isfinite(z) & (z > .30) & (z < 5.)
    require(mask.sum() >= 100, "insufficient_navigation_depth")
    if (commands.ndim != 2 or commands.shape[1] != 8 or len(commands) < 2
            or not np.isfinite(commands).all() or not np.all(commands[:,7] == OPEN)
            or np.any(commands[:,6]) or not np.allclose(commands[0,:3], base, rtol=0., atol=1.e-6)
            or np.linalg.norm(np.diff(commands[:,:3],axis=0),axis=1).max()*HZ > SPEED
            or np.linalg.norm(commands[:,3:6],axis=1).max() > SPEED):
        raise ValueError("Invalid open navigation request")
    scene = cloud_grasp.measure(model, cloud_grasp.Observation.capture(dict(packet, mask=mask)))
    pose = model.fk(arm=ARM)["gripper_tcp_link"]
    tcp = commands[:,:3]+pose[:3,3]
    return grasp_safety.validate_motion(scene, tcp, np.broadcast_to(pose[:3,:3], (len(tcp),3,3)), len(tcp))


def decide(response, base, goal, issued, time_left):
    """Only the decision layer can request another move. No disturbance labels."""
    if response not in RESPONSES or not 1 <= issued <= MAX_COMMANDS:
        raise ValueError("Unexpected decision state")
    error = float(np.linalg.norm(np.subtract(base, goal)))
    if not np.isfinite(error):
        raise ValueError("Invalid navigation measurement")
    if error <= GOAL_TOLERANCE_M or response == "single":
        return dict(skill="inspect", error_m=error, reason="observe_at_current_position")
    if issued == MAX_COMMANDS or time_left <= 0.:
        return dict(skill="stop", error_m=error, reason="navigation_budget")
    return dict(skill="replan", error_m=error, reason="position_error")


def track(frame, localization):
    """Associate using the surveyed position, then segment from a new exposure."""
    packet = public_frame(frame)
    support, items = candidates(packet, observed_support=localization["support_z"])
    distances = sorted((float(np.linalg.norm(row.center-localization["source_xy"])), i)
                       for i, row in enumerate(items) if max(row.extent) < 2.5*2*OPEN)
    require(distances and distances[0][0] < 2*OPEN, "target_lost")
    require(len(distances) < 2 or distances[1][0]-distances[0][0] > OPEN, "ambiguous_track")
    region = items[distances[0][1]]
    # Click near the middle of this connected component, never at a supplied mask.
    pixels = region.pixels
    mid = np.median(pixels, axis=0)
    uv = pixels[np.argmin(np.linalg.norm(pixels-mid, axis=1))]
    mask = point_region.segment(packet["rgb"], packet["depth"], packet["K"], tuple(map(int, uv)))
    require(mask.sum() >= 48, "insufficient_segment")
    require(abs(support-localization["support_z"]) < .015, "different_support")
    return dict(packet, mask=mask), support


def transfer(model, base, grasp, localization, support_z):
    """Synthesize a single top transfer from sensed supports and a measured grasp.

    No absolute world coordinates. Position is referenced to the pad center.
    The five time windows match the public acquisition and transfer budgets.
    """
    t = np.arange(42*HZ)/HZ
    q = np.searchsorted([17.5, 32.25, 35.25, 37.25], t, side="right")
    offset = -base_for_pad_center(model, np.zeros(3), yaw=0., arm=ARM)
    start = base + offset
    center = np.array(grasp["center"], float)
    above = np.r_[center[:2], start[2]]
    raise_m = max(.14, localization["observed_rim"]-support_z+.09)
    lifted = center + [0., 0., raise_m]
    across = np.r_[localization["receiver_xy"], lifted[2]]
    release = across.copy()
    release[2] = localization["receiver_floor"] + center[2] - support_z + .015
    retreat = release + [0., 0., .16]
    rotation = float(grasp["yaw"])
    grip = OPEN*(1.-_blend(t, 12., 12.5)+_blend(t, 35.25, 35.75))
    heading = rotation*_blend(t, 0., 5.)
    pad = np.broadcast_to(start, (len(t), 3)).copy()
    for begin, end, a, b in (
        (0., 5., start, above), (5.5, 11.1, above, center),
        (13.1, 15.8, center, lifted), (17.5, 31.75, lifted, across),
        (32.25, 34.5, across, release), (37.25, 40.35, release, retreat)
    ):
        pad += _blend(t, begin, end)[:, None] * (b-a)
    yaw = Rotation.from_euler("z", heading[:, None])
    positions = pad - yaw.apply(offset)
    velocity = np.gradient(positions, 1./HZ, axis=0)
    if (not np.isfinite(pad).all() or np.max(np.linalg.norm(np.diff(pad, axis=0), axis=1))*HZ > SPEED
            or abs(rotation) > np.pi/2+.02):
        raise grasp_safety.Refusal("outside_public_motion_limits")
    commands = np.column_stack((positions, velocity, heading, grip))
    return q, commands


def acquire(model, frame, base, localization, *, method="stable"):
    sensed, support = track(frame, localization)
    T = model.fk(arm=ARM)["gripper_tcp_link"]

    def reference(grasp):
        phase, commands = transfer(model, base, grasp, localization, support)
        yaw = commands[:, 6]
        tcp = commands[:, :3]+Rotation.from_euler("z", yaw[:, None]).apply(T[:3, 3])
        return cloud_execution.Pickup.from_reference(tcp, T[:3, :3], yaw, commands[:, 7], phase == 0)

    grasp, reason = cloud_execution._select(model, sensed, method, reference)
    require(grasp is not None, reason)
    phase, commands = transfer(model, base, grasp, localization, support)
    return (dict(grasp=grasp, measured_support_m=support, pixels=int(sensed["mask"].sum())),
            phase, commands, sensed["mask"])
