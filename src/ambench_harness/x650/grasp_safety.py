"""One measured-geometry gate for every parallel-jaw proposal.

Inputs are optical observations, calibrated robot volumes and a geometric
motion. There is no object identity, scene registry or outcome input here.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..tools.backends.geometry_search import (
    CLEARANCE_M as CLEARANCE, MIN_SIDE_PIXELS, SEARCH_STEP_M as STEP,
    _bilateral_support, _distal_samples, _hits, _inside,
)
from .evidence import _in_camera, _rays


RULE = "measured_gripper_sweep_v1"


class Refusal(ValueError):
    """A proposed motion cannot be certified from these measurements."""


def require(condition, reason):
    if not condition:
        raise Refusal(reason)


def tool_boxes(hand):
    """Open gripper, palm and wrist in the pad-midpoint coordinate system."""
    return np.concatenate((hand.fingers_open, hand.palm[None], hand.wrist[None])) + hand.tip_offset


def closing_boxes(hand):
    opened = tool_boxes(hand)
    closed = hand.fingers_closed + hand.tip_offset
    opened[:2, 0] = np.minimum(opened[:2, 0], closed[:, 0])
    opened[:2, 1] = np.maximum(opened[:2, 1], closed[:, 1])
    return opened


def capture_region(hand):
    a, b = tool_boxes(hand)[:2]
    low, high = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    low[1], high[1] = a[1, 1], b[0, 1]
    return np.array([low, high])


def sweep(boxes, start, stop):
    """Enclose a straight translation in a fixed orientation."""
    return boxes + np.array([np.minimum(start, stop), np.maximum(start, stop)])


@dataclass(frozen=True)
class Scene:
    # Current target evidence stays separate from all non-target obstacles.
    sensor: object
    hand: object
    target: np.ndarray
    obstacles: np.ndarray

    @classmethod
    def measured(cls, reading, hand):
        view = reading.view
        background = reading.scene[reading.keep & ~reading.target]
        obstacles = background @ view.optical_to_local.T + view.origin
        return cls(reading, hand, reading.points, obstacles)


def _support(target, gap, hand):
    # Edges must be visible *inside* the actual opposing pad footprint.
    # The full mask width or a fitted shape is insufficient.
    points = target[_inside(target, gap)]
    result = _bilateral_support(points, gap)
    require(result is not None, "no_opposing_support")
    width, pairs = result
    require(hand.aperture(-1.) + 2*CLEARANCE < width < hand.aperture(1.) - 2*CLEARANCE,
            "outside_aperture")
    low, high = np.min(points[:, 1]), np.max(points[:, 1])
    require(min(-low, high) > CLEARANCE, "one_sided_contact")
    # Reject a line of coincident pixels masquerading as two surfaces.
    for edge in (points[points[:, 1] <= low + STEP], points[points[:, 1] >= high - STEP]):
        require(len(edge) >= MIN_SIDE_PIXELS and np.max(np.ptp(edge[:, [0, 2]], axis=0)) >= STEP,
                "insufficient_contact_patch")
    return float(width), int(pairs), float(abs(low + high)/2)


def _finger_rays(center, axes, fingers):
    # Shift the sample origin to the proximal end of each pad. This tests
    # the whole final open finger, even when the inferred front is uncertain.
    front = np.array([fingers[:, 0, 0].min(), 0., 0.])
    return np.vstack(list(_distal_samples(center + axes @ front, axes, fingers-front)))


def check_pose(scene, center, axes, local, nearby):
    """Validate an end pose against points in candidate axes, origin at the TCP."""
    hand = scene.hand
    boxes = tool_boxes(hand)
    require(not _hits(local, boxes), "target_in_open_hand")
    width, pairs, error = _support(local, capture_region(hand), hand)
    require(not _hits(nearby, closing_boxes(hand)), "obstacle_in_closure")
    rays = _finger_rays(center, axes, boxes[:2])
    clear = _rays(scene.sensor, _in_camera(scene.sensor, rays))[0]
    require(clear.all(), "unknown_finger_volume")
    return dict(rule=RULE, support_source="measured_bilateral", contact_span_m=width,
                bilateral_pairs=pairs, center_error_m=error, clearance_m=CLEARANCE,
                sample_step_m=STEP, finger_samples=len(clear), unknown_samples=0)


def validate_motion(scene, tcp, rotations, closing, *, contact_center=None, contact_axes=None):
    """Certify the actual commanded wrist path up to the end of extraction.

    Subdivide at changes in heading. Every recorded segment is enclosed,
    with a conservative bound for the rotational sweep between samples.
    The camera can veto observed obstructions along the path. It cannot
    certify unseen space outside the distal check or the entire airframe.
    """
    p, r = np.asarray(tcp, float), np.asarray(rotations, float)
    n = len(p)
    if (n < 2 or p.shape != (n, 3) or r.shape != (n, 3, 3)
            or not np.isfinite(p).all() or not np.isfinite(r).all()
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(r), 1., atol=1e-6)
            or type(closing) is not int or not 0 <= closing <= n):
        raise ValueError("Invalid gripper sweep")
    if contact_center is not None or contact_axes is not None:
        require(closing < n and contact_center is not None and contact_axes is not None,
                "missing_closure")
        require(np.linalg.norm(p[closing]-contact_center) <= CLEARANCE and
                np.linalg.norm(r[closing]-contact_axes) <= 1.e-5, "command_changed_grasp")
    opened, closed = tool_boxes(scene.hand), closing_boxes(scene.hand)
    radius = np.linalg.norm(np.max(np.abs(closed), axis=1), axis=1)
    hand_radius = radius.max() + np.sqrt(3.)*CLEARANCE
    # Include the measured pose before the first reference. Filtering the
    # robot from depth does not guarantee that every first step is clear.
    p = np.vstack((scene.sensor.tcp[:3, 3], p))
    r = np.concatenate((scene.sensor.tcp[None, :3, :3], r))
    closing += 1
    lo = np.min(p, axis=0) - hand_radius
    hi = np.max(p, axis=0) + hand_radius
    obstacles = scene.obstacles[np.all((scene.obstacles >= lo) & (scene.obstacles <= hi), axis=1)]
    # Group adjacent, almost straight translations. Grouping can over-reject,
    # but never skip a measured intersection. The final block includes the
    # exact last sample. Check the closing pose in both passes.
    groups = 0
    for start, stop, volumes, target_blocked in (
            (0, min(closing, n), opened, True), (closing, n, closed, False)):
        if start > stop:
            continue
        i = start
        while i < stop:
            end = min(i+64, stop)
            angle = Rotation.from_matrix(r[i:end+1] @ r[i].T).magnitude()
            too_far = np.flatnonzero(angle*hand_radius > STEP)
            if len(too_far):
                end = i+max(1, int(too_far[0])-1)
            pad = (radius * np.max(angle[:end-i+1]))[:, None]
            delta = (p[i:end+1]-p[i]) @ r[i]
            bounds = volumes.copy()
            bounds[:, 0] += delta.min(axis=0)-pad
            bounds[:, 1] += delta.max(axis=0)+pad
            # Only the intended pad/target contact is exempt after closing.
            near = obstacles[np.all(np.abs(obstacles - p[i]) <=
                                    hand_radius + np.max(np.abs(p[i:end+1]-p[i]), axis=0), axis=1)]
            require(not _hits((near-p[i]) @ r[i], bounds), "obstacle_in_sweep")
            if target_blocked:
                require(not _hits((scene.target-p[i]) @ r[i], bounds), "target_in_approach")
            i = end
            groups += 1
    return dict(rule=RULE, checked_segments=n, enclosing_groups=groups,
                checked=["alignment", "entry", "closure", "extraction"] if closing <= n else ["observation_move"],
                unverified=["unseen_surfaces", "payload_sweep", "arm_and_airframe", "physical_contact"])
