"""Observed local gripper clearance for registered parallel-jaw backends.

Coordinates are camera metres. Scene points are the *full* valid depth cloud,
not just the masked target. This guards the straight pregrasp and closure.
It does not certify an unobserved transit, arm, base, or rotor trajectory.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import ToolUnavailable
from ..gripper import CalibratedGripper
from ..self_filter import scene_keep
from .grasp import PREGRASP_M, FAR_APPROACH_M, FAR_APPROACH_THRESHOLD_M, cloud_from_view


def validate(reading, context):
    """Validate before any candidate is generated or any motion dispatched."""
    hand = context.gripper
    if not isinstance(hand, CalibratedGripper):
        raise ToolUnavailable("grasp_requires_calibrated_gripper")
    if hand.wrist is None:
        raise ToolUnavailable("missing_wrist_geometry")
    for bounds, shape in ((hand.wrist, (2, 3)), (hand.palm, (2, 3)),
                          (hand.fingers_open, (2, 2, 3)), (hand.fingers_closed, (2, 2, 3))):
        if (np.shape(bounds) != shape or not np.isfinite(bounds).all()
                or not np.all(bounds[..., 1, :] > bounds[..., 0, :])):
            raise ToolUnavailable("invalid_gripper_geometry")
    if (np.shape(hand.tip_offset) != (3,) or not np.isfinite(hand.tip_offset).all()
            or not hand.open_width > hand.closed_width or not hand.aperture(1.) > hand.aperture(-1.)):
        raise ToolUnavailable("invalid_gripper_geometry")
    if reading.mask is None:
        raise ToolUnavailable("grasp_safety_requires_target_mask")
    view = reading.view
    mask = np.asarray(reading.mask)
    if (not isinstance(view.depth, np.ndarray) or view.depth.ndim != 2
            or view.depth.dtype.kind not in "fiu" or mask.shape != view.depth.shape
            or mask.dtype.kind not in "biuf" or not np.isin(mask, (0, 1, 255)).all()):
        raise ToolUnavailable("grasp_invalid_depth_or_mask")
    k, axes, origin = view.intrinsic, view.optical_to_local, view.origin
    if (np.shape(k) != (3, 3) or np.shape(axes) != (3, 3) or np.shape(origin) != (3,)
            or not np.isfinite(k).all() or not np.isfinite(origin).all()
            or not np.isfinite(axes).all() or min(k[0, 0], k[1, 1]) <= 0.
            or not np.allclose(k[2], [0., 0., 1.]) or not np.allclose([k[0, 1], k[1, 0]], 0.)
            or np.linalg.det(axes) <= 0. or not np.allclose(axes.T @ axes, np.eye(3), atol=1.e-5)):
        raise ToolUnavailable("grasp_invalid_camera")
    for state in (context.observation, getattr(reading, "captured_robot", None)):
        if state is None:
            continue
        pose = np.asarray(state.pose)
        if (pose.shape not in ((7,), (8,)) or not np.isfinite(pose).all()
                or abs(np.linalg.norm(pose[3:7])-1.) > 1.e-4 or not np.isfinite(state.jaw_width)):
            raise ToolUnavailable("grasp_invalid_robot_state")


def observed_cloud(reading, context):
    view = reading.view
    scene, rows, cols = cloud_from_view(view)
    target = np.asarray(reading.mask, bool)[rows, cols]
    if not target.any():
        raise ToolUnavailable("grasp_safety_missing_target_depth")
    keep = scene_keep(scene, target, view, context, "safety")
    return scene[keep], target[keep]


def bounds(hand, jaw):
    """Visible gripper geometry, inner pad overlap and full commanded closure."""
    fingers = hand.fingers(jaw)
    boxes = np.concatenate((fingers, hand.palm[None], hand.wrist[None]))
    contact = np.stack((fingers[:, 0].max(axis=0), fingers[:, 1].min(axis=0)))
    contact[:, 1] = [fingers[0, 1, 1], fingers[1, 0, 1]]
    contact[0, 0] = max(contact[0, 0], hand.palm[1, 0])
    if hand.band is not None:
        pad = np.asarray(hand.band) - hand.tip_offset[0]
        contact[0, 0] = max(contact[0, 0], pad[0])
        contact[1, 0] = min(contact[1, 0], pad[1])
    if np.any(contact[1] <= contact[0]):
        raise ToolUnavailable("grasp_no_usable_pad_overlap")
    closed = hand.fingers(-1.)
    sweep = np.stack((np.minimum(fingers[:, 0], closed[:, 0]),
                      np.maximum(fingers[:, 1], closed[:, 1])), axis=1)
    return boxes, contact, sweep


def distance_from_hand(context, view, frame, tip):
    tip_local = view.origin + view.optical_to_local @ tip
    offset = context.gripper.tip_offset + [PREGRASP_M, 0., 0.]
    pregrasp = tip_local - view.optical_to_local @ frame @ offset
    distance = np.linalg.norm(context.observation.pose[:3] - pregrasp)
    return PREGRASP_M + (FAR_APPROACH_M if distance > FAR_APPROACH_THRESHOLD_M else 0.)


@dataclass
class Sweep:
    """Prune only against the union of possible envelopes for this one orientation."""
    view: object
    surface: np.ndarray
    frame: np.ndarray
    boxes: np.ndarray
    contact: np.ndarray
    closure: np.ndarray
    local: np.ndarray
    target: np.ndarray

    @classmethod
    def prepare(cls, view, scene, target, hand, jaw, frame, surface):
        from .geometry_search import CLEARANCE_M

        boxes, contact, closure = bounds(hand, jaw)
        local = (scene - surface) @ frame
        depth = contact[1, 0] - contact[0, 0]
        lower = boxes[:, 0].min(axis=0) - [PREGRASP_M + FAR_APPROACH_M, 0., 0.] - CLEARANCE_M
        upper = boxes[:, 1].max(axis=0) + [depth, 0., 0.] + CLEARANCE_M
        near = ((local >= lower) & (local <= upper)).all(axis=1)
        return cls(view, surface, frame, boxes, contact, closure, local[near], target[near])

    def inspect(self, depth, distance, *, support=False):
        """Return a refusal or verified local clearance plus diagnostic evidence."""
        from .geometry_search import _bilateral_support, _clearance, _hits, _inside, _observed_distal_clearance

        offset = np.array([depth, 0., 0.])
        boxes = self.boxes + offset
        if _hits(self.local, boxes):
            return "open_gripper_collision", {}
        swept = boxes.copy()
        swept[:, 0, 0] -= distance
        if _hits(self.local, swept):
            return "approach_collision", {}
        if _hits(self.local[~self.target], self.closure + offset):
            return "non_target_in_closing_sweep", {}
        gap = self.contact + offset
        # Coordinate roundoff in the TCP -> camera round trip is not extra clearance.
        points = self.local[self.target & _inside(self.local, gap + np.array([[-1.e-9], [1.e-9]]))]
        if not len(points):
            return "no_target_in_capture_region", {}
        evidence = {}
        if support:
            pair = _bilateral_support(points, gap)
            if pair is None:
                return "insufficient_bilateral_support", {}
            evidence.update(contact_span_m=pair[0], bilateral_pairs=pair[1])
        # The first observed surface *between the pads* anchors the ray tests,
        # even when the proposal came from a detector with no surface anchor.
        front = float(points[:, 0].min())
        face = self.surface + front * self.frame[:, 0]
        if not _observed_distal_clearance(self.view, face, self.frame, boxes - [front, 0., 0.]):
            return "unobserved_insertion_volume", {}
        evidence.update(clearance_m=_clearance(self.local, boxes), approach_distance_m=distance,
                        observed_face_camera_m=face.tolist())
        return None, evidence


def verify_steps(steps, reading, context, *, selected=None):
    """Check the actual selected pose for every registered detector before dispatch."""
    if len(steps) < 3 or steps[-2].phase != "dock" or steps[-1].phase != "close":
        raise ToolUnavailable("grasp_safety_missing_dock")
    goal = steps[-2].goal
    if (not np.isfinite(goal).all() or abs(np.linalg.norm(goal[3:7])-1.) > 1.e-5
            or not -1. <= goal[-1] <= 1. or not np.array_equal(goal[:7], steps[-1].goal[:7])
            or steps[-1].goal[-1] != -1.):
        raise ToolUnavailable("grasp_safety_invalid_dock")
    view = reading.view
    pose = Rotation.from_quat(np.roll(goal[3:7], -1)).as_matrix()
    frame = view.optical_to_local.T @ pose
    tip = view.optical_to_local.T @ (goal[:3] - view.origin + pose @ context.gripper.tip_offset)
    scene, target = observed_cloud(reading, context)
    sweep = Sweep.prepare(view, scene, target, context.gripper, goal[-1], frame, tip)
    distance = distance_from_hand(context, view, frame, tip)
    reason, detail = sweep.inspect(0., distance)
    state = ("observed_clear" if reason is None else
             "unknown" if reason in ("unobserved_insertion_volume", "no_target_in_capture_region")
             else "confirmed_collision")
    context.diagnostics["grasp_safety"] = dict(state=state, reason=reason, **detail)
    if reason:
        raise ToolUnavailable("grasp_safety_" + reason)
    if selected is not None and context.gripper.band is not None:
        # The same measured target surface anchors the final insertion check,
        # irrespective of whether a detector predicts a pixel, tip, or 6D pose.
        keys = ("surface_local_m", "planned_tip_insertion_m", "planned_pad_insertion_m")
        if any(k in selected for k in keys):
            context.diagnostics["proposal_reference"] = {k: selected[k] for k in keys if k in selected}
        surface = view.origin + view.optical_to_local @ np.asarray(detail["observed_face_camera_m"])
        offset = float((goal[:3]-surface) @ pose[:, 0])
        selected.update(surface_local_m=surface.tolist(),
                        planned_tip_insertion_m=offset+context.gripper.front,
                        planned_pad_insertion_m=offset+context.gripper.center)
