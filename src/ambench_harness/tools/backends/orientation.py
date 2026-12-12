"""Equivalent wrist rolls of one grasp. Never rescore detector candidates."""
import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import ToolUnavailable


def rotations(frame, view, context, allow_flip=True):
    hand = context.gripper
    if getattr(hand, "wrist", None) is None:
        raise ToolUnavailable("missing_wrist_geometry")
    actual = Rotation.from_quat(np.roll(context.observation.pose[3:7], -1))
    result = []
    for flip in (False, True):
        if flip and not (allow_flip and hand.symmetric):
            continue
        axes = frame * [1., -1., -1.] if flip else frame
        angle = (actual.inv() * Rotation.from_matrix(view.optical_to_local @ axes)).magnitude()
        result.append((float(angle), flip, axes))
    return sorted(result, key=lambda item: item[0])


def observed_collision(local, target, hand, jaw, distance):
    from .geometry_search import _hits
    fingers = hand.fingers(jaw)
    boxes = np.concatenate((fingers, hand.palm[None], hand.wrist[None]))
    if _hits(local, boxes):
        return "open_gripper_collision"
    boxes[:, 0, 0] -= distance
    if _hits(local, boxes):
        return "approach_collision"
    shut = hand.fingers(-1.)
    sweep = np.stack((np.minimum(fingers[:, 0], shut[:, 0]),
                      np.maximum(fingers[:, 1], shut[:, 1])), axis=1)
    if _hits(local[~target], sweep):
        return "non_target_in_closing_sweep"


def select_roll(frame, view, context, target_mask, tip, jaw, allow_flip):
    from .grasp import cloud_from_view, PREGRASP_M, FAR_APPROACH_M, FAR_APPROACH_THRESHOLD_M
    if target_mask is None:
        raise ToolUnavailable("roll_check_requires_mask")
    scene, rows, cols = cloud_from_view(view)
    target = target_mask[rows, cols].astype(bool)
    if not target.any():
        raise ToolUnavailable("roll_check_missing_depth")
    if getattr(context, "execution", {}).get("self_filter") == "robot_geometry":
        from ..self_filter import scene_keep
        keep = scene_keep(scene, target, view, context, "roll_check")
        scene, target = scene[keep], target[keep]
    checks = context.diagnostics["roll_checks"] = []
    hand = context.gripper
    best = None
    for angle, flip, axes in rotations(frame, view, context, allow_flip):
        start = (context.observation.pose[:3] - view.origin) @ (view.optical_to_local @ axes)
        delta = start + hand.tip_offset - tip @ axes + [PREGRASP_M, 0., 0.]
        distance = PREGRASP_M + (FAR_APPROACH_M if np.linalg.norm(delta) > FAR_APPROACH_THRESHOLD_M else 0.)
        reason = observed_collision((scene-tip) @ axes, target, hand, jaw, distance)
        checks.append(dict(flipped=flip, rotation_rad=angle, rejected=reason))
        if not reason and best is None:
            best = axes, dict(antipodal_roll_flipped=flip, selected_rotation_from_current_rad=angle)
    if best is None:
        raise ToolUnavailable("no_feasible_roll_for_selected_grasp")
    return best
