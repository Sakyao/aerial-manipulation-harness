"""Search fingertip insertion along a fixed grasp frame using observed RGB-D."""

from collections import Counter
from itertools import product
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree
from ..self_filter import scene_keep, without_current_gripper  # re-export for previous callers

from ..contracts import ToolUnavailable
from ..gripper import CalibratedGripper
from .grasp import (
    FAR_APPROACH_M, FAR_APPROACH_THRESHOLD_M, PREGRASP_M, cloud_from_view, plan_ranked_grasps,
)

SEARCH_STEP_M = .005
# Numerical/measurement margin, also limits the minimum rejected penetration.
CLEARANCE_M = .001
# Bilateral evidence must agree within one sampling step along the finger.
MIN_SIDE_PIXELS = 3
INSERTION_RANKINGS = ("deepest", "support")


def insertion_ranking(options):
    mode = options.get("insertion_ranking", "deepest")
    if mode not in INSERTION_RANKINGS:
        raise ValueError("geometry.insertion_ranking must be deepest or support")
    return mode


def plan_geometry(args, context, *, generate, ranking="deepest"):
    target = args["target"]
    reading = context.target_observations[target]
    view = reading.view
    context.diagnostics.update(candidate_count=0, operation_point_mode="direct_grasp_pose")
    if reading.mask is None:
        raise ToolUnavailable("geometry_search_requires_target_mask")
    if not isinstance(context.gripper, CalibratedGripper):
        raise ToolUnavailable("geometry_search_requires_calibrated_gripper")
    started = monotonic()
    depth = view.depth
    foreground = reading.mask.astype(bool) & np.isfinite(depth) & (depth > 0)
    valid = np.isfinite(depth) & (depth > 0)
    raw = generate(view, foreground, valid)
    if not raw:
        raise ToolUnavailable("geometry_search_no_target_depth")
    grasp = raw[0]
    frame = grasp[3:12].reshape(3, 3)
    scene, rows, cols = cloud_from_view(view)
    target_mask = foreground[rows, cols]
    keep = scene_keep(scene, target_mask, view, context, "geometry")
    scene, target_mask = scene[keep], target_mask[keep]
    surface = grasp[:3]
    verify = getattr(context, "execution", {}).get("orientation") == "symmetric_feasible"
    from .orientation import rotations
    rolls = rotations(frame, view, context) if verify else [(None, False, frame)]
    checks, best = [], None
    for angle, flip, axes in rolls:
        tool_frame = view.optical_to_local @ axes
        initial_tip = (context.observation.pose[:3] - view.origin) @ tool_frame + context.gripper.tip_offset
        initial_tip -= surface @ axes
        detail = {}
        try:
            depth = search_insertion(scene, target_mask, view, surface, axes, context.gripper,
                                     initial_tip, detail, ranking=ranking, include_wrist=verify)
        except ToolUnavailable:
            checks.append(dict(flipped=flip, rotation_rad=angle, rejected=detail["candidate_rejections"]))
            continue
        checks.append(dict(flipped=flip, rotation_rad=angle, depth_m=depth))
        # Already sorted by angle, so depth ties keep the shorter rotation.
        candidate = next(c for c in detail["geometry_search"]["candidates"] if c["depth_m"] == depth)
        key = depth if ranking == "deepest" else (candidate["bilateral_pairs"], candidate["clearance_m"], -depth)
        if best is None or key > best[0]:
            best = (key, depth, axes, detail, angle, flip)
    if verify:
        context.diagnostics["roll_checks"] = checks
    if best is None:
        context.diagnostics.update(detail)
        raise ToolUnavailable("geometry_search_no_grasp")
    _, insertion, frame, detail, angle, flip = best
    context.diagnostics.update(detail)
    grasp = grasp.copy()
    grasp[3:12] = frame.ravel()
    grasp[:3] += insertion * frame[:, 0]
    steps = plan_ranked_grasps([grasp], view, context, context.landmarks[target].camera,
                              "geometry", monotonic() - started, predicts_width=False)
    if verify:
        context.diagnostics["selected_grasp"].update(
            antipodal_roll_flipped=flip, selected_rotation_from_current_rad=angle)
    from ..execution import record_reference
    record_reference(context.diagnostics["selected_grasp"], "geometry", context.gripper,
                     view, frame, surface, context.diagnostics)
    context.diagnostics["selected_grasp"].update(
        insertion_depth_m=insertion, surface_depth_m=float(surface[2]))
    return steps


def search_insertion(scene, target_mask, view, surface, frame, gripper, initial_tip, diagnostics,
                     *, ranking="deepest", include_wrist=False):
    """Rank only feasible insertions, with bilateral support required in either mode."""
    fingers = gripper.fingers(1.)
    palm = gripper.palm
    boxes = np.concatenate((fingers, palm[None]))
    if include_wrist:
        boxes = np.concatenate((boxes, gripper.wrist[None]))
    points = (scene - surface) @ frame
    # Limit the search to the usable finger length before the palm fronts out.
    contact = np.array([fingers[:, 0].max(axis=0), fingers[:, 1].min(axis=0)])
    contact[0, 1] = fingers[0, 1, 1]
    contact[1, 1] = fingers[1, 0, 1]
    contact[0, 0] = max(contact[0, 0], palm[1, 0])
    max_depth = float(contact[1, 0] - contact[0, 0])
    offsets = SEARCH_STEP_M * np.arange(1 + max(0, int(np.floor(max_depth / SEARCH_STEP_M))))
    # AABB pruning retains all points that can touch any swept link.
    lower = boxes[:, 0].min(axis=0) - [PREGRASP_M + FAR_APPROACH_M, 0, 0] - CLEARANCE_M
    upper = boxes[:, 1].max(axis=0) + [max(0., max_depth), 0, 0] + CLEARANCE_M
    local = np.all((points >= lower) & (points <= upper), axis=1)
    scene_local = points[local]
    target = points[target_mask]
    obstacles = points[local & ~target_mask]
    rejection = Counter()
    examined = []
    best_key, best_depth = None, None
    for depth in offsets:
        shift = np.array([depth, 0., 0.])
        full = boxes + shift
        pregrasp = shift - [PREGRASP_M, 0., 0.]
        far = np.linalg.norm(initial_tip - pregrasp) > FAR_APPROACH_THRESHOLD_M
        approach = PREGRASP_M + (FAR_APPROACH_M if far else 0.)
        if _hits(scene_local, full):
            reason = "open_gripper_collision"
        else:
            swept = full.copy()
            swept[:, 0, 0] -= approach
            reason = "approach_collision" if _hits(scene_local, swept) else None
        gap = contact + shift
        inside = target[_inside(target, gap)]
        clearance = _bilateral_support(inside, gap)
        if reason is None and clearance is None:
            reason = "insufficient_bilateral_support" if len(inside) else "no_target_in_capture_region"
        if reason is None:
            contact_width, pair_count = clearance
            q = gripper.command_for_aperture(contact_width)
            closing = gripper.fingers(q) + shift
            closing_sweep = np.stack((np.minimum(full[:2, 0], closing[:, 0]),
                                      np.maximum(full[:2, 1], closing[:, 1])), axis=1)
            if _hits(obstacles, closing_sweep):
                reason = "non_target_in_closing_sweep"
            elif not _observed_distal_clearance(view, surface, frame, full):
                reason = "unobserved_insertion_volume"
        if reason is not None:
            rejection[reason] += 1
            examined.append({"depth_m": float(depth), "rejected": reason})
            continue
        margin = _clearance(scene_local, full)
        if ranking == "support":
            key = (pair_count, margin, -float(depth))
        else:
            key = (float(depth), margin)
        examined.append({"depth_m": float(depth), "bilateral_pairs": pair_count,
                         "clearance_m": margin, "contact_span_m": contact_width,
                         "approach_distance_m": approach})
        if best_key is None or key > best_key:
            best_key, best_depth = key, float(depth)
    diagnostics.update(
        geometry_search={"asset": gripper.source, "step_m": SEARCH_STEP_M, "clearance_m": CLEARANCE_M,
                         "maximum_insertion_m": max_depth, "insertion_ranking": ranking,
                         "open_aperture_m": gripper.aperture(1.), "candidates": examined,
                         "open_finger_bounds_m": fingers.tolist(), "palm_bounds_m": palm.tolist(),
                         "rejections": dict(rejection)},
        candidate_rejections=dict(rejection), scene_points=len(scene), target_depth_samples=len(target))
    if best_depth is None:
        raise ToolUnavailable("geometry_search_no_grasp")
    return best_depth


def _inside(points, box):
    return np.all((points >= box[0]) & (points <= box[1]), axis=1)


def _hits(points, boxes):
    return any(_inside(points, box + np.array([[-CLEARANCE_M], [CLEARANCE_M]])).any() for box in boxes)


def _clearance(points, boxes):
    if not len(points):
        return SEARCH_STEP_M
    return float(min(np.linalg.norm(np.maximum(np.maximum(box[0] - points, points - box[1]), 0), axis=1).min()
                     for box in boxes))


def _bilateral_support(points, gap):
    # Lateral silhouette extrema are contact evidence, including on a flat
    # surface. Pair opposing bands only where their axial/vertical footprints
    # agree. No back surface or solid volume is reconstructed.
    if len(points) < 2 * MIN_SIDE_PIXELS:
        return None
    lo, hi = points[:, 1].min(), points[:, 1].max()
    middle = (gap[0, 1] + gap[1, 1]) / 2
    if not lo < middle - CLEARANCE_M < middle + CLEARANCE_M < hi:
        return None
    left = points[points[:, 1] <= lo + SEARCH_STEP_M]
    right = points[points[:, 1] >= hi - SEARCH_STEP_M]
    if min(len(left), len(right)) < MIN_SIDE_PIXELS:
        return None
    distance_lr = cKDTree(right[:, [0, 2]]).query(left[:, [0, 2]])[0]
    distance_rl = cKDTree(left[:, [0, 2]]).query(right[:, [0, 2]])[0]
    support = int(min(np.sum(distance_lr <= SEARCH_STEP_M), np.sum(distance_rl <= SEARCH_STEP_M)))
    if support < MIN_SIDE_PIXELS:
        return None
    # A symmetric close must reach both patches at approximately the same
    # aperture. A large displacement from the fixed grasp centre is unsupported.
    if abs((lo + hi) / 2 - middle) > SEARCH_STEP_M:
        return None
    return float(hi - lo), support


def _observed_distal_clearance(view, surface, frame, boxes):
    # Query the camera's free-space rays through the new insertion volume.
    # More proximal portions of the gripper can lie behind the wrist camera.
    # Only observed point intersections are checked along those portions.
    for bounds in boxes:
        lo, hi = bounds
        lo = lo.copy()
        lo[0] = max(0., lo[0])
        if hi[0] < lo[0]:
            continue
        grid = [np.linspace(a, b, max(2, int(np.ceil((b - a) / SEARCH_STEP_M)) + 1))
                for a, b in zip(lo, hi)]
        xyz = surface + np.array(list(product(*grid))) @ frame.T
        x, y, z = xyz.T
        fx, fy = view.intrinsic[0, 0], view.intrinsic[1, 1]
        if (z <= 0).any():
            return False
        col = np.rint(fx * x / z + view.intrinsic[0, 2]).astype(int)
        row = np.rint(fy * y / z + view.intrinsic[1, 2]).astype(int)
        height, width = view.depth.shape
        if ((row < 0) | (row >= height) | (col < 0) | (col >= width)).any():
            return False
        seen = view.depth[row, col]
        if not np.all(np.isfinite(seen) & (seen >= z + CLEARANCE_M)):
            return False
    return True
