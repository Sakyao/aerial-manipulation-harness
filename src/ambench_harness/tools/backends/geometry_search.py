"""Search fingertip insertion along a fixed grasp frame using observed RGB-D."""

from collections import Counter
from itertools import product
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..self_filter import scene_keep
from ..contracts import ToolUnavailable
from ..gripper import CalibratedGripper
from . import DEFAULT_GEOMETRY_PROFILE, GEOMETRY_PROFILES
from .grasp import (
    FAR_APPROACH_M, FAR_APPROACH_THRESHOLD_M, PREGRASP_M, cloud_from_view, plan_ranked_grasps,
)

SEARCH_STEP_M = .005
# Numerical/measurement margin, also limits the minimum rejected penetration.
CLEARANCE_M = .001
# Bilateral evidence must agree within one sampling step along the finger.
MIN_SIDE_PIXELS = 3


def rim_orientations(choices, view, context):
    """Try the measured hand attitude if it moves each inner pad by at most one search step."""
    angle, flip, _ = choices[0]
    # Rotating about the grasp centre displaces a point at half aperture by
    # aperture * sin(angle / 2). A near-normal approach need not rotate all
    # the way to a vertical frame. Still test its complete sweep and support.
    if angle <= 1.e-8 or context.gripper.aperture(1.) * np.sin(angle / 2) > SEARCH_STEP_M:
        return choices
    measured = Rotation.from_quat(np.roll(context.observation.pose[3:7], -1)).as_matrix()
    return [(0., flip, view.optical_to_local.T @ measured), *choices]


def plan_geometry(args, context, *, generate, profile=DEFAULT_GEOMETRY_PROFILE):
    if profile not in GEOMETRY_PROFILES:
        raise ValueError("Unknown Geometry Search profile")
    if profile == DEFAULT_GEOMETRY_PROFILE:
        return _observed_plan(args, context, generate)
    return _historical_plan(args, context, generate=generate, profile=profile)


def _observed_plan(args, context, generate):
    """Use only the selected mask, calibrated view, hand and measured pose."""
    from .grasp_safety import Sweep, distance_from_hand, observed_cloud, validate
    from .orientation import rotations
    from ..execution import record_reference

    target = args["target"]
    reading = context.target_observations[target]
    diag = context.diagnostics
    diag.update(geometry_profile=DEFAULT_GEOMETRY_PROFILE, candidate_count=0,
                operation_point_mode="direct_grasp_pose")
    validate(reading, context)
    view, hand = reading.view, context.gripper
    started = monotonic()
    valid = np.isfinite(view.depth) & (view.depth > 0)
    mask = np.asarray(reading.mask, bool)
    proposal = {}
    candidates = generate(view, mask & valid, valid, mask=mask, diagnostics=proposal)
    if not candidates:
        raise ToolUnavailable("geometry_search_no_target_depth")
    scene, labels = observed_cloud(reading, context)
    diag.update(scene_points=len(scene), target_depth_samples=int(labels.sum()))
    checks = diag["roll_checks"] = []
    winner, rejected = None, Counter()
    for index, grasp in enumerate(candidates):
        surface = grasp[:3]
        frame = grasp[3:12].reshape(3, 3)
        # Each proposal, including any interpolated plane, pays the same
        # collision margin and has the same opportunity to keep hand roll.
        choices = rim_orientations(rotations(frame, view, context), view, context)
        for angle, flip, axes in choices:
            sweep = Sweep.prepare(view, scene, labels, hand, 1., axes, surface)
            limit = float(sweep.contact[1, 0] - sweep.contact[0, 0])
            rows = []
            for step in range(1 + int(np.floor(limit / SEARCH_STEP_M))):
                depth = step * SEARCH_STEP_M
                tip = surface + depth * axes[:, 0]
                distance = distance_from_hand(context, view, axes, tip)
                reason, detail = sweep.inspect(depth, distance, support=True)
                row = dict(depth_m=depth, **detail)
                rows.append(row)
                if reason:
                    row["rejected"] = reason
                    rejected[reason] += 1
                    continue
                rank = (depth, -angle, detail["clearance_m"], detail["bilateral_pairs"])
                if winner is None or rank > winner[0]:
                    winner = (rank, index, tip, axes, flip, rows, limit, detail["contact_span_m"])
            checks.append(dict(anchor=index, flipped=flip, rotation_rad=angle,
                               accepted=sum("rejected" not in r for r in rows)))
    diag["candidate_rejections"] = dict(rejected)
    diag["anchor_sources"] = proposal.get("anchor_sources", [])
    if winner is None:
        raise ToolUnavailable("geometry_search_no_grasp")
    (insertion, negative_angle, _, _), index, tip, frame, flip, rows, limit, width = winner
    surface = candidates[index][:3]
    diag["geometry_search"] = dict(asset=hand.source, step_m=SEARCH_STEP_M, clearance_m=CLEARANCE_M,
                                    maximum_insertion_m=limit, insertion_ranking="deepest",
                                    checked_wrist=True, open_aperture_m=hand.aperture(1.),
                                    candidates=rows, rejections=dict(rejected))
    diag["geometry_anchor"] = proposal["anchor_sources"][index]
    grasp = np.r_[tip, frame.ravel(), 1., width]
    steps = plan_ranked_grasps([grasp], view, context, context.landmarks[target].camera,
                               "geometry", monotonic() - started, predicts_width=False)
    diag["candidate_count"] = len(candidates)
    selected = diag["selected_grasp"]
    record_reference(selected, "geometry", hand, view, frame, surface, diag)
    selected.update(insertion_depth_m=insertion, surface_depth_m=float(surface[2]),
                    anchor_index=index, antipodal_roll_flipped=flip,
                    selected_rotation_from_current_rad=-negative_angle)
    return steps


def _historical_plan(args, context, *, generate, profile):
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
    mask = reading.mask.astype(bool)
    valid = np.isfinite(depth) & (depth > 0)
    foreground = mask & valid
    context.diagnostics["geometry_profile"] = profile
    extra = dict(mask=mask, diagnostics=context.diagnostics) if profile != "legacy" else {}
    raw = generate(view, foreground, valid, **extra)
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
    # PCA axes have arbitrary signs. Only propose an extra roll if the symmetric
    # hand would turn less. Check the wrist as well for every new orientation.
    check_rim = context.diagnostics.get("geometry_anchor") == "planar_rim"
    rolls = [(None, False, frame)]
    if verify or profile == "rim-nearest":
        choices = rotations(frame, view, context)
        if verify or choices[0][1] or check_rim:
            rolls = choices
        if check_rim and profile == "rim-nearest":
            rolls = rim_orientations(choices, view, context)
    checks, best = [], None
    for angle, flip, axes in rolls:
        tool_frame = view.optical_to_local @ axes
        initial_tip = (context.observation.pose[:3] - view.origin) @ tool_frame + context.gripper.tip_offset
        initial_tip -= surface @ axes
        detail = {}
        try:
            depth = search_insertion(scene, target_mask, view, surface, axes, context.gripper,
                                     initial_tip, detail, include_wrist=angle is not None or check_rim,
                                     overtravel_m=SEARCH_STEP_M if check_rim else 0.)
        except ToolUnavailable:
            checks.append(dict(flipped=flip, rotation_rad=angle, rejected=detail["candidate_rejections"]))
            continue
        checks.append(dict(flipped=flip, rotation_rad=angle, depth_m=depth))
        # Already sorted by angle, so depth ties keep the shorter rotation.
        if best is None or depth > best[0]:
            best = (depth, axes, detail, angle, flip)
    if rolls[0][0] is not None:
        context.diagnostics["roll_checks"] = checks
    if best is None:
        context.diagnostics.update(detail)
        raise ToolUnavailable("geometry_search_no_grasp")
    insertion, frame, detail, angle, flip = best
    context.diagnostics.update(detail)
    grasp = grasp.copy()
    grasp[3:12] = frame.ravel()
    grasp[:3] += insertion * frame[:, 0]
    steps = plan_ranked_grasps([grasp], view, context, context.landmarks[target].camera,
                              "geometry", monotonic() - started, predicts_width=False)
    if angle is not None:
        context.diagnostics["selected_grasp"].update(
            antipodal_roll_flipped=flip, selected_rotation_from_current_rad=angle)
        if check_rim:
            context.diagnostics["selected_grasp"]["retained_wrist_attitude"] = angle == 0.
    from ..execution import record_reference
    record_reference(context.diagnostics["selected_grasp"], "geometry", context.gripper,
                     view, frame, surface, context.diagnostics)
    context.diagnostics["selected_grasp"].update(
        insertion_depth_m=insertion, surface_depth_m=float(surface[2]))
    return steps


def search_insertion(scene, target_mask, view, surface, frame, gripper, initial_tip, diagnostics,
                     *, include_wrist=False, overtravel_m=0., previous_cloud=None, visibility=None):
    """Select the deepest feasible insertion with bilateral support."""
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
    # A rim anchor is interpolated over empty space. Reserve one extra axial
    # step for tracking error, without extending the finger contact evidence.
    boxes[:, 1, 0] += overtravel_m
    offsets = SEARCH_STEP_M * np.arange(1 + max(0, int(np.floor(max_depth / SEARCH_STEP_M))))
    # AABB pruning retains all points that can touch any swept link.
    lower = boxes[:, 0].min(axis=0) - [PREGRASP_M + FAR_APPROACH_M, 0, 0] - CLEARANCE_M
    upper = boxes[:, 1].max(axis=0) + [max(0., max_depth), 0, 0] + CLEARANCE_M
    local = np.all((points >= lower) & (points <= upper), axis=1)
    scene_local = points[local]
    target = points[target_mask]
    obstacles = points[local & ~target_mask]
    # A registered earlier view may veto an insertion. Bilateral support must
    # still come from the current observation alone, even for identical views.
    prior, prior_obstacles = None, None
    if previous_cloud is not None:
        other, labels = previous_cloud
        old = (other - surface) @ frame
        nearby = np.all((old >= lower) & (old <= upper), axis=1)
        prior, prior_obstacles = old[nearby], old[nearby & ~labels]

    def collision(current, previous, volume):
        if _hits(current, volume):
            return "current"
        if previous is not None and _hits(previous, volume):
            return "previous"
        return None

    rejection = Counter()
    examined = []
    best_depth = None
    for depth in offsets:
        shift = np.array([depth, 0., 0.])
        full = boxes + shift
        pregrasp = shift - [PREGRASP_M, 0., 0.]
        far = np.linalg.norm(initial_tip - pregrasp) > FAR_APPROACH_THRESHOLD_M
        approach = PREGRASP_M + (FAR_APPROACH_M if far else 0.)
        evidence = {}
        source = collision(scene_local, prior, full)
        if source:
            reason = "open_gripper_collision"
        else:
            swept = full.copy()
            swept[:, 0, 0] -= approach
            source = collision(scene_local, prior, swept)
            reason = "approach_collision" if source else None
        gap = contact + shift
        inside = target[_inside(target, gap)]
        clearance = _bilateral_support(inside, gap)
        if reason is None and clearance is None:
            reason = "insufficient_bilateral_support" if len(inside) else "no_target_in_capture_region"
        if reason is None:
            contact_width, pair_count = clearance
            q = gripper.command_for_aperture(contact_width)
            closing = gripper.fingers(q) + shift
            closing[:, 1, 0] += overtravel_m
            closing_sweep = np.stack((np.minimum(full[:2, 0], closing[:, 0]),
                                      np.maximum(full[:2, 1], closing[:, 1])), axis=1)
            source = collision(obstacles, prior_obstacles, closing_sweep)
            if source:
                reason = "non_target_in_closing_sweep"
            elif visibility is not None:
                evidence = visibility(np.vstack(list(_distal_samples(surface, frame, full))))
                if evidence["state"] != "observed_clear":
                    reason = "unobserved_insertion_volume"
            elif not _observed_distal_clearance(view, surface, frame, full):
                reason = "unobserved_insertion_volume"
        row = {"depth_m": float(depth)}
        if visibility is not None:
            if source:
                evidence = dict(state="confirmed_collision", source=source)
            row["evidence"] = evidence or dict(state="unknown", reason=reason)
        examined.append(row)
        if reason is not None:
            rejection[reason] += 1
            row["rejected"] = reason
            continue
        margin = _clearance(scene_local, full)
        if prior is not None and len(prior):
            margin = min(margin, _clearance(prior, full))
        row.update(bilateral_pairs=pair_count, clearance_m=margin, contact_span_m=contact_width,
                   approach_distance_m=approach)
        if best_depth is None or depth > best_depth:
            best_depth = float(depth)
    diagnostics.update(
        geometry_search={"asset": gripper.source, "step_m": SEARCH_STEP_M, "clearance_m": CLEARANCE_M,
                         "overtravel_m": overtravel_m,
                         "maximum_insertion_m": max_depth, "insertion_ranking": "deepest",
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


def _distal_samples(surface, frame, boxes):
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
        yield surface + np.array(list(product(*grid))) @ frame.T


def _observed_distal_clearance(view, surface, frame, boxes):
    for xyz in _distal_samples(surface, frame, boxes):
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
