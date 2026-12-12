"""Shared grasp candidate validation, ranking and motion."""

from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import GraspStep, ToolUnavailable
from ..execution import execution_target, record_reference
from ..gripper import CalibratedGripper
from .._native import has_target


PREGRASP_M = .065
FAR_APPROACH_M = .175
FAR_APPROACH_THRESHOLD_M = .27


def cloud_from_view(view):
    depth = view.depth
    row, col = np.where(np.isfinite(depth) & (depth > 0))
    z = depth[row, col]
    intrinsic = view.intrinsic
    return np.c_[(col - intrinsic[0, 2]) * z / intrinsic[0, 0],
                 (row - intrinsic[1, 2]) * z / intrinsic[1, 1], z], row, col


def require_target_depth(scene_points, foreground, context):
    target_points = scene_points[foreground]
    context.diagnostics.update(operation_point_mode="direct_grasp_pose",
                               scene_points=len(scene_points), target_depth_samples=len(target_points))
    if not len(target_points):
        raise ToolUnavailable("no_target_depth")
    return target_points


def check_compensated_pose(view, mask, hand, tip, frame, diagnostics):
    """Reject observed environment points strictly inside the final open hand."""
    if mask is None or not getattr(hand, "hulls", ()):
        raise ToolUnavailable("compensated_pose_requires_mask_and_colliders")
    cloud, rows, cols = cloud_from_view(view)
    local = (cloud[~mask[rows, cols].astype(bool)] - tip) @ frame
    counts = []
    for box, planes in zip((*hand.fingers_open, hand.palm), hand.hulls, strict=True):
        points = local[np.all((local > box[0]) & (local < box[1]), axis=1)] - box[0]
        inside = sum(int(np.all(block @ planes[:, :3].T + planes[:, 3] < -1e-7, axis=1).sum())
                     for block in np.array_split(points, 1 + len(points) // 512))
        counts.append(inside)
    diagnostics["compensated_environment_hits"] = counts
    if any(counts):
        raise ToolUnavailable("compensated_pose_environment_collision")


def plan_ranked_grasps(raw, view, context, camera, backend, elapsed, *,
                       predicts_width=True, adjust_tip=None, preshape=False, antipodal_roll=False,
                       target_mask=None, allow_flip=None):
    """Validate score-ordered camera-frame rows before building one physical attempt.

    Columns are XYZ in metres, a row-major 3x3 rotation, score and width in
    metres (NaN when absent). Width gating and jaw preshaping are independent.
    """
    context.diagnostics.update(candidate_count=len(raw), candidate_generation_wall_s=elapsed)
    rejected = Counter()
    rejected_widths = []
    for rank, idx in enumerate(sorted(range(len(raw)), key=lambda i: raw[i][12], reverse=True), start=1):
        grasp = raw[idx]
        can_flip = antipodal_roll and (allow_flip is None or bool(allow_flip[idx]))
        if not np.isfinite(grasp[:13]).all():
            rejected["nonfinite_pose_or_score"] += 1
            continue
        frame = grasp[3:12].reshape(3, 3)
        if not np.allclose(frame.T @ frame, np.eye(3), atol=0.02) or np.linalg.det(frame) <= 0:
            rejected["invalid_rotation"] += 1
            continue
        if preshape and not isinstance(context.gripper, CalibratedGripper):
            raise ToolUnavailable("ggcnn_requires_calibrated_gripper")
        if preshape and not np.isfinite(grasp[13]):
            rejected["nonfinite_width"] += 1
            continue
        if predicts_width:
            width = grasp[13]
            if not np.isfinite(width):
                rejected["nonfinite_width"] += 1
                continue
            limits = (context.gripper.closed_width, context.gripper.open_width)
            if backend == "gpd" and isinstance(context.diagnostics.get("gpd_hand_geometry"), dict):
                limits = (context.gripper.aperture(-1.), context.gripper.aperture(1.))
            if not limits[0] <= width <= limits[1]:
                rejected["width_outside_gripper_limits"] += 1
                rejected_widths.append(float(width))
                continue
        roll = {}
        check_roll = getattr(context, "execution", {}).get("orientation") == "symmetric_feasible"
        if can_flip and not check_roll:
            frame, roll = nearest_antipodal_frame(frame, view, context.observation.pose[3:7])
        surface = grasp[:3]
        tip = adjust_tip(surface, frame, grasp[13]) if adjust_tip is not None else surface
        options = getattr(context, "execution", {})
        tip = execution_target(backend, tip, frame, context.gripper, options)
        jaw = context.gripper.command_for_aperture(float(grasp[13])) if preshape else 1.
        if check_roll and backend != "geometry":
            from .orientation import select_roll
            frame, roll = select_roll(frame, view, context, target_mask, tip, jaw,
                                      backend != "graspgen" or can_flip)
        joint_sum = (context.gripper.closed_width
                     + (jaw + 1.) / 2 * (context.gripper.open_width - context.gripper.closed_width))
        if backend == "grconvnet_v2" and options.get("planar_reference") == "contact_center":
            context.diagnostics["compensated_pose"] = dict(tip_camera_m=tip.tolist(),
                                                         rotation_camera=frame.tolist())
            if options.get("grconvnet_collision") == "reject":
                check_compensated_pose(view, target_mask, context.gripper, tip, frame, context.diagnostics)
        steps = grasp_steps(tip, frame, view, context, jaw=jaw, preshape_joint_sum=joint_sum if preshape else None)
        grasp_info = {
            "detector_rank": rank,
            "initial_quat_wxyz": np.asarray(context.observation.pose[3:7]).tolist(),
            "score": float(grasp[12]),
            "predicted_width_m": float(grasp[13]) if np.isfinite(grasp[13]) else None,
            "camera": camera,
            "tip_camera_m": tip.tolist(),
            "rotation_camera": frame.tolist(),
            "ee_goal_local": steps[-1].goal.tolist(),
            "pregrasp_jaw_command": jaw,
            "pregrasp_joint_sum_target_m": float(joint_sum),
            "pregrasp_aperture_target_m": (context.gripper.aperture(jaw)
                                          if isinstance(context.gripper, CalibratedGripper) else float(joint_sum)),
            "close_jaw_command": -1.,
            **roll,
        }
        if np.linalg.norm(grasp_info["initial_quat_wxyz"]) > 1e-8:
            grasp_info.setdefault("selected_rotation_from_current_rad", float((
                Rotation.from_quat(np.roll(grasp_info["initial_quat_wxyz"], -1)).inv()
                * Rotation.from_quat(np.roll(steps[-1].goal[3:7], -1))).magnitude()))
        else:
            del grasp_info["initial_quat_wxyz"]
        if adjust_tip is not None:
            grasp_info["surface_depth_m"] = float(surface[2])
            grasp_info["insertion_depth_m"] = float((tip - surface) @ frame[:, 0])
        record_reference(grasp_info, backend, context.gripper, view, frame, surface, context.diagnostics)
        context.diagnostics["selected_grasp"] = grasp_info
        context.diagnostics["preclose_waypoints"] = len(steps) - 1
        return steps
    if rejected:
        context.diagnostics["candidate_rejections"] = dict(rejected)
    if rejected_widths:
        context.diagnostics["rejected_width_range_m"] = [min(rejected_widths), max(rejected_widths)]
        context.diagnostics["gripper_width_limits_m"] = list(map(float, limits))
    raise ToolUnavailable(f"no_compatible_{backend}_grasp")


def nearest_antipodal_frame(frame, view, current_quat):
    """Choose the shortest rotation among two equivalent parallel-jaw axes."""
    current = Rotation.from_quat(np.roll(current_quat, -1))
    relative = current.inv() * Rotation.from_matrix(view.optical_to_local @ frame)
    alternative = relative * Rotation.from_rotvec([np.pi, 0., 0.])
    original_angle = float(relative.magnitude())
    flipped_angle = float(alternative.magnitude())
    flip = flipped_angle < original_angle
    chosen = frame * [1., -1., -1.] if flip else frame
    return chosen, {
        "antipodal_roll_flipped": flip,
        "original_rotation_from_current_rad": original_angle,
        "selected_rotation_from_current_rad": min(original_angle, flipped_angle),
    }


def grasp_steps(tip, frame, view, context, *, jaw=1., preshape_joint_sum=None):
    rotation = Rotation.from_matrix(view.optical_to_local @ frame)
    position = view.origin + view.optical_to_local @ tip - rotation.apply(context.gripper.tip_offset)
    quat = np.roll(rotation.as_quat(), 1)
    forward = rotation.apply([1., 0., 0.])
    pregrasp = position - PREGRASP_M * forward
    steps = []
    if preshape_joint_sum is not None:
        pose = context.observation.pose[:7]
        steps.append(GraspStep(np.r_[pose, jaw], .25, phase="preshape", jaw_joint_sum_m=preshape_joint_sum))
    if np.linalg.norm(context.observation.pose[:3] - pregrasp) > FAR_APPROACH_THRESHOLD_M:
        steps.append(GraspStep(np.r_[pregrasp - FAR_APPROACH_M * forward, quat, jaw], .48, tolerance=.045))
    from ..contact_guard import DOCK_SPEED
    guarded = getattr(context, "execution", {}).get("approach") == "force_guarded"
    steps.extend((
        GraspStep(np.r_[pregrasp, quat, jaw], .25),
        GraspStep(np.r_[position, quat, jaw], DOCK_SPEED if guarded else .13, tolerance=.016, phase="dock"),
        GraspStep(np.r_[position, quat, -1.], .13, tolerance=.022, hold_seconds=.38, phase="close"),
    ))
    return steps


def register_grasp_backend(registry, name, description, plan):
    registry.register("grasp_pose", name, description, plan,
                      available=lambda args, ctx: not ctx.holding and has_target(args, ctx)
                      and args["target"] in ctx.target_observations)
