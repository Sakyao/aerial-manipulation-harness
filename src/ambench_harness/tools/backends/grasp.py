"""Shared grasp candidate validation, ranking and motion."""

from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import Step, ToolUnavailable
from .._native import has_target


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


def plan_ranked_grasps(raw, view, context, camera, backend, elapsed, *,
                       predicts_width=True, adjust_tip=None):
    """Apply the same score ordering, gripper check and motion to each pose backend."""
    context.diagnostics.update(candidate_count=len(raw), candidate_generation_wall_s=elapsed)
    rejected = Counter()
    rejected_widths = []
    for rank, grasp in enumerate(sorted(raw, key=lambda entry: entry[12], reverse=True), start=1):
        if not np.isfinite(grasp[:13]).all():
            rejected["nonfinite_pose_or_score"] += 1
            continue
        frame = grasp[3:12].reshape(3, 3)
        if not np.allclose(frame.T @ frame, np.eye(3), atol=0.02) or np.linalg.det(frame) <= 0:
            rejected["invalid_rotation"] += 1
            continue
        if predicts_width:
            width = grasp[13]
            if not np.isfinite(width):
                rejected["nonfinite_width"] += 1
                continue
            if not context.gripper.closed_width <= width <= context.gripper.open_width:
                rejected["width_outside_gripper_limits"] += 1
                rejected_widths.append(float(width))
                continue
        surface = grasp[:3]
        tip = adjust_tip(surface, frame, grasp[13]) if adjust_tip is not None else surface
        steps = grasp_steps(tip, frame, view, context)
        grasp_info = {
            "detector_rank": rank,
            "score": float(grasp[12]),
            "predicted_width_m": float(grasp[13]) if np.isfinite(grasp[13]) else None,
            "camera": camera,
            "tip_camera_m": tip.tolist(),
            "rotation_camera": frame.tolist(),
            "ee_goal_local": steps[-1].goal.tolist(),
        }
        if adjust_tip is not None:
            grasp_info["surface_depth_m"] = float(surface[2])
            grasp_info["insertion_depth_m"] = float((tip - surface) @ frame[:, 0])
        context.diagnostics["selected_grasp"] = grasp_info
        context.diagnostics["preclose_waypoints"] = len(steps) - 1
        return steps
    if rejected:
        context.diagnostics["candidate_rejections"] = dict(rejected)
    if rejected_widths:
        context.diagnostics["rejected_width_range_m"] = [min(rejected_widths), max(rejected_widths)]
        context.diagnostics["gripper_width_limits_m"] = [
            float(context.gripper.closed_width), float(context.gripper.open_width)
        ]
    raise ToolUnavailable(f"no_compatible_{backend}_grasp")


def grasp_steps(tip, frame, view, context):
    rotation = Rotation.from_matrix(view.optical_to_local @ frame)
    position = view.origin + view.optical_to_local @ tip - rotation.apply(context.gripper.tip_offset)
    quat = np.roll(rotation.as_quat(), 1)
    forward = rotation.apply([1., 0., 0.])
    pregrasp = position - 0.065 * forward
    steps = []
    if np.linalg.norm(context.observation.pose[:3] - pregrasp) > 0.27:
        steps.append(Step(np.r_[pregrasp - 0.175 * forward, quat, 1.], 0.48, tolerance=0.045))
    steps.extend((
        Step(np.r_[pregrasp, quat, 1.], 0.25),
        Step(np.r_[position, quat, 1.], 0.13, tolerance=0.016),
        Step(np.r_[position, quat, -1.], 0.13, tolerance=0.022, hold_seconds=0.38),
    ))
    return steps


def register_grasp_backend(registry, name, description, plan):
    registry.register("grasp_pose", name, description, plan,
                      available=lambda args, ctx: not ctx.holding and has_target(args, ctx)
                      and args["target"] in ctx.target_observations)
