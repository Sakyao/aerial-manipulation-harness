"""Shared depth-image preparation and camera-to-grasp projection."""

from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from time import monotonic

import numpy as np

from ..contracts import ToolUnavailable
from .grasp import plan_ranked_grasps, register_grasp_backend

# The depth methods predict an in-plane grasp. Approach along the camera ray axis.
_APPROACH = np.array([0., 0., 1.])


def plan_depth_grasp(args, context, name, generate, *, predicts_width=True,
                     preshape=False, crop_mode=None, trace_dir=None):
    target = args["target"]
    reading = context.target_observations[target]
    landmark = context.landmarks[target]
    started = monotonic()
    depth = reading.view.depth
    if reading.mask is None:
        foreground = np.zeros(depth.shape, dtype=bool)
        x0, y0, x1, y1 = landmark.box
        foreground[y0:y1, x0:x1] = True
    else:
        foreground = reading.mask.astype(bool)
    valid = np.isfinite(depth) & (depth > 0)
    # The crop uses the full instance; only valid depth contributes 3D points.
    target_mask = foreground
    foreground = target_mask & valid
    context.diagnostics.update(operation_point_mode="direct_grasp_pose",
                               scene_points=int(valid.sum()), target_depth_samples=int(foreground.sum()))
    if crop_mode is not None:
        diagnostics = context.diagnostics["planar_grasp"] = {
            "crop_mode": crop_mode, "target_source": "mask" if reading.mask is not None else "landmark_box",
            "first_candidate": False, "first_target_owned": False,
        }
        if crop_mode == "target_center" and reading.mask is None:
            raise ToolUnavailable("target_center_requires_instance_mask")
    if not foreground.any():
        raise ToolUnavailable("no_target_depth")
    if crop_mode is None:
        candidates = generate(reading.view, foreground, valid)
    else:
        candidates = generate(reading.view, target_mask, valid, crop_mode=crop_mode,
                              diagnostics=diagnostics, trace_dir=trace_dir)
    target_mask = foreground if reading.mask is not None else None
    return plan_ranked_grasps(candidates, reading.view, context, landmark.camera,
                              name, monotonic() - started,
                              predicts_width=predicts_width, preshape=preshape, antipodal_roll=crop_mode is not None,
                              target_mask=target_mask)


def planar_candidate(view, target, valid, window, first, yaw, width_px, score, diagnostics):
    row, col = window.source_pixel(*first)
    if not target[row, col]:
        diagnostics["rejected"] = "first_candidate_off_target"
        return []
    if not valid[row, col] or view.depth[row, col] <= 0:
        diagnostics["rejected"] = "invalid_first_candidate_depth"
        return []
    surface = float(view.depth[row, col])
    fx, fy = view.intrinsic[0, 0], view.intrinsic[1, 1]
    width = width_px * window.scale * surface * np.hypot(np.cos(yaw) / fx, np.sin(yaw) / fy)
    diagnostics.update(surface_depth_m=surface, projection_depth_m=surface)
    return [candidate(view, row, col, yaw, width, score)]


def load_upstream_module(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidate(view, row, col, angle, width, score):
    fx, fy = view.intrinsic[0, 0], view.intrinsic[1, 1]
    z = float(view.depth[row, col])
    point = np.array([(col - view.intrinsic[0, 2]) * z / fx,
                      (row - view.intrinsic[1, 2]) * z / fy, z])
    closing = np.array([np.cos(angle) / fx, -np.sin(angle) / fy, 0.])
    closing /= np.linalg.norm(closing)
    rotation = np.column_stack((_APPROACH, closing, np.cross(_APPROACH, closing)))
    return np.r_[point, rotation.ravel(), score, width]


def register_depth_backend(registry, name, description, generate, *,
                           predicts_width=True, preshape=False, crop_mode=None, trace_dir=None):
    plan = partial(plan_depth_grasp, name=name, generate=generate,
                   predicts_width=predicts_width, preshape=preshape,
                   crop_mode=crop_mode, trace_dir=trace_dir)
    register_grasp_backend(registry, name, description, plan)
