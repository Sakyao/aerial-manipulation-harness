"""Construct the policy-visible side of the grasp tool interface."""
from copy import deepcopy
from dataclasses import replace
import re

import numpy as np

from .contracts import (Landmark, Observation, TargetObservation,
                        ToolContext, ToolUnavailable, View)
from .gripper import CalibratedGripper


def _state(measured):
    pose = np.array(measured.pose, dtype=float, copy=True)
    width = float(measured.jaw_width)
    if pose.shape not in ((7,), (8,)) or not np.isfinite(pose).all() or not np.isfinite(width):
        raise ToolUnavailable("invalid_grasp_robot_measurement")
    return Observation(pose, width)


def _frame(source):
    depth = np.array(source.depth, copy=True)
    if depth.ndim != 2 or depth.dtype.kind not in "fiu":
        raise ToolUnavailable("invalid_grasp_depth")
    rgb = getattr(source, "rgb", None)
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8) if rgb is None else np.array(rgb, copy=True)
    intrinsic, origin, axes = (np.array(v, dtype=float, copy=True)
                               for v in (source.intrinsic, source.origin, source.optical_to_local))
    if (rgb.shape != (*depth.shape, 3) or rgb.dtype.kind not in "fiu"
            or intrinsic.shape != (3, 3) or origin.shape != (3,) or axes.shape != (3, 3)
            or not all(np.isfinite(v).all() for v in (intrinsic, origin, axes))):
        raise ToolUnavailable("invalid_grasp_camera")
    return View(rgb, depth, intrinsic, origin, axes)


def _selection(reading, view):
    if reading.mask is None:
        raise ToolUnavailable("grasp_safety_requires_target_mask")
    mask = np.asarray(reading.mask)
    if (mask.shape != view.depth.shape or mask.dtype.kind not in "biuf"
            or not mask.any() or not np.isin(mask, (0, 1, 255)).all()):
        raise ToolUnavailable("invalid_grasp_target_mask")
    mask = mask.astype(bool, copy=True)
    rows, cols = np.nonzero(mask)
    return mask, (int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1)


def grasp_input(backend, args, context, execution):
    """Select one observation. Rebuild fields so labels and prior diagnostic state cannot steer planning."""
    if set(args) != {"target"} or not isinstance(args["target"], str):
        raise ToolUnavailable("invalid_grasp_arguments")
    target = args["target"]
    if target not in context.target_observations or target not in context.landmarks:
        raise ToolUnavailable("missing_grasp_observation")
    reading, original = context.target_observations[target], context.landmarks[target]
    view = _frame(reading.view)
    mask, box = _selection(reading, view)
    camera = original.camera if getattr(original, "camera", None) in ("front", "wrist") else "camera"
    axes = view.optical_to_local
    landmark = Landmark(view.origin, -axes[:, 2], axes[:, 0], np.empty((0, 3)),
                        axes[:, 0], axes[:, 1], camera, box)
    captured = None if reading.captured_robot is None else _state(reading.captured_robot)
    observation = TargetObservation(view, mask, captured_robot=captured)
    if not isinstance(context.gripper, CalibratedGripper):
        raise ToolUnavailable("grasp_requires_calibrated_gripper")
    hand = deepcopy(replace(context.gripper, source="robot_calibration"))

    # IK needs proprioception. Only the language-conditioned selector consumes
    # a user instruction and a content digest for checking frozen observations.
    robot, instruction, diagnostics = None, "", {}
    if backend in ("gpd", "gpd_amg") and context.robot_state is not None:
        base, arm = (np.array(x, dtype=float, copy=True) for x in context.robot_state)
        if base.shape != (7,) or arm.ndim != 1 or not np.isfinite(base).all() or not np.isfinite(arm).all():
            raise ToolUnavailable("invalid_grasp_joint_measurement")
        robot = (base, arm)
    if backend == "graspmolmo":
        instruction = str(context.instruction)
        digest = context.diagnostics.get("observation_sha256")
        if isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest):
            diagnostics["observation_sha256"] = digest
    return {"target": "object"}, ToolContext(
        _state(context.observation), {"object": landmark}, {camera: view}, hand,
        float(context.jaw), bool(context.holding), {"object": observation},
        diagnostics, execution.copy(), instruction, robot)
