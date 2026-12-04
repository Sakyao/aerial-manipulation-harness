"""Adapt shared AM-Bench motion helpers to a tool backend."""

from functools import partial
from collections.abc import Mapping

import numpy as np
from ambench_learn.policies.vlm_tools.skills import plan_motion

from .contracts import Landmark, Step, ToolContext, ToolUnavailable


def register_native(registry, tool, description, *, operation=None, available=None):
    planner = partial(_plan_native, operation or tool)
    registry.register(tool, "native", description, planner, available=available)


def landmark(landmarks: Mapping[str, Landmark], value: object) -> Landmark | None:
    if not isinstance(value, str):
        return None
    return landmarks.get(value.strip().casefold())


def has_target(args: dict, context: ToolContext) -> bool:
    return landmark(context.landmarks, args.get("target")) is not None


def has_guide(args: dict, context: ToolContext) -> bool:
    return landmark(context.landmarks, args.get("guide")) is not None


def holding_target(args: dict, context: ToolContext) -> bool:
    return context.holding and has_target(args, context)


def target_landmark(args: dict, context: ToolContext) -> Landmark:
    item = landmark(context.landmarks, args.get("target"))
    if item is None:
        raise ToolUnavailable("Locate the target before attempting this motion")
    return item


def _plan_native(tool: str, args: dict, context: ToolContext) -> list[Step]:
    if tool in ("contact", "place"):
        target = landmark(context.landmarks, args.get("target"))
        if target is not None:
            context.diagnostics["selected_operation_point"] = {
                "source": "measured_landmark",
                "camera": target.camera,
                "point_local_m": target.point.tolist(),
            }
    return plan_motion(
        tool, args, context.observation, context.landmarks, context.gripper, context.jaw
    )


def unit_vector(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ToolUnavailable("A motion axis must be a finite 3D vector")
    length = np.linalg.norm(vector)
    if length < 1e-6:
        raise ToolUnavailable("Could not determine the motion axis")
    return vector / length
