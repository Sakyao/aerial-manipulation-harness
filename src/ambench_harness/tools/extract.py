"""Withdraw along the observed object's normal while maintaining the grip."""

import math

import numpy as np

from ._native import holding_target, target_landmark, unit_vector
from .contracts import Step, ToolContext, ToolUnavailable


def register(registry):
    registry.register(
        "extract", "native", "Retreat along the measured surface normal while retaining grip.",
        _extract, available=holding_target,
    )


def _extract(args: dict, context: ToolContext) -> list[Step]:
    length = args.get("distance_m", 0.12)
    if isinstance(length, bool) or not isinstance(length, (float, int)):
        raise ToolUnavailable("Extraction distance must be a number in metres")
    if not math.isfinite(length) or not 0.03 <= length <= 0.30:
        raise ToolUnavailable("Extraction distance must be between 0.03 and 0.30 metres")
    pose = context.observation.pose
    away = unit_vector(target_landmark(args, context).normal)
    return [Step(np.r_[pose[:3] + length * away, pose[3:7], context.jaw], 0.20)]
