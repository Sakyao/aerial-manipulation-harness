"""Inputs and native end-effector motion contract shared by the tool library."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from ambench_learn.policies.vlm_tools.skills import GripperGeometry, Observation, Step, ToolUnavailable
from ambench_learn.policies.vlm_tools.vision import Landmark, View

__all__ = ["ToolContext", "Step", "ToolUnavailable"]

@dataclass(frozen=True)
class Detection:
    box: list[float]
    score: float | None = None
    mask: np.ndarray | None = None


@dataclass(frozen=True)
class TargetObservation:
    """An RGB-D frame and mask paired with the landmark measured from it."""

    view: View
    mask: np.ndarray | None
    label: str = ""


@dataclass(frozen=True)
class ToolContext:
    """Policy-visible inputs, with poses expressed in environment-local coordinates."""

    observation: Observation
    landmarks: dict[str, Landmark]
    views: dict[str, View]
    gripper: GripperGeometry
    jaw: float
    holding: bool
    target_observations: dict[str, TargetObservation] = field(default_factory=dict)
    diagnostics: dict[str, object] = field(default_factory=dict)


Planner = Callable[[dict, ToolContext], Iterable[Step]]
Availability = Callable[[dict, ToolContext], bool]
Detector = Callable[[View, str, str], list[list[float] | Detection]]
DetectorAvailability = Callable[[View, str, str], bool]
