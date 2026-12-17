"""Inputs and native end-effector motion contract shared by the tool library."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from ambench_learn.policies.vlm_tools.skills import GripperGeometry, Observation, Step, ToolUnavailable
from ambench_learn.policies.vlm_tools.vision import Landmark, View

__all__ = ["ToolContext", "Step", "ToolUnavailable"]


@dataclass(frozen=True)
class GraspStep(Step):
    """A grasp waypoint with an optional preshape measured in joint travel."""

    phase: str = "approach"
    jaw_joint_sum_m: float | None = None

    def aperture_reached(self, measured_joint_sum_m):
        return self.jaw_joint_sum_m is None or abs(measured_joint_sum_m - self.jaw_joint_sum_m) <= .002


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
    captured_robot: Observation | None = None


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
    execution: dict = field(default_factory=dict)
    instruction: str = ""
    robot_state: tuple | None = None  # local base pose (xyz, wxyz), arm joints in radians


Planner = Callable[[dict, ToolContext], Iterable[Step]]
Availability = Callable[[dict, ToolContext], bool]
Detector = Callable[[View, str, str], list[list[float] | Detection]]
DetectorAvailability = Callable[[View, str, str], bool]
