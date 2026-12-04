# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compose bounded end-effector actions from measured geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .vision import Landmark

_UP = np.array([0.0, 0.0, 1.0])
_LOOK_DIRECTIONS = {"left", "right", "up", "down", "forward", "back"}


class ToolUnavailable(ValueError):
    """The current measurements cannot support this motion."""


@dataclass(frozen=True)
class Step:
    """A position/attitude setpoint with bounded speed and completion tolerance."""

    goal: np.ndarray
    speed: float
    tolerance: float = 0.025
    hold_seconds: float = 0.15


@dataclass(frozen=True)
class GripperGeometry:
    """Public geometry and limits from the configured robot specification."""

    tip_offset: np.ndarray
    closed_width: float
    open_width: float


@dataclass(frozen=True)
class Observation:
    """Measured end-effector state and jaw width exposed to motion skills."""

    pose: np.ndarray
    jaw_width: float


def plan_motion(
    tool: str,
    args: dict,
    observation: Observation,
    landmarks: dict[str, Landmark],
    gripper: GripperGeometry,
    jaw: float,
) -> list[Step]:
    """Resolve one named tool to motion steps using only robot and RGB-D state."""
    pose = observation.pose
    if tool in ("look", "move"):
        direction = args.get("direction")
        if not isinstance(direction, str) or direction not in _LOOK_DIRECTIONS:
            raise ToolUnavailable("direction must be left, right, up, down, forward or back")
        length = _radius(args, "distance_m", 0.26 if tool == "look" else 0.20, 0.03, 0.60)
        return [_view_or_move(pose, direction, length, jaw, turn=tool == "look")]
    if tool == "release":
        return [Step(_goal(pose[:3], pose[3:7], 1.0), 0.25, hold_seconds=0.35)]
    if tool == "hold":
        hold = _radius(args, "seconds", 1.0, 0.15, 4.0)
        return [Step(_goal(pose[:3], pose[3:7], jaw), 0.25, hold_seconds=hold)]
    if tool == "slide":
        guide = _landmark(landmarks, args.get("guide"))
        length = _radius(args, "distance_m", 0.54, 0.03, 0.65)
        return [_slide(pose, jaw, guide, args.get("direction"), gripper.tip_offset, length)]

    target = _landmark(landmarks, args.get("target"))
    if tool == "place":
        return _place(pose, target, gripper.tip_offset)
    if tool == "align":
        clearance = _radius(args, "distance_m", 0.12, 0.02, 0.7)
        rotation = _orientation(-target.normal)
        wrist = target.point + clearance * target.normal - rotation.apply(gripper.tip_offset)
        return [Step(_goal(wrist, _wxyz(rotation), jaw), 0.36)]
    if tool == "contact":
        travel = _radius(args, "travel_m", 0.024, 0.004, 0.085)
        return _approach(pose, target, gripper.tip_offset, travel=travel, grasp=False, jaw=jaw)
    if tool == "grasp":
        return _approach(pose, target, gripper.tip_offset, travel=0.010, grasp=True, jaw=1.0)
    raise ToolUnavailable("unknown motion tool")


def motion_action(
    commanded: np.ndarray,
    goal: np.ndarray,
    position_step: float,
    rotation_step: float,
) -> np.ndarray:
    """Move the existing reference toward a validated goal without a setpoint jump."""
    delta = goal[:3] - commanded[:3]
    distance = np.linalg.norm(delta)
    position = commanded[:3] + delta * min(1.0, position_step / max(distance, 1e-9))
    source = _rotation(commanded[3:7])
    relative = _rotation(goal[3:7]) * source.inv()
    vector = relative.as_rotvec()
    angle = np.linalg.norm(vector)
    fraction = min(1.0, rotation_step / max(angle, 1e-9))
    quat = _wxyz(Rotation.from_rotvec(vector * fraction) * source)
    if quat @ commanded[3:7] < 0.0:
        quat = -quat
    return _goal(position, quat, goal[-1])


def orientation_error(actual: np.ndarray, desired: np.ndarray) -> float:
    return float((_rotation(desired) * _rotation(actual).inv()).magnitude())


def _landmark(landmarks: dict[str, Landmark], name: object) -> Landmark:
    if not isinstance(name, str) or name.strip().casefold() not in landmarks:
        raise ToolUnavailable("locate the required object and use its landmark name")
    return landmarks[name.strip().casefold()]


def _radius(args: dict, name: str, default: float, low: float, high: float) -> float:
    value = args.get(name, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ToolUnavailable(f"{name} must be a number")
    if not math.isfinite(value) or not low <= value <= high:
        raise ToolUnavailable(f"{name} must be between {low} and {high}")
    return float(value)


def _rotation(wxyz: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.roll(wxyz, -1))


def _wxyz(rotation: Rotation) -> np.ndarray:
    return np.roll(rotation.as_quat(), 1)


def _goal(point: np.ndarray, quat: np.ndarray, jaw: float) -> np.ndarray:
    return np.r_[point, quat, jaw]


def _orientation(forward: np.ndarray) -> Rotation:
    across = np.cross(_UP, forward)
    if np.linalg.norm(across) <= 0.05:
        across = np.cross([0.0, 1.0, 0.0], forward)
    across /= np.linalg.norm(across)
    return Rotation.from_matrix(np.column_stack((forward, across, np.cross(forward, across))))


def _view_or_move(pose: np.ndarray, direction: str, distance: float, jaw: float, *, turn: bool) -> Step:
    rotation = _rotation(pose[3:7])
    forward = rotation.apply([1.0, 0.0, 0.0])
    forward[2] = 0.0
    if np.linalg.norm(forward) < 0.1:
        forward = np.array([1.0, 0.0, 0.0])
    forward /= np.linalg.norm(forward)
    left = np.cross(_UP, forward)
    vector = {
        "left": left,
        "right": -left,
        "up": _UP,
        "down": -_UP,
        "forward": forward,
        "back": -forward,
    }[direction]
    if turn and direction in ("left", "right"):
        yaw = float(np.deg2rad(15.0 if direction == "left" else -15.0))
        rotation = Rotation.from_rotvec(yaw * _UP) * rotation
    return Step(_goal(pose[:3] + distance * vector, _wxyz(rotation), jaw), 0.35)


def _approach(
    pose: np.ndarray,
    target: Landmark,
    tip_offset: np.ndarray,
    *,
    travel: float,
    grasp: bool,
    jaw: float,
) -> list[Step]:
    normal = target.normal
    attitude = _orientation(-normal)
    wrist_at_surface = target.point - attitude.apply(tip_offset)
    quat = _wxyz(attitude)
    precontact = wrist_at_surface + 0.065 * normal
    target_wrist = wrist_at_surface - travel * normal
    steps = []
    if np.linalg.norm(pose[:3] - precontact) > 0.27:
        approach = wrist_at_surface + 0.23 * normal
        steps.append(Step(_goal(approach, quat, jaw), 0.48, tolerance=0.045))
    steps.extend((
        Step(_goal(precontact, quat, jaw), 0.25),
        Step(_goal(target_wrist, quat, jaw if grasp else -1.0), 0.13, tolerance=0.016),
    ))
    if grasp:
        steps.append(Step(_goal(target_wrist, quat, -1.0), 0.13, tolerance=0.022, hold_seconds=0.38))
    return steps


def _slide(
    pose: np.ndarray,
    jaw: float,
    guide: Landmark,
    direction: object,
    tip_offset: np.ndarray,
    length: float,
) -> Step:
    if not isinstance(direction, str) or direction not in ("left", "right", "up", "down"):
        raise ToolUnavailable("slide direction must be left, right, up or down in the guide image")
    requested = {
        "right": guide.image_right,
        "left": -guide.image_right,
        "down": guide.image_down,
        "up": -guide.image_down,
    }[direction]
    alignment = float(guide.axis @ requested)
    if abs(alignment) < 0.55 or np.linalg.norm(guide.ends[1] - guide.ends[0]) < 0.075:
        raise ToolUnavailable("the visible guide does not support that slide axis")
    axis = guide.axis * np.sign(alignment)
    tip = pose[:3] + _rotation(pose[3:7]).apply(tip_offset)
    offset = guide.point - tip
    if np.linalg.norm(offset - (offset @ axis) * axis) > 0.22:
        raise ToolUnavailable("the held tool is too far from the visible guide")
    travel = min(length, float(np.max((guide.ends - tip) @ axis)) - 0.015)
    if travel < 0.022:
        raise ToolUnavailable("the visible guide has no remaining travel in that direction")
    return Step(_goal(pose[:3] + travel * axis, pose[3:7], jaw), 0.22)


def _place(pose: np.ndarray, target: Landmark, tip_offset: np.ndarray) -> list[Step]:
    attitude = _rotation(pose[3:7])
    release = target.point + 0.075 * _UP - attitude.apply(tip_offset)
    transit = release + 0.12 * _UP
    lift = pose[:3].copy()
    lift[2] = max(lift[2], transit[2])
    return [
        Step(_goal(lift, pose[3:7], -1.0), 0.30),
        Step(_goal(transit, pose[3:7], -1.0), 0.35),
        Step(_goal(release, pose[3:7], -1.0), 0.14),
        Step(_goal(release, pose[3:7], 1.0), 0.14, hold_seconds=0.35),
    ]
