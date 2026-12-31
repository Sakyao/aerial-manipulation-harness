"""Register, filter and dispatch tool implementations."""

import math
from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np

from .contracts import (Availability, Detector, DetectorAvailability, GraspStep, Planner,
                        Step, ToolContext, ToolUnavailable, View)
from .grasp_input import grasp_input


@dataclass(frozen=True)
class _Implementation:
    description: str
    planner: Planner
    available: Availability | None


@dataclass(frozen=True)
class _Detector:
    description: str
    detect: Detector
    available: DetectorAvailability | None


class ToolRegistry:
    """Resolve perception and motion tools to registered backends."""

    def __init__(self) -> None:
        self._tools: dict[str, dict[str, _Implementation]] = {}
        self._grounding: dict[str, _Detector] = {}
        self._segmenters = {}
        self.execution = {}

    def register(
        self,
        tool: str,
        backend: str,
        description: str,
        planner: Planner,
        *,
        available: Availability | None = None,
    ) -> None:
        if not all(isinstance(value, str) and value.strip() for value in (tool, backend, description)):
            raise ValueError("Tool ID, backend ID and description must be nonempty strings")
        if tool in ("detection", "segmentation"):
            raise ValueError("Use register_grounding_backend or register_segmenter for perception methods")
        if not callable(planner) or (available is not None and not callable(available)):
            raise TypeError("A planner and any availability check must be callable")
        implementations = self._tools.setdefault(tool, {})
        if backend in implementations:
            raise ValueError(f"Backend {backend!r} is already registered for {tool!r}")
        implementations[backend] = _Implementation(description, planner, available)

    def backends(self) -> dict[str, tuple[str, ...]]:
        backends = {tool: tuple(implementations) for tool, implementations in self._tools.items()}
        if self._grounding:
            backends["detection"] = tuple(self._grounding)
        if self._segmenters:
            backends["segmentation"] = tuple(self._segmenters)
        return backends

    def register_segmenter(self, name, segment):
        if name in self._segmenters:
            raise ValueError(f"Segmenter {name!r} is already registered")
        self._segmenters[name] = segment

    def segment(self, backend, view, box):
        segmenter = self._segmenters.get(backend)
        if segmenter is None:
            raise ToolUnavailable(f"Segmenter {backend!r} is not registered")
        return segmenter(view, box)

    def register_grounding_backend(
        self,
        backend: str,
        description: str,
        detector: Detector,
        *,
        available: DetectorAvailability | None = None,
    ) -> None:
        """Register pixel box prediction. The policy fits the shared RGB-D geometry."""
        if not all(isinstance(value, str) and value.strip() for value in (backend, description)):
            raise ValueError("Backend ID and description must be nonempty strings")
        if not callable(detector) or (available is not None and not callable(available)):
            raise TypeError("A detector and any availability check must be callable")
        if backend in self._grounding:
            raise ValueError(f"Backend {backend!r} is already registered for 'detection'")
        self._grounding[backend] = _Detector(description, detector, available)

    def detect(self, backend: str, view: View, camera: str, target: str):
        entry = self._grounding.get(backend)
        if entry is None:
            raise ToolUnavailable(f"Backend {backend!r} is not registered for 'detection'")
        if entry.available is not None and not entry.available(view, camera, target):
            raise ToolUnavailable(f"Prerequisites are not met for 'detection' with {backend!r}")
        return entry.detect(view, camera, target)

    def _inputs(self, tool, name, args, context):
        if tool != "grasp_pose":
            return args, context
        if self.execution.get("historical") is True:
            return args, replace(context, execution=self.execution.copy())
        return grasp_input(name, args, context, self.execution)

    def options(self, tool: str, args: dict, context: ToolContext) -> dict[str, str]:
        result = {}
        for name, entry in self._tools.get(tool, {}).items():
            try:
                params, inputs = self._inputs(tool, name, args, context)
                if tool == "grasp_pose" and self.execution.get("historical") is not True:
                    from .backends.grasp_safety import validate
                    validate(inputs.target_observations["object"], inputs)
            except ToolUnavailable:
                continue
            if entry.available is None or entry.available(params, inputs):
                result[name] = entry.description
        return result

    def plan(self, tool: str, backend: str, args: dict, context: ToolContext) -> list[Step]:
        entry = self._tools.get(tool, {}).get(backend)
        if entry is None:
            raise ToolUnavailable(f"Backend {backend!r} is not registered for {tool!r}")
        params, inputs = self._inputs(tool, backend, args, context)
        safety = None
        if tool == "grasp_pose" and self.execution.get("historical") is not True:
            from .backends.grasp_safety import validate, verify_steps
            # Retain a private copy for safety. Backends may modify their own arrays.
            safety = deepcopy(inputs)
            reading = safety.target_observations["object"]
            validate(reading, safety)
        try:
            if entry.available is not None and not entry.available(params, inputs):
                raise ToolUnavailable(f"Prerequisites are not met for {tool!r} with {backend!r}")
            steps = list(entry.planner(params, inputs))
            if not steps:
                raise ToolUnavailable("The tool generated no motion waypoints")
            for step in steps:
                if not isinstance(step, Step):
                    raise ToolUnavailable("A motion backend must return native Step objects")
                _validate_step(step)
            if safety is not None:
                selected = inputs.diagnostics.get("selected_grasp")
                _validate_grasp_plan(steps, safety, selected)
                verify_steps(steps, reading, safety, selected=selected)
        finally:
            if tool == "grasp_pose":
                context.diagnostics.update(inputs.diagnostics)
                if safety is not None:
                    context.diagnostics.update(safety.diagnostics)
                context.diagnostics["grasp_execution"] = self.execution.copy()
        return steps


def _validate_grasp_plan(steps, context, selected):
    """Only dispatch the straight approach and closure that the shared sweep inspects."""
    from scipy.spatial.transform import Rotation
    from .backends.grasp import FAR_APPROACH_M, FAR_APPROACH_THRESHOLD_M, PREGRASP_M
    from .contact_guard import DOCK_SPEED
    execution = context.execution
    guarded = execution.get("approach") == "force_guarded"
    if (len(steps) < 3 or not all(isinstance(s, GraspStep) for s in steps)
            or [s.phase for s in steps[-2:]] != ["dock", "close"]):
        raise ToolUnavailable("guarded_grasp_requires_dock_and_close")
    if selected is not None and not isinstance(selected, dict):
        raise ToolUnavailable("invalid_grasp_metadata")
    dock, close = steps[-2:]
    forward = Rotation.from_quat(np.roll(dock.goal[3:7], -1)).as_matrix()[:, 0]
    pre = dock.goal[:3] - PREGRASP_M*forward
    waypoints = [np.r_[pre, dock.goal[3:7]]]
    now = context.observation.pose[:7]
    if np.linalg.norm(now[:3]-pre) > FAR_APPROACH_THRESHOLD_M:
        waypoints.insert(0, np.r_[pre-FAR_APPROACH_M*forward, dock.goal[3:7]])
    if steps[0].phase == "preshape":
        waypoints.insert(0, now)
    if (len(steps) != len(waypoints)+2
            or any(not np.allclose(s.goal[:7], pose, atol=1e-7, rtol=0.)
                   or s.goal[-1] != dock.goal[-1] for s, pose in zip(steps, waypoints))
            or any(s.phase != "approach" for s in steps[int(steps[0].phase == "preshape"):-2])):
        raise ToolUnavailable("grasp_safety_unchecked_approach")
    if not guarded and execution.get("closure_check") != "measured_contact_region":
        return
    if not isinstance(selected, dict):
        raise ToolUnavailable("guarded_grasp_requires_selected_pose")
    aperture = selected.get("pregrasp_aperture_target_m")
    if (not isinstance(aperture, (float, int)) or not np.isfinite(aperture) or aperture < 0
            or not np.isclose(aperture, context.gripper.aperture(dock.goal[-1]), atol=1e-7, rtol=0.)
            or not np.array_equal(selected.get("ee_goal_local"), close.goal)
            or not np.array_equal(dock.goal[:7], close.goal[:7])
            or (guarded and dock.speed > DOCK_SPEED)
            or close.goal[-1] != -1.):
        raise ToolUnavailable("inconsistent_guarded_grasp")


def _validate_step(step: Step) -> None:
    goal = step.goal
    if not isinstance(goal, np.ndarray) or goal.shape != (8,) or not np.isfinite(goal).all():
        raise ToolUnavailable("An EE target must contain eight finite values")
    if not math.isclose(np.linalg.norm(goal[3:7]), 1.0, rel_tol=1e-5):
        raise ToolUnavailable("An EE target must have a unit WXYZ quaternion")
    if not -1.0 <= goal[7] <= 1.0:
        raise ToolUnavailable("A jaw command must lie between -1 and 1")
    if not math.isfinite(step.speed) or step.speed <= 0:
        raise ToolUnavailable("A motion step requires a positive finite speed")
    if not math.isfinite(step.tolerance) or step.tolerance <= 0:
        raise ToolUnavailable("A motion step requires a positive finite tolerance")
    if not math.isfinite(step.hold_seconds) or step.hold_seconds < 0:
        raise ToolUnavailable("A motion step requires a nonnegative finite hold time")
