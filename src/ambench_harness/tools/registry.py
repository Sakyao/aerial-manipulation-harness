"""Register, filter and dispatch tool implementations."""

import math
from dataclasses import dataclass, replace

import numpy as np

from .contracts import Availability, Detector, DetectorAvailability, Planner, Step, ToolContext, ToolUnavailable, View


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

    def grounding_options(self, view: View, camera: str, target: str) -> dict[str, str]:
        return {
            name: entry.description
            for name, entry in self._grounding.items()
            if entry.available is None or entry.available(view, camera, target)
        }

    def detect(self, backend: str, view: View, camera: str, target: str):
        entry = self._grounding.get(backend)
        if entry is None:
            raise ToolUnavailable(f"Backend {backend!r} is not registered for 'detection'")
        if entry.available is not None and not entry.available(view, camera, target):
            raise ToolUnavailable(f"Prerequisites are not met for 'detection' with {backend!r}")
        return entry.detect(view, camera, target)

    def options(self, tool: str, args: dict, context: ToolContext) -> dict[str, str]:
        return {
            name: entry.description
            for name, entry in self._tools.get(tool, {}).items()
            if entry.available is None or entry.available(args, context)
        }

    def plan(self, tool: str, backend: str, args: dict, context: ToolContext) -> list[Step]:
        entry = self._tools.get(tool, {}).get(backend)
        if entry is None:
            raise ToolUnavailable(f"Backend {backend!r} is not registered for {tool!r}")
        if entry.available is not None and not entry.available(args, context):
            raise ToolUnavailable(f"Prerequisites are not met for {tool!r} with {backend!r}")
        if tool == "grasp_pose" and self.execution:
            context = replace(context, execution=self.execution)
            context.diagnostics["grasp_execution"] = self.execution.copy()
        steps = list(entry.planner(args, context))
        if not steps:
            raise ToolUnavailable("The tool generated no motion waypoints")
        for step in steps:
            if not isinstance(step, Step):
                raise ToolUnavailable("A motion backend must return native Step objects")
            _validate_step(step)
        return steps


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
