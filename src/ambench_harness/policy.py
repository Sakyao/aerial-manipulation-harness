"""Run a single VLM-selected skill with fail-fast tool execution."""

from collections import deque
from dataclasses import dataclass, field
from time import monotonic

import numpy as np
from PIL import Image
from ambench_learn.policies.vlm_tools.skills import motion_action, orientation_error

from .images import encode_jpeg
from .skills import SKILL_DESCRIPTIONS, bind_skill
from .tools import ToolContext, ToolUnavailable
from .tools.locate import locate
from .vlm import VlmError


_LANGUAGE_FRAME = encode_jpeg(Image.new("RGB", (128, 128), (125, 125, 125)))


@dataclass
class Motion:
    backend: str
    steps: deque
    started: float
    prepared: float
    diagnostics: dict
    planned_waypoints: list
    withdrawal_samples: list = field(default_factory=list)
    elapsed: float = 0.
    settled: float = 0.
    deadline: float = 0.


class HarnessPolicy:
    def __init__(self, client, registry, methods, instruction, gripper, action, dt, started, *,
                 perception_trace=None, retreat_after_release=False):
        self.client = client
        self.registry = registry
        self.methods = methods
        self.instruction = instruction
        self.gripper = gripper
        self.command = action.copy()
        self.dt = dt
        self.started = started
        self.trace = perception_trace
        self.retreat_after_release = retreat_after_release
        self.skill = None
        self.stages = ()
        self.index = 0
        self.landmarks = {}
        self.target_observations = {}
        self.holding = False
        self.motion = None
        self.events = []
        self.failure = None
        self.finished = False
        self.tick = 0

    def action(self, observation, views):
        self.tick += 1
        if self.failure or self.finished:
            return self.command
        if self.skill is None:
            self._select_skill()
            return self.command
        if self.motion is not None:
            self._execute(observation)
            return self.command
        if self.index == len(self.stages):
            self.finished = True
            return self.command
        stage = self.stages[self.index]
        started = monotonic()
        if callable(views):
            views = views()
        if stage.tool == "locate":
            if views or self.tick >= 20:
                self._locate(stage, views, started)
            return self.command

        method_stage = "grasp_pose" if stage.tool == "grasp" else stage.tool
        backend = self.methods.get(method_stage, "native")
        context = ToolContext(observation, self.landmarks, views, self.gripper,
                              float(self.command[-1]), self.holding, self.target_observations)
        try:
            steps = self.registry.plan(method_stage, backend, stage.args, context)
        except ToolUnavailable as error:
            self.failure = "tool_unavailable"
            self._record(stage, backend, self.failure, started, detail=str(error), diagnostics=context.diagnostics)
            return self.command
        self.motion = Motion(backend, deque(steps), started, monotonic(), context.diagnostics,
                             [step.goal.tolist() for step in steps])
        if stage.tool in ("extract", "retreat"):
            self._sample_withdrawal(observation)
        self._begin_step()
        return self.command

    def _locate(self, stage, views, started):
        backend = self.methods["detection"]
        selected, proposals = locate(self.registry, stage.args, views, backend, self.methods["segmentation"], self.trace)
        if selected is None:
            self.failure = "target_or_geometry_unconfirmed"
            self._record(stage, backend, self.failure, started, proposals=proposals)
            return
        name = stage.args["name"]
        self.landmarks[name] = selected.landmark
        self.target_observations[name] = selected.observation
        self._record(stage, backend, "ok", started, proposals=proposals, camera=selected.landmark.camera,
                     box=list(selected.landmark.box), point_m=selected.landmark.point.tolist())
        self.index += 1

    def _select_skill(self):
        started = monotonic()
        try:
            call, event = self.client.decide(
                {"instruction": self.instruction, "tools": SKILL_DESCRIPTIONS},
                {"instruction": _LANGUAGE_FRAME}, "select_skill",
            )
        except VlmError as error:
            self.events.append({"stage": "select_skill", **error.event})
            self.failure = "invalid_skill_call"
            return
        self.events.append({**event, "stage": "select_skill",
                            "blocked_start_s": started - self.started, "blocked_end_s": monotonic() - self.started})
        if call["tool"] == "unsupported":
            self.failure = "unsupported_workflow"
        else:
            try:
                self.stages = bind_skill(call["tool"], {**call["args"], "retreat_after_release": self.retreat_after_release})
            except (KeyError, ValueError):
                self.failure = "invalid_skill_call"
            else:
                self.skill = call["tool"]
        self.events.append({"kind": "transition", "stage": "select_skill", "skill": self.skill,
                            "outcome": self.failure or "ok", "args": call["args"]})

    def _begin_step(self):
        motion = self.motion
        step = motion.steps[0]
        distance = np.linalg.norm(step.goal[:3] - self.command[:3])
        angle = orientation_error(self.command[3:7], step.goal[3:7])
        motion.deadline = 2.3 + 2 * distance / step.speed + angle
        motion.elapsed = motion.settled = 0.

    def _execute(self, observation):
        motion = self.motion
        step = motion.steps[0]
        stage = self.stages[self.index]
        if stage.tool in ("extract", "retreat"):
            self._sample_withdrawal(observation)
        previous_jaw = self.command[-1]
        self.command = motion_action(self.command, step.goal, step.speed * self.dt, 1.5 * self.dt)
        error = np.linalg.norm(observation.pose[:3] - step.goal[:3])
        angle = orientation_error(observation.pose[3:7], step.goal[3:7])
        reached = np.linalg.norm(self.command[:3] - step.goal[:3]) <= 0.002 and error <= step.tolerance and angle <= 0.20
        motion.settled = motion.settled + self.dt if reached else 0.
        motion.elapsed += self.dt
        if not reached or motion.settled < step.hold_seconds:
            if motion.elapsed > motion.deadline:
                self.failure = "motion_unreached"
                self.command = observation.pose.copy()
                self.command[-1] = previous_jaw
                self._end_motion(self.failure, error_m=float(error), angle_rad=float(angle))
            return
        motion.steps.popleft()
        if motion.steps:
            self._begin_step()
            return
        if stage.tool in ("grasp", "extract"):
            width = observation.jaw_width
            self.holding = self.gripper.closed_width + 0.004 < width < self.gripper.open_width - 0.004
            if not self.holding:
                self.failure = "grasp_unconfirmed" if stage.tool == "grasp" else "grip_lost"
        elif stage.tool == "place":
            self.holding = False
        self._end_motion(self.failure or "ok", jaw_width_m=float(observation.jaw_width))
        if not self.failure:
            self.index += 1

    def _record(self, stage, backend, outcome, started, prepared=None, **detail):
        now = monotonic()
        self.events.append({
            "kind": "tool", "stage": stage.tool, "tool": stage.tool, "stage_index": self.index,
            "skill": self.skill, "backend": backend, "args": stage.args, "outcome": outcome,
            "duration_s": now - started, "blocked_start_s": started - self.started,
            "blocked_end_s": (prepared if prepared is not None else now) - self.started,
            "sim_seconds": self.tick * self.dt, **detail,
        })

    def _end_motion(self, outcome, **detail):
        motion, self.motion = self.motion, None
        if motion.withdrawal_samples:
            positions = np.asarray([sample["pose_local"][:3] for sample in motion.withdrawal_samples])
            detail["withdrawal"] = {
                "samples": motion.withdrawal_samples,
                "measured_path_length_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
                "sim_duration_s": motion.withdrawal_samples[-1]["sim_s"] - motion.withdrawal_samples[0]["sim_s"],
                "goal_reached": not motion.steps,
            }
        self._record(self.stages[self.index], motion.backend, outcome, motion.started, motion.prepared,
                     diagnostics=motion.diagnostics, planned_waypoints=motion.planned_waypoints,
                     completed_waypoints=len(motion.planned_waypoints) - len(motion.steps), **detail)

    def _sample_withdrawal(self, observation):
        if np.isfinite(observation.pose).all():
            width = observation.jaw_width
            self.motion.withdrawal_samples.append({
                "sim_s": self.tick * self.dt,
                "pose_local": observation.pose.tolist(),
                "jaw_width_m": float(width) if np.isfinite(width) else None,
            })

    def close(self, outcome):
        if self.motion is not None:
            self._end_motion(outcome)
