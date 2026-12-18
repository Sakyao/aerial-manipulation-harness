"""Run a single VLM-selected skill with measured motion and bounded localization recovery."""

from collections import deque
from dataclasses import dataclass, field, replace
from time import monotonic

import numpy as np
from PIL import Image
from ambench_learn.policies.vlm_tools.skills import motion_action, orientation_error

from .images import encode_jpeg
from .skills import SKILL_DESCRIPTIONS, bind_skill
from .skills.contracts import Stage
from .tools import ToolContext, ToolUnavailable
from .tools.contracts import GraspStep
from .tools.locate import locate
from .tools.search import ViewpointSearch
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
    recovery_stage: Stage | None = None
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
        self.posture = None
        self.search = None
        self.events = []
        self.failure = None
        self.finished = False
        self.tick = 0
        self.execution = getattr(registry, "execution", {})
        self.guard = None
        self.gate = None
        self.finger_positions = self.force_samples = None
        self.closing = False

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
                self._locate(stage, observation, views, started)
            return self.command

        method_stage = "grasp_pose" if stage.tool == "grasp" else stage.tool
        backend = self.methods.get(method_stage, "native")
        context = ToolContext(observation, self.landmarks, views, self.gripper,
                              float(self.command[-1]), self.holding, self.target_observations,
                              instruction=self.instruction, robot_state=getattr(self, "robot_state", None))
        try:
            steps = self.registry.plan(method_stage, backend, stage.args, context)
        except ToolUnavailable as error:
            self.failure = "tool_unavailable"
            self._record(stage, backend, self.failure, started, detail=str(error), diagnostics=context.diagnostics)
            return self.command
        self.guard = self.gate = None
        if stage.tool == "grasp" and "selected_grasp" in context.diagnostics:
            from .tools.execution import ClosureGate
            from .tools.contact_guard import ContactGuard
            planar = backend in ("ggcnn", "grconvnet_v2") and self.execution.get("closure_check") == "position_or_contact"
            self.guard = ContactGuard(planar=planar) if self.execution.get("approach") == "force_guarded" else None
            self.gate = (ClosureGate() if self.guard or
                         self.execution.get("closure_check") == "measured_contact_region" else None)
            self.closing = False
        if stage.tool == "grasp" and backend == "gpd_amg":
            from .tools.backends.gpd.reference import GraspPosture
            self.posture = GraspPosture(context.robot_state, context.diagnostics)
        self.motion = Motion(backend, deque(steps), started, monotonic(), context.diagnostics,
                             [step.goal.tolist() for step in steps])
        if stage.tool in ("extract", "retreat"):
            self._sample_withdrawal(observation)
        self._begin_step()
        return self.command

    def _locate(self, stage, observation, views, started):
        backend = self.methods["detection"]
        selected, proposals = locate(self.registry, stage.args, views, backend, self.methods["segmentation"], self.trace)
        if selected is None:
            miss = "target_or_geometry_unconfirmed"
            can_search = (
                stage.recovery == "search" and self.methods.get("search", "none") != "none"
                and "wrist" in views and any("error" not in source for source in proposals.values())
            )
            self._record(stage, backend, miss, started, proposals=proposals, recovery_enabled=can_search)
            if can_search:
                self._search_viewpoint(stage, observation, views)
            else:
                self.failure = miss
            return
        self.search = None
        name = stage.args["name"]
        self.landmarks[name] = selected.landmark
        self.target_observations[name] = replace(selected.observation, captured_robot=observation)
        self._record(stage, backend, "ok", started, proposals=proposals, camera=selected.landmark.camera,
                     box=list(selected.landmark.box), point_m=selected.landmark.point.tolist())
        self.index += 1

    def _search_viewpoint(self, stage, observation, views):
        started = monotonic()
        backend = self.methods["search"]
        search_stage = Stage("search", stage.args.copy())
        wrist = views["wrist"]
        try:
            if self.search is None:
                self.search = ViewpointSearch.begin(observation.pose, wrist, use_vlm=backend == "vlm_viewpoint")
            search = self.search
            remaining = search.remaining()
            if not remaining:
                self.failure = "search_exhausted"
                self._record(search_stage, backend, self.failure, started, attempted=dict(search.attempts))
                return
            direction, selector = search.coverage_choice(), "coverage"
            if backend == "vlm_viewpoint":
                choice = self._choose_search_viewpoint(search, stage.args["target"], remaining, wrist)
                if choice in remaining:
                    direction, selector = choice, "vlm"
                else:
                    selector = "coverage_fallback"
            search_stage.args["viewpoint"] = direction
            search.attempts[direction] = "requested"
            goal = search.goal(direction, float(self.command[-1]))
            context = ToolContext(observation, self.landmarks, views, self.gripper,
                                  float(self.command[-1]), self.holding, self.target_observations)
            steps = self.registry.plan("search", backend, {**search_stage.args, "goal": goal}, context)
        except ToolUnavailable as error:
            self.failure = "search_unavailable"
            self._record(search_stage, backend, self.failure, started, detail=str(error))
            return
        self.motion = Motion(backend, deque(steps), started, monotonic(),
                             {"selector": selector, "camera": "wrist", "prior_viewpoint": search.last_reached},
                             [step.goal.tolist() for step in steps], recovery_stage=search_stage)
        self._begin_step()

    def _choose_search_viewpoint(self, search, target, options, wrist):
        started = monotonic()
        payload = {"instruction": self.instruction, "target": target, "last_reached": search.last_reached,
                   "attempts": dict(search.attempts),
                   "tools": {**options, "uncertain": "No defensible visual clue. Use coverage."}}
        try:
            call, event = self.client.decide(payload, {"wrist": search.decision_image(wrist)}, "search_viewpoint")
        except VlmError as error:
            call, event = {}, error.event
        self.events.append({**event, "kind": "vlm", "stage": "search_viewpoint",
                            "blocked_start_s": started - self.started, "blocked_end_s": monotonic() - self.started})
        return call.get("tool")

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
        if getattr(self, "posture", None) is not None:
            self.posture.begin(self.command, step.goal, max(distance / step.speed, angle / 1.5))
        motion.deadline = 2.3 + 2 * distance / step.speed + angle
        motion.elapsed = motion.settled = 0.

    def _execute(self, observation):
        motion = self.motion
        step = motion.steps[0]
        stage = self.stages[self.index]
        if stage.tool in ("extract", "retreat"):
            self._sample_withdrawal(observation)
        ready = True
        if (isinstance(step, GraspStep) and step.phase in ("dock", "close")
                and self.gate is not None and "selected_grasp" in motion.diagnostics):
            log = motion.diagnostics
            now = self.tick * self.dt
            if self.guard:
                self.failure = self.guard.update(self.force_samples, observation.pose, motion.steps,
                                                 now, log, self.closing)
                if self.guard.frozen is not None:
                    self.command[:7] = self.guard.frozen
                    step = motion.steps[0]
            if not self.failure and not self.closing:
                block = self.gate.check(now, self.gripper, observation.pose, self.finger_positions,
                                        log["selected_grasp"], log, guard=self.guard)
                ready = block is None
                if step.phase == "close":
                    if block:
                        self.failure = "closure_blocked_" + block
                    elif self.guard and self.guard.planar and now + 1e-9 < self.guard.close_after:
                        return
                    else:
                        self.closing = True
                        log["at_close"] = log["last_gate"].copy()
            if self.failure:
                self.command[:7] = observation.pose[:7]
                self._end_motion(self.failure)
                return
        previous_jaw = self.command[-1]
        self.command = motion_action(self.command, step.goal, step.speed * self.dt, 1.5 * self.dt)
        error = np.linalg.norm(observation.pose[:3] - step.goal[:3])
        angle = orientation_error(observation.pose[3:7], step.goal[3:7])
        angle_tolerance = 0.08 if motion.recovery_stage else 0.20
        reached = ready and np.linalg.norm(self.command[:3] - step.goal[:3]) <= 0.002 and error <= step.tolerance and angle <= angle_tolerance
        if isinstance(step, GraspStep):
            reached = reached and step.aperture_reached(observation.jaw_width)
        hold = step.hold_seconds
        if (self.guard and self.guard.planar and getattr(step, "phase", None) == "dock"
                and (reached or self.guard.frozen is not None)):
            self.guard.finish_dock(now, motion.backend, log)
            reached, hold = True, 0.
        motion.settled = motion.settled + self.dt if reached else 0.
        motion.elapsed += self.dt
        if getattr(self, "posture", None) is not None:
            self.posture.t = motion.elapsed
        if not reached or motion.settled < hold:
            if motion.elapsed > motion.deadline:
                if not motion.recovery_stage:
                    block = motion.diagnostics.get("closure_block")
                    self.failure = ("closure_blocked_" + block) if block else "motion_unreached"
                self.command = observation.pose.copy()
                self.command[-1] = previous_jaw
                self._end_motion(self.failure or "motion_unreached", error_m=float(error), angle_rad=float(angle))
            return
        motion.steps.popleft()
        if motion.steps:
            self._begin_step()
            return
        if motion.recovery_stage:
            self._end_motion("ok", error_m=float(error), angle_rad=float(angle))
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
        self.posture = None
        if motion.withdrawal_samples:
            positions = np.asarray([sample["pose_local"][:3] for sample in motion.withdrawal_samples])
            detail["withdrawal"] = {
                "samples": motion.withdrawal_samples,
                "measured_path_length_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
                "sim_duration_s": motion.withdrawal_samples[-1]["sim_s"] - motion.withdrawal_samples[0]["sim_s"],
                "goal_reached": not motion.steps,
            }
        stage = motion.recovery_stage or self.stages[self.index]
        if motion.recovery_stage:
            direction = stage.args["viewpoint"]
            self.search.attempts[direction] = outcome
            if outcome == "ok":
                self.search.last_reached = direction
        self._record(stage, motion.backend, outcome, motion.started, motion.prepared,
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
