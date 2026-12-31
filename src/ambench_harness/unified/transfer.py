"""Continuous extraction, transport and delivery. The physical judge never supplies MPC goals."""

import numpy as np

from ..tools.contracts import Step
from ..tools.gripper import JAW_STOP_MARGIN_M, held_width
from . import HZ
from .stages import Prefix, STAGES, START_PHASE, arrays, compare, digest
from .trial import StationTrial
from . import assembly, missions


def initialize_hover(mpc, base, arm):
    """Seed the first SQP linearization at rest in the pilot's level reset pose."""
    state = np.r_[base, np.zeros(9), arm]
    control = np.r_[np.zeros(6), arm]
    for k in range(mpc.N + 1):
        mpc.ocp_solver.set(k, "x", state)
        if k < mpc.N:
            mpc.ocp_solver.set(k, "u", control)


class PlacementJudge:
    """Track ordered milestones. None means that the prerequisite was not met."""

    def __init__(self, case, size, vertices=None):
        self.case = case
        self.vertices = None if vertices is None else np.asarray(vertices)
        missions.receiver_vertices(case, self.vertices)
        self.center = np.array(case["destination"], dtype=float)
        self.center[2] += size[2] / 2
        self.order = missions.order_for(case)
        self.size = np.array(size)
        self.attitude = None
        self.clearance = None
        self.seating = {}
        self.plate_pose = None
        self.held_transform = None
        self.place_rotation = None
        self.stages = dict(grasp=False, transport=None, release=None, place=None)
        self.lost = False
        self.stable_since = None
        self.rest_position = None
        self.failure = None
        self.placed = False
        self.place_start = None
        self.place_point = None
        self.disturbed = False

    def arrived(self, point):
        return bool(np.max(abs(point[:2]-self.center[:2])) < self.order.half_side
                    and point[2] > self.center[2]+self.order.rim+.025)

    def finish_transport(self, point):
        if self.stages["grasp"]:
            self.stages["transport"] = not self.lost and self.arrived(point)
        self.held_transform = None

    def conditions(self, point, tool):
        rec = self.order.receiver
        if rec == "jig":
            if self.order.operation == "place_and_pin":
                self.clearance, supported = assembly.plate_fit(point, self.attitude)
            else:
                if self.plate_pose is None:
                    raise ValueError("Pin scoring requires the current workpiece pose")
                self.clearance, supported, depth = assembly.insertion(
                    point, self.attitude, *self.plate_pose)
                self.seating.update(insertion_m=depth, clearance_m=self.clearance)
            return self.clearance >= 0, supported, tool[2] > self.center[2]+.10
        extent = np.abs(self.attitude.as_matrix()) @ (self.size/2)
        self.clearance = missions.receiver_clearance(
            self.case, point, self.center, self.attitude, extent, self.vertices, self.order.half_side)
        bottom = missions.support_height(point, self.attitude, extent, self.vertices)
        supported = abs(bottom-self.order.destination[2]) <= (.016 if rec == "bin" else .008)
        clear = (tool[0] < self.center[0]-.18 if rec in ("shelf_tray", "bin")
                 else tool[2] > self.center[2]+.10)
        return self.clearance >= 0, supported, clear

    def observe(self, phase, t, point, tool, width, hand):
        tip = tool[:3] + missions.rotation(tool[3:7]).apply(hand.tip_offset)
        inside, supported, clear = self.conditions(point, tip)
        # A stationary wide grasp must not become an open hand at a phase boundary.
        opened = width >= hand.open_width - JAW_STOP_MARGIN_M
        if phase in ("carry", "lower") and self.stages["grasp"]:
            relative = missions.rotation(tool[3:7]).inv().apply(point - tool[:3])
            if self.held_transform is None:
                self.held_transform = relative
            self.lost |= bool(np.linalg.norm(relative-self.held_transform) > .05
                              or np.linalg.norm(relative-hand.tip_offset) > .10
                              or not held_width(hand, width))
        if phase in ("open", "retreat") and self.stages["transport"]:
            if self.stages["release"] is None:
                self.stages["release"] = False
            if opened and not self.lost:
                self.stages["release"] = True
                self.stages["place"] = False
        moved = self.place_point is not None and np.linalg.norm(point - self.place_point) > .003
        if self.place_rotation is not None:
            moved |= (self.place_rotation.inv() * self.attitude).magnitude() > .04
        if phase == "open" and self.stages["release"]:
            self.failure = self.placement_failure(inside)
            if not (inside and supported and opened):
                self.place_start = None
                self.placed = False
            elif self.place_start is None or moved:
                self.place_rotation = self.attitude
                self.place_point, self.place_start = point.copy(), t
                self.placed = False
            elif t - self.place_start + 1e-9 >= .5:
                self.placed = True
        if phase != "retreat":
            return
        if self.placed and (moved or not (inside and supported and opened)):
            self.disturbed = True
        if self.stages["release"]:
            self.stages["place"] = False
        self.failure = self.placement_failure(inside)
        if not (inside and supported and opened and clear and not self.disturbed):
            self.stable_since = None
        elif self.stable_since is None or np.linalg.norm(point - self.rest_position) > .003:
            self.stable_since, self.rest_position = t, point.copy()
        elif self.stages["release"] and t - self.stable_since + 1e-9 >= .5:
            self.stages["place"] = True
            self.failure = None

    def placement_failure(self, inside):
        if self.order.receiver == "jig":
            if self.order.operation == "insert_pin":
                return "pin_not_seated" if inside else "pin_misaligned"
            return "plate_not_stable" if inside else "plate_outside_jig"
        if inside:
            return "placement_not_stable"
        return "outside_bin" if self.order.receiver == "bin" else "outside_tray"

    def outcome(self):
        if not self.stages["grasp"]:
            return "extraction_not_held"
        if self.lost:
            return "dropped_in_transit"
        if not self.stages["transport"]:
            return "transport_missed_zone"
        if not self.stages["release"]:
            return "not_released"
        return "delivery_success" if self.stages["place"] else self.failure or "placement_not_stable"


class TransferTrial(StationTrial):
    def start_task(self, task, report):
        vertices = report.get("support_vertices", {}).get(self.target)
        self.judge = PlacementJudge(self.case, report["sizes"][self.target], vertices)
        if (report.get("receiver") != self.judge.order.receiver
                or report.get("destination") != self.case["destination"]):
            raise ValueError("Work order and physical receiver do not match")
        self.nominal_rotation = missions.rotation(report["rotations"][self.target])
        options = self.request.get("config", {}).get("stage_eval", {})
        self.selected = options.get("stages", list(STAGES))
        self.grasp_retries = options.get("grasp_retries", 0)
        self.motion = options.get("motion", {})
        self.prefix = None
        self.start_s = 0.
        self.phase = "pick"
        if self.method != "capture" and options.get("source"):
            self.prefix = Prefix(options["source"], self.case, self.selected[0])
            self.start_s = self.prefix.tick / HZ
            self.phase = "warmup"
        self.eligible_starts = {}
        self.events = [{"phase": self.phase, "time_s": 0.}]
        self.trace = []
        self.current_point = np.full(3, np.nan)
        return super().start_task(task, report)

    def needs_observation(self, t):
        return self.prefix is None and super().needs_observation(t)

    def _on_hold(self, t):
        # Record the local score, but let the existing lift waypoint finish
        # on robot feedback even if the fingers are empty.
        self.judge.stages["grasp"] = True
        self.diagnostics.setdefault("first_held_s", t)

    def _attitude(self, quat):
        # Assembly dimensions use the actual part frame. Other tasks use
        # a nominal world-aligned bounding box and relative rotation.
        self.judge.attitude = missions.rotation(quat)
        if self.judge.order.receiver != "jig":
            self.judge.attitude *= self.nominal_rotation.inv()

    def _score_pose(self, t, pose, measured, width):
        self._attitude(pose[1])
        self.measured_width = width
        if self.phase == "pick":
            super()._score_pose(t, pose, measured, width)
        else:
            self.judge.observe(self.phase, t, self.point(*pose), measured, width, self.adapter.gripper)

    def _advance_phase(self, phase):
        self.phase = phase
        # Same limits for every payload. Archived expert clips used a slower
        # speed on one part and are isolated by the historical execution flag.
        archived_slow = self.execution.get("historical") and self.target == assembly.PIN
        speed, hold = {
            "carry": (.075 if archived_slow else .15, .25),
            "lower": (.10, .25), "open": (.10, 1.5), "retreat": (.10, .85),
        }[phase]
        goals = missions.motion(self.case, phase, self.command, self.adapter.gripper.tip_offset)
        for target in goals:
            self._waypoints(Step(target, speed, hold_seconds=hold))

    def _waypoints(self, default):
        stage = dict(carry="transport", lower="place", open="place", retreat="retreat")[self.phase]
        if stage not in self.motion:
            self.steps.append(default)
            return
        from importlib import import_module
        from ..tools.contracts import Observation, ToolContext
        from ..tools.registry import ToolRegistry
        module, name = self.motion[stage].split(":")
        registry = ToolRegistry()
        registry.register(stage, name, self.motion[stage], getattr(import_module(module), name))
        context = ToolContext(Observation(self.motion_pose.copy(), self.motion_width), {}, {},
                              self.adapter.gripper, float(self.command[-1]), self.phase != "retreat")
        args = dict(phase=self.phase, nominal=default, destination=list(self.case["destination"]))
        self.steps.extend(registry.plan(stage, name, args, context))

    def _finish_lift(self, t):
        # Only public station geometry and controller commands supply goals.
        if self.phase == "pick":
            if self.grasp_retries:
                hand = self.adapter.gripper
                if not held_width(hand, self.measured_width):
                    self.outcome = "empty_gripper"
                    return
            if self.selected[-1] == "grasp":
                self.success = self.judge.stages["grasp"]
                self.outcome = "grasp_success" if self.success else "extraction_not_held"
                return
            self.eligible_starts["transport"] = bool(
                self.judge.stages["grasp"] and self.hold_started is not None
                and t - self.hold_started >= .5 - 1e-9)
            if self.judge.stages["grasp"] and not self.eligible_starts["transport"]:
                self.judge.lost = True
            self.posture = None
            self.carry_start = t
            self._advance_phase("carry")
        elif self.phase == "carry":
            self.judge.finish_transport(self.current_point)
            if self.selected[-1] == "transport":
                self.success = bool(self.judge.stages["transport"])
                self.outcome = "transport_success" if self.success else self.judge.outcome()
                return
            self.eligible_starts["place"] = bool(self.judge.stages["transport"])
            self._advance_phase("lower")
        elif self.phase == "lower":
            self._advance_phase("open")
        elif self.phase == "open":
            if self.selected[-1] == "place":
                self.success = self.judge.placed
                self.outcome = "place_success" if self.success else self.judge.outcome()
                return
            self.eligible_starts["retreat"] = self.judge.placed
            self._advance_phase("retreat")
        else:
            self.outcome = "disturbed_on_retreat" if self.judge.disturbed else self.judge.outcome()
            if self.outcome == "delivery_success" and not self.judge.placed:
                self.outcome = "placement_not_stable"
            if self.selected == ["retreat"] and self.outcome == "delivery_success":
                self.outcome = "retreat_success"
            self.success = self.outcome in ("delivery_success", "retreat_success")
            self.phase = "finished"
        self.events.append(dict(phase=self.phase, time_s=t))

    def update(self, observation, cameras, pose, native_command, tool_position, tool_rotation):
        t = observation["time_s"]
        if self.method != "capture":
            limit = (getattr(self, "pick_start", 0.) + self.request["duration"] if self.phase in ("pick", "warmup")
                     else self.carry_start + self.case["carry_budget_s"])
            if self.phase != "warmup" and t >= limit:
                self.outcome = self.phase + "_timeout"
                return native_command
            if self.motion:
                self.motion_pose = np.r_[tool_position, tool_rotation, native_command[-1]]
                self.motion_width = observation["robot"]["gripper_finger_m"] * 2
            if self.target == assembly.PIN:
                pos, quat = pose(assembly.PLATE)
                self.judge.plate_pose = (np.asarray(pos), missions.rotation(quat))
            reading = pose(self.target)
            self.current_point = self.point(*reading)
            self.object_quat = reading[1].copy()
            if self.phase == "warmup":
                return self.prefix.commands[round(t * HZ)]

        def cached_pose(path):
            if self.method != "capture" and path == self.target:
                return reading
            return pose(path)

        cmd = super().update(observation, cameras, cached_pose, native_command, tool_position, tool_rotation)
        if self.outcome == "lift_not_reached" and self.phase != "pick":
            self.outcome = self.phase + "_not_reached"
        return cmd

    def _replay_score(self, t, measured):
        """Recompute prerequisites from physical observations during command replay."""
        tick = round(t * HZ)
        ticks = self.prefix.ticks
        if tick < ticks["pick"]:
            return
        if tick == ticks["pick"]:
            self.pick_origin = self.current_point.copy()
        tool, width = measured.pose, measured.jaw_width
        if tick <= ticks["carry"]:
            travel = float(self.axis @ (self.current_point - self.pick_origin))
            self._observe_hold(t, self.current_point, tool, width, travel)
            if tick == ticks["carry"]:
                self.replayed_hold = (self.hold_started is not None and t-self.hold_started >= .5-1e-9)
            return
        self._attitude(self.object_quat)
        phase = "carry" if tick <= ticks["lower"] else "lower" if tick <= ticks["open"] else "open"
        self.judge.observe(phase, t, self.current_point, tool, width, self.adapter.gripper)
        if tick == ticks["lower"]:
            self.judge.finish_transport(self.current_point)

    def log_tick(self, t, measured, base, command, arm, base_quat):
        self.trace.append((t, base.copy(), measured.pose[:7].copy(), measured.jaw_width,
                           self.current_point, command.copy(), arm.copy(), base_quat.copy(), self.object_quat))
        if self.done or self.phase != "warmup":
            return
        self._replay_score(t, measured)
        if round(t * HZ) != self.prefix.tick:
            return
        check = compare(self.prefix.expected, arrays(self.trace[-self.prefix.window:]))
        start = self.selected[0]
        check["source_sha256"] = self.prefix.sha
        check["prerequisites"] = dict(grasp=self.replayed_hold)
        if start != "transport":
            check["prerequisites"]["transport"] = self.judge.stages["transport"]
        if start == "retreat":
            check["prerequisites"]["place"] = self.judge.placed
        check["passed"] &= all(check["prerequisites"].values())
        self.diagnostics["replay"] = check
        if not check["passed"]:
            self.outcome = "stage_start_mismatch"
            return
        # Seed the state machine at the first evaluated waypoint. The current
        # command is the boundary command, not the next recorded action.
        self.initial = dict(base_m=base.tolist(), base_quat=base_quat.tolist(), arm_rad=arm.tolist(),
                            tool_pose=measured.pose[:7].tolist(), gripper_m=float(measured.jaw_width),
                            object_m=self.current_point.tolist(), object_quat=self.object_quat.tolist())
        self.command = command.copy()
        self.lifting = True
        self.carry_start = self.prefix.ticks["carry"] / HZ
        if start == "retreat":
            self.eligible_starts["retreat"] = True
        self._advance_phase(START_PHASE[start])
        self.events.append(dict(phase=self.phase, time_s=t))
        self._start_step(t)

    def report(self, reason):
        row = super().report(reason)
        if self.trace:
            path = self.output / "trajectory.npz"
            np.savez_compressed(path, **arrays(self.trace))
            scores = dict(self.judge.stages)
            if self.pregrasp_only:
                scores = {"approach": self.success}
            else:
                # A timeout after entering a stage is a failure of that stage.
                # Downstream stages with missing prerequisites remain unscored.
                phases = {event["phase"] for event in self.events}
                if scores["grasp"] and "carry" in phases and scores["transport"] is None:
                    scores["transport"] = False
                if scores["transport"] and "open" in phases and scores["release"] is None:
                    scores["release"] = False
                scores["place"] = self.judge.placed if scores["transport"] and "lower" in phases else None
                scores["retreat"] = self.success if self.eligible_starts.get("retreat") else None
                if self.prefix:
                    row.update(extraction_commanded=False, max_extraction_m=0., continuous_hold_s=0.)
                    for key in ("grasp", "transport", "place"):
                        if key not in self.selected:
                            scores[key] = None
                    if "place" not in self.selected:
                        scores["release"] = None
                if self.judge.seating:
                    row["pin_seating"] = dict(self.judge.seating)
                row.update(operation=self.case["operation"], receiver=self.case["receiver"],
                           clearance_m=self.judge.clearance)
                if not self.prefix:
                    row["eligible_starts"] = self.eligible_starts
            row.update(stages=scores, phase_events=self.events, protocol=self.protocol,
                       evaluated_stages=self.selected, warmup_s=self.start_s,
                       scored_s=max(0., self.trace[-1][0] - self.start_s),
                       last_phase=self.phase, trajectory=path.name, trajectory_sha256=digest(path))
        return row
