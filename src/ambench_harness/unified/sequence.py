"""Physical prerequisites and repeated pick/deliver cycles in the same live world."""

from collections import deque
import json

import numpy as np

from ..airvla_grasp import GraspTrial, matches_reset, motion_action, orientation_error
from . import assembly, missions, recovery
from .transfer import TransferTrial


def door_route(initial=0.):
    # Open fingers: leading finger outside face is 66 mm from centre; pull half-width 13 mm.
    # The wrist stays 250 mm in front of the panel. Only the finger touches the pull.
    x, y, z = missions.DOOR_ORIGIN
    contact = y - .175 - .013 - .066
    return [(x-.40, contact+initial-.06, z), (x-.25, contact+initial-.06, z),
            (x-.25, contact+.50, z), (x-.40, contact+.50, z),
            (missions.CAN_X-.44, missions.BAY_Y, missions.SHELF_TOP+.04)]


def return_route(index, lanes):
    # Published inspection stations, independent of the sampled fruit pose.
    y = lanes[index]
    return [(.78, .78, 1.26), (.78, y, 1.26), missions.observation_station(y)]


def first_trial(request):
    case = request["case"]
    cls = AccessTrial if case["job"] == "K3" or case["target"] == assembly.PIN else TransferTrial
    return cls(request)


def wrist_quat(arm):
    from scipy.spatial.transform import Rotation
    from . import robot_model
    frame, _ = robot_model().fk(np.deg2rad(arm))
    return np.roll(Rotation.from_matrix(frame[:3, :3]).as_quat(), 1)


class AccessTrial(TransferTrial):
    """Reach the newly accessible object and acquire its live wrist observation."""

    def start_task(self, task, report, *, retry_view=None, remaining=None):
        spawn = super().start_task(task, report)
        self.retrying = retry_view is not None
        self.door = self.case["job"] == "K3" and not self.retrying
        self.pin = self.target == assembly.PIN
        self.inspect_pin = self.pin and not self.retrying and "survey_arm_deg" in self.case
        self.check_reset = self.door or self.inspect_pin
        self.view_quat = np.array([1., 0., 0., 0.])
        if self.retrying:
            # New wrist view relative to the previous measured inspection pose.
            # No target coordinates, new spawn, second door push or controller reset.
            self.remaining = remaining
            self.access_limit = min(recovery.RETURN_LIMIT_S, remaining)
            self.view_quat = np.array(retry_view[3:7])
            self.route = deque([np.add(retry_view[:3], recovery.VIEW_OFFSET_M)])
            self.events[0]["phase"] = "reobserve"
        elif self.door:
            self.object_paths.append(missions.DOOR)
            self.access_limit = self.case["access_budget_s"]
            self.route = deque(door_route(self.case["initial_open_m"]))
            spawn["spawn_tool_position_m"] = list(self.route[0])
        elif self.pin:
            self.view_quat = wrist_quat(missions.OVERHEAD_ARM)
            self.survey_quat = wrist_quat(assembly.SURVEY_ARM)
            self.route = deque()
            if self.inspect_pin:
                self.access_limit = self.case["access_budget_s"]
            else:
                # Keep the plate where the first cycle left it. Use one wrist throughout.
                self.access_limit = self.case["return_budget_s"]
                self.route.extend([assembly.PLATE_VIEW, assembly.PIN_SURVEY])
            self.route.extend([assembly.PIN_CLEAR, assembly.PIN_VIEW])
        else:
            self.access_limit = self.case["return_budget_s"]
            index = self.case["targets"].index(self.target)
            self.route = deque(return_route(index, self.case["inspection_lanes"]))
        self.inspect_plate = False
        self.checked = False
        self.settled = None
        if not self.prefix and not self.retrying:
            self.events[0]["phase"] = "open_door" if self.door else "survey_pin" if self.inspect_pin else "return"
        return spawn

    def needs_observation(self, t):
        return self.prefix is None and self.initial is None and (
            self.inspect_plate or self.inspect_pin or not self.route or (self.check_reset and not self.checked))

    def capture_live(self, folder, target, observation, camera, pose, position, rotation):
        folder.mkdir()
        case = dict(self.case, target=target)
        capture = GraspTrial(dict(self.request, case=case, method="capture", output=folder))
        frame = observation["cameras"]["wrist"]
        capture.initial = self._state(observation["robot"], frame, pose, position, rotation)
        capture._capture(camera, frame)
        (folder / "grasp.json").write_text(json.dumps(capture.report("capture"), allow_nan=False))
        return capture.outcome

    def _capture(self, camera, frame):
        # Closed-door RGB-D is a reset record only. It must not require seeing through the door.
        super()._capture(camera, frame)
        if self.door and self.method == "capture":
            self.diagnostics["closed_door_reference"] = True
            p = self.initial["poses"][missions.DOOR][:3]
            self.outcome = ("reference_ready" if np.linalg.norm(np.subtract(p, missions.door_origin(self.case["initial_open_m"]))) < .005
                            else "invalid_closed_door")

    def update(self, observation, cameras, pose, native_command, tool_position, tool_rotation):
        args = (observation, cameras, pose, native_command, tool_position, tool_rotation)
        t = observation["time_s"]
        if self.retrying and t >= self.remaining:
            pos, quat = pose(self.target)
            self.current_point = self.point(pos, quat)
            self.object_quat = quat.copy()
            self.outcome = "retry_budget_exhausted"
            return native_command
        if self.door and self.prefix and self.phase == "warmup":
            from . import HZ
            if round(observation["time_s"] * HZ) == self.prefix.ticks["pick"]:
                gap = float(pose(missions.DOOR)[0][1]-missions.DOOR_ORIGIN[1])
                self.diagnostics["replayed_door_travel_m"] = gap
                if not missions.MIN_OPEN <= gap <= missions.DOOR_TRAVEL+.005:
                    self.outcome = "stage_start_mismatch"
        if self.method == "capture" or self.prefix or self.initial is not None:
            return super().update(*args)
        pos, quat = pose(self.target)
        self.current_point = self.point(pos, quat)
        self.object_quat = quat.copy()
        if self.check_reset and not self.checked:
            current = self._state(observation["robot"], observation["cameras"]["wrist"], pose,
                                  tool_position, tool_rotation)
            ref = json.loads((self.reference / "grasp.json").read_text())
            if not matches_reset(ref["initial_state"], current):
                self.outcome = "reset_mismatch"
                return native_command
            self.checked = True
        if self.inspect_plate:
            # Record the real handoff without feeding privileged poses into motion planning.
            self.diagnostics["plate_inspection"] = self.capture_live(
                self.output / "inspection", assembly.PLATE, observation, cameras["wrist"],
                pose, tool_position, tool_rotation)
            self.inspect_plate = False
        if self.inspect_pin:
            self.diagnostics["pin_survey"] = self.capture_live(
                self.output / "survey", assembly.PIN, observation, cameras["wrist"],
                pose, tool_position, tool_rotation)
            self.diagnostics["pin_survey_s"] = t
            self.inspect_pin = False
        if self.route:
            if t >= self.access_limit:
                self.outcome = ("reobserve_timeout" if self.retrying else
                                "door_timeout" if self.door else "return_timeout")
                return native_command
            oblique = self.pin and not self.retrying and self.route[0] == assembly.PIN_SURVEY
            goal = np.r_[self.route[0], self.survey_quat if oblique else self.view_quat, 1.]
            step = motion_action(native_command, goal, .12*self.control_dt, .60*self.control_dt)
            reached = (np.linalg.norm(tool_position-goal[:3]) < .018
                       and orientation_error(tool_rotation, goal[3:7]) < .09
                       and observation["robot"]["gripper_finger_m"] >= .0375
                       and np.linalg.norm(step[:3]-goal[:3]) < .001)
            if not reached:
                self.settled = None
            elif self.settled is None:
                self.settled = t
            elif t-self.settled >= .20:
                waypoint = self.route.popleft()
                self.inspect_plate = self.pin and not self.retrying and waypoint == assembly.PLATE_VIEW
                self.inspect_pin = oblique
                self.settled = None
            return step
        if self.door:
            travel = float(pose(missions.DOOR)[0][1]-missions.DOOR_ORIGIN[1])
            self.diagnostics.update(door_travel_m=travel, initial_open_m=self.case["initial_open_m"],
                                    door_push_m=travel-self.case["initial_open_m"],
                                    clearance_m=travel-missions.MIN_OPEN)
            if not missions.MIN_OPEN <= travel <= missions.DOOR_TRAVEL+.005:
                self.outcome = "door_not_open"
                return native_command
            if self.selected == ["access"]:
                self.success, self.outcome = True, "access_success"
                return native_command
        elif not self.retrying and np.linalg.norm(self.current_point-self.nominal_target) > .01:
            self.outcome = "pin_displaced_before_pick" if self.pin else "fruit_detached_before_pick"
            return native_command
        # The next object is observed only now, never by moving or resetting the simulator.
        self.events.append(dict(phase="pick", time_s=t))
        self.pick_start = t
        self.reference = self.output / "live"
        outcome = self.capture_live(self.reference, self.target, observation, cameras["wrist"],
                                    pose, tool_position, tool_rotation)
        if outcome != "reference_ready":
            self.outcome = "retry_target_not_visible" if self.retrying else "target_not_visible_after_access"
            return native_command
        return super().update(*args)

    def report(self, reason):
        row = super().report(reason)
        if self.method != "capture" and not self.prefix and self.door:
            opened = self.diagnostics.get("door_travel_m", 0.)
            row["stages"]["access"] = missions.MIN_OPEN <= opened <= missions.DOOR_TRAVEL+.005
            if self.initial is None:
                row["stages"] = {"access": row["stages"]["access"]}
        return row


class WorkSequence:
    """Continue an ordered job in one live world, without resetting the controller."""

    def __init__(self, trial, report):
        self.trial = trial
        self.scene = report
        self.delivered = []
        self.cycles = []
        self.attempts = []
        self.retry_enabled = trial.method != "capture" and trial.grasp_retries == 1
        self.pending = None
        self.start = 0.
        self.protected = trial.case.get("protected_fruit", [])
        if not set(self.protected).issubset(report["objects"]):
            raise ValueError("Missing protected fruit in scene")
        self.violations = []
        self.assembly = trial.case.get("job") == "I3"
        self.enabled = (trial.case.get("job") in ("A3", "I3") and trial.method != "capture"
                        and not trial.prefix and trial.selected == ["grasp", "transport", "place", "retreat"])

    def check_protected(self, active, pose):
        """Use world state only for scoring, never as an observation for the planner."""
        if not self.protected or active.method == "capture":
            return
        for path in self.protected:
            pos, quat = pose(path)
            center = pos + missions.rotation(quat).apply(self.scene["anchors"][path])
            if np.linalg.norm(center-self.scene["objects"][path]) > .01:
                self.violations.append(path)
        if self.violations:
            active.success = False
            active.outcome = "protected_fruit_moved"
            active.diagnostics["protected_fruit_moved"] = list(self.violations)

    def advance(self, active, pose, t, *, expired=False):
        if self.enabled and not self.assembly:
            self.check_deliveries(active, pose)
        if self.retry_enabled and not expired and self.pending is None and recovery.may_retry(active):
            # Spend the unconsumed part of this target's original pick + delivery budget.
            elapsed = t - self.start - getattr(active, "pick_start", 0.)
            remaining = active.request["duration"] + active.case["carry_budget_s"] - elapsed - active.control_dt
            if remaining > 0.:
                self.pending = self.snapshot(active, t)
                self.attempts.append(recovery.attempt(active, self.pending, 1))
                return self.next_trial(active, active.case, t, retry_view=active.initial["poses"]["tool"],
                                       remaining=remaining)
        if self.retry_enabled or self.enabled:
            self.record(active, t)
        if not self.enabled or expired:
            return None
        if self.assembly:
            if not active.success or active.target == assembly.PIN:
                return None
            case = dict(active.case, target=assembly.PIN, task="pin")
            order = missions.order_for(case)
            case.update(operation=order.operation, instruction=order.instruction)
            return self.next_trial(active, case, t)
        index = len(self.cycles)
        targets = active.case["targets"]
        # A missed fruit can leave other fruit accessible. Safety failures stop the job.
        recoverable = active.outcome in {"no_grasp", "empty_gripper", "extraction_not_held", "dropped_in_transit",
                                         "outside_bin", "placement_not_stable", "disturbed_on_retreat"}
        if index == len(targets) or (not active.success and not recoverable):
            return None
        return self.next_trial(active, dict(active.case, target=targets[index]), t)

    def check_deliveries(self, active, pose):
        """Check fruit already in the bin before either retrying or moving on."""
        if active.success:
            self.delivered.append(active.target)
        displaced = []
        for path in self.delivered:
            pos, quat = pose(path)
            rot = missions.rotation(quat)
            point = pos + rot.apply(self.scene["anchors"][path])
            relative = rot * missions.rotation(self.scene["rotations"][path]).inv()
            extent = np.abs(relative.as_matrix()) @ (np.array(self.scene["sizes"][path])/2)
            vertices = self.scene.get("support_vertices", {}).get(path)
            bottom = missions.support_height(point, relative, extent, vertices)
            order = active.judge.order
            if (max(abs(point[:2]-order.destination[:2])+extent[:2]) > order.half_side
                    or abs(bottom-order.destination[2]) > .016):
                displaced.append(path)
        if displaced:
            self.delivered = [p for p in self.delivered if p not in displaced]
            active.success = False
            active.outcome = "prior_fruit_outside_bin"
            active.diagnostics["displaced_targets"] = displaced

    def snapshot(self, active, t):
        row = active.report("time_limit")
        row.update(start_s=self.start, end_s=t, directory=str(active.output.relative_to(self.trial.output)))
        return row

    def record(self, active, t):
        row = self.snapshot(active, t)
        if self.retry_enabled:
            if self.pending or active.initial is not None:
                self.attempts.append(recovery.attempt(active, row, 2 if self.pending else 1))
            if self.pending:
                if "access" in self.pending["stages"]:
                    row["stages"]["access"] = self.pending["stages"]["access"]
                self.pending = None
            row.pop("eligible_starts", None)
        self.cycles.append(row)

    def next_trial(self, active, case, t, **retry):
        folder = (active.output / "retry_1" if retry else self.trial.output / f"cycle_{len(self.cycles)+1}")
        folder.mkdir()
        # Each new target starts with the original execution policy.
        request = dict(self.trial.request, case=case, output=folder)
        if retry:
            request["config"] = recovery.retry_config(active)
        nxt = AccessTrial(request)
        nxt.start_task({}, self.scene, **retry)
        nxt.adapter = active.adapter
        nxt.next_policy_time = 0.
        self.start = t + active.control_dt
        return nxt

    def report(self, t):
        row = self._result(t)
        if self.retry_enabled:
            row.update(attempts=self.attempts, scored_s=t)
            row["trajectory"] = str((self.trial.output / row["directory"] / row["trajectory"])
                                    .relative_to(self.trial.output))
            row["grasp_scores"] = recovery.totals([row])
        return row

    def _result(self, t):
        if not self.enabled:
            return self.cycles[0] if self.retry_enabled else self.trial.report("time_limit")
        first, last = self.cycles[0], self.cycles[-1]
        if self.assembly:
            complete = len(self.cycles) == 2 and all(c["success"] for c in self.cycles)
            failure = last["outcome"] if not last["success"] else "assembly_incomplete"
            return dict(first, success=complete, outcome="assembly_complete" if complete else failure,
                        scored_s=t, cycles=self.cycles, last_phase=last["last_phase"],
                        stage_scope="workpiece", installed=complete)
        success = last["success"] and len(self.delivered) == len(self.trial.case["targets"])
        failure = next((r["outcome"] for r in reversed(self.cycles) if not r["success"]), "incomplete_harvest")
        return dict(first, success=success, outcome="harvest_complete" if success else failure,
                    harvested_count=len(self.delivered), required_count=len(self.trial.case["targets"]),
                    protected_fruit_moved=list(self.violations),
                    scored_s=t, cycles=self.cycles, delivered_targets=self.delivered,
                    stage_scope="first_fruit", last_phase=last["last_phase"])
