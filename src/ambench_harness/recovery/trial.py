"""Recovery episodes run inside the normal V5 120 Hz loop and the same live MPC."""

from collections import deque
import json
from pathlib import Path
from time import monotonic

import numpy as np

from ..unified import HZ, missions
from ..unified.sequence import WorkSequence, door_route
from ..unified.stages import arrays, compare, digest
from ..unified.transfer import TransferTrial
from . import MAX_DECISIONS, PROTOCOL, policy, skills
from .cases import Scenario, WINDOW, read, trace, window
from .judge import Judge


def verified_start(root, scenario):
    """Check the saved handoff, including its measured motion over 0.1 seconds."""
    base = Path(root)
    row = read(base / "result.json")["grasp_trial"]
    if (row["protocol"] != PROTOCOL or row["key"] != scenario.key
            or not row["physical_start_verified"] or row["prefix_ticks"] != scenario.handoff):
        raise ValueError("Unqualified or different recovery start")
    data = trace(base / "trajectory.npz", row["trajectory_sha256"])
    if not np.array_equal(data["command"][:scenario.handoff], scenario.prefix):
        raise ValueError("Start command history differs")
    return window(data, scenario.handoff)


class RecoveryTrial(TransferTrial):
    protocol = PROTOCOL

    def start_task(self, task, report):
        cfg = self.request["recovery"]
        s = Scenario(**cfg["scenario"])
        if (s.key != cfg["key"] or self.case != s.case or report != s.scene
                or self.method != "quintic" or self.request["config"]["stage_eval"].get("grasp_retries")):
            raise ValueError("Incompatible recovery environment")
        spawn = super().start_task(task, report)
        if self.case["job"] == "K3":
            self.object_paths.append(missions.DOOR)
            spawn["spawn_tool_position_m"] = list(door_route(self.case["initial_open_m"])[0])
        self.prefix = s  # WorkSequence does not advance targets for a replay.
        self.agent = cfg["agent"]
        self.endpoint = cfg.get("endpoint")
        self.peer = verified_start(cfg["verify_start"], s) if cfg.get("verify_start") else None
        self.events = [dict(phase="prefix", time_s=0.)]
        self.index, self.current = 0, None
        self.results, self.actions, self.decisions = [], [], []
        self.history = deque(maxlen=HZ+1)
        self.next_skill, self.last_phase = s.next_skill, "pick"
        self.queue = deque()
        self.verified = False
        self.restored_tick = None
        self.checks = {}
        self.safety = WorkSequence(self, report)
        return spawn

    def needs_observation(self, t):
        tick = round(t * HZ)
        return tick == self.prefix.check_tick or (tick >= self.prefix.handoff and not self.queue)

    def _state_window(self, t, robot, tool, width, command):
        sample = (t, robot["base_pos"], tool[:7], width, self.current_point, command,
                  robot["arm_joint_pos"], robot["base_quat_wxyz"], self.object_quat)
        return arrays(self.trace[1-WINDOW:] + [sample])

    def _check_start(self, tick, robot, tool, width, command):
        s = self.prefix
        actual = self._state_window(tick/HZ, robot, tool, width, command)
        if tick == s.check_tick:
            self.checks["source"] = compare(s.check, actual)
            if not self.checks["source"]["passed"]:
                self.outcome = "prefix_mismatch"
                return
        if tick != s.handoff:
            return
        if self.peer is not None:
            self.checks["peer"] = compare(self.peer, actual)
            if not self.checks["peer"]["passed"]:
                self.outcome = "handoff_mismatch"
                return
        planned = s.cycles[0].data["command"][s.nominal_tick]
        self.verified = self.current.valid_start(s.label, s.next_skill, tool, self.current_point,
                                                 width, planned)
        if not self.verified:
            self.outcome = "disturbance_not_realized"

    def _begin(self, tick, observation, command):
        if len(self.decisions) >= MAX_DECISIONS:
            self.outcome = "decision_limit"
            return
        s = self.prefix
        cycle = s.cycles[self.index]
        step = dict(pick="pick", transport="carry", place="lower", withdraw="retreat")
        plan = cycle.data["command"][cycle.ticks[step.get(self.next_skill, "finished")]]
        packet = policy.packet(self.case["instruction"], self.next_skill, plan,
                               list(self.history)[::HZ//10], observation["cameras"]["wrist"],
                               observation["robot"], (s.budget+s.handoff-tick)/HZ, self.index,
                               len(s.cycles), self.actions)
        filename = f"view_{len(self.decisions):02}.json"
        (self.output / filename).write_text(json.dumps(packet, allow_nan=False))
        if self.agent == "prepare":
            self.outcome = "start_verified"
            return
        started = monotonic()
        try:
            action = skills.validate(policy.decide(packet, self.agent, self.endpoint))
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            self.diagnostics["agent_error"] = type(exc).__name__
            self.outcome = "invalid_agent_response"
            return
        self.actions.append(action)
        self.decisions.append(dict(tick=tick, observation=filename, action=action,
                                   decision_wall_s=monotonic()-started))
        name = action["skill"]
        self.events.append(dict(phase=name, time_s=tick/HZ))
        if name in ("finish", "abort"):
            self.outcome = name
            return
        previous = None
        if name == "next":
            if self.index+1 >= len(s.cycles):
                self.outcome = "invalid_target"
                return
            self.results.append(self.current.result())
            previous = cycle.data["command"][-1]
            self.index += 1
            cycle = s.cycles[self.index]
            self.current = Judge(s, self.index, self.request, self.adapter)
            self.target = cycle.target
        final = "next" if self.index+1 < len(s.cycles) else "finish"
        self.next_skill = dict(reobserve="pick", pick="transport", transport="place",
                               place="withdraw", withdraw=final, next="pick").get(name, self.next_skill)
        self.queue.extend(skills.commands(cycle, action, command, previous=previous))

    def update(self, observation, cameras, pose, native_command, tool_position, tool_rotation):
        s = self.prefix
        tick = round(observation["time_s"]*HZ)
        if self.current is None:
            self.current = Judge(s, 0, self.request, self.adapter)
        tool = np.r_[tool_position, tool_rotation]
        robot = observation["robot"]
        width = float(robot["gripper_finger_m"]*2)
        self.history.append((tick/HZ, tool, width, native_command.copy()))
        pos, quat = pose(self.target)
        self.current_point = self.current.trial.point(pos, quat)
        self.object_quat = quat.copy()
        if tick <= s.handoff:
            ticks = s.cycles[0].ticks
            self.last_phase = "access" if tick < ticks["pick"] else "pick" if tick <= ticks["carry"] else "carry"
        self.current.sample(tick, self.last_phase, self.current_point, quat, tool, width, pose)
        if tick in (s.check_tick, s.handoff) or tick % (HZ//10) == 0 or (tick > s.handoff and not self.queue):
            self.safety.check_protected(self, pose)
        if self.done:
            return native_command
        if tick in (s.check_tick, s.handoff):
            self._check_start(tick, robot, tool, width, native_command)
        if tick < s.handoff:
            return s.prefix[tick]
        if self.done:
            return native_command
        if self.index == 0 and self.restored_tick is None and s.label != "normal":
            restored = self.current.in_zone if s.next_skill == "place" else self.current.held
            if restored:
                self.restored_tick = tick
        if tick >= s.handoff + s.budget:
            self.outcome = "time_limit"
        elif not self.queue:
            self._begin(tick, observation, native_command)
            if self.done and self.case["job"] == "A3":
                self.safety.delivered = [r["target"] for r in self.results if r["success"]]
                self.safety.check_deliveries(self.current.trial, pose)
                if self.current.trial.outcome == "prior_fruit_outside_bin":
                    self.outcome = self.current.trial.outcome
        if self.done:
            return native_command
        self.last_phase, result = self.queue.popleft()
        return result

    def log_tick(self, t, measured, base, command, arm, base_quat):
        self.trace.append((t, base.copy(), measured.pose[:7].copy(), measured.jaw_width,
                           self.current_point, command.copy(), arm.copy(), base_quat.copy(), self.object_quat))

    def report(self, reason):
        path = self.output / "trajectory.npz"
        data = arrays(self.trace)
        np.savez_compressed(path, **data)
        s = self.prefix
        cycles = self.results + [self.current.result()]
        scored = self.verified and self.agent != "prepare"
        success = (self.outcome == "finish" and len(cycles) == len(s.cycles)
                   and all(c["success"] for c in cycles))
        diagnosis = self.actions[0].get("diagnosis", "unknown") if self.actions else "unknown"
        restored = (self.restored_tick - s.handoff)/HZ if self.restored_tick is not None else None
        row = s.describe()
        row.update(physical_start_verified=self.verified, checks=self.checks, scored=scored,
                   verified_against_peer=self.peer is not None, agent=self.agent,
                   outcome=("mission_complete" if success else "mission_incomplete")
                   if self.outcome == "finish" else self.outcome or reason,
                   success=success if scored else None, ground_truth=s.label, diagnosis=diagnosis,
                   recovered=(restored is not None) if scored and s.label != "normal" else None,
                   recovery_s=restored, scored_s=(len(self.trace)-1-s.handoff)/HZ if scored else None,
                   cycles=cycles, decisions=self.decisions, diagnostics=self.diagnostics,
                   trajectory_sha256=digest(path))
        return row
