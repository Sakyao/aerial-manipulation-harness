"""Private, live physical scoring using the V5 extraction and placement judges."""

import numpy as np

from ..unified import HZ, assembly, missions
from ..unified.transfer import TransferTrial


class Judge:
    def __init__(self, scenario, index, request, adapter):
        self.case = case = dict(scenario.case, target=scenario.cycles[index].target)
        if index and case["job"] == "I3":
            case.update(task="pin", operation="insert_pin")
        self.trial = pick = TransferTrial(dict(request, case=case))
        pick.start_task({}, scenario.scene)
        pick.adapter = adapter
        self.judge = pick.judge
        self.hand = adapter.gripper
        self.origin = None
        self.first_hold = self.first_arrival = self.zone_since = None
        self.last_phase = None
        self.held = self.in_zone = False
        self.door = case["job"] != "K3"
        self.released = False

    def sample(self, tick, phase, point, quat, tool, width, pose):
        """Score the response to the previous command, before the next decision."""
        t, pick, judge = tick / HZ, self.trial, self.judge
        if phase in ("access", "next"):
            return
        if self.origin is None:
            self.origin = point.copy()
            if not self.door:
                gap = pose(missions.DOOR)[0][1] - missions.DOOR_ORIGIN[1]
                self.door = bool(missions.MIN_OPEN <= gap <= missions.DOOR_TRAVEL + .005)
        if pick.target == assembly.PIN:
            pos, q = pose(assembly.PLATE)
            judge.plate_pose = (np.asarray(pos), missions.rotation(q))
        pick._attitude(quat)
        if not judge.stages["grasp"]:
            travel = float(pick.axis @ (point - self.origin))
            pick._observe_hold(t, point, tool, width, travel)
            if judge.stages["grasp"]:
                self.first_hold = tick
        if not judge.stages["grasp"]:
            return
        if phase == "lower" and self.last_phase != "lower":
            judge.finish_transport(point)
        if phase in ("open", "retreat"):
            self.released = True
        elif self.released:
            phase = "retreat" if self.last_phase == "retreat" else "open"
        elif phase not in ("lower", "carry"):
            phase = "carry"
        judge.observe(phase, t, point, tool, width, self.hand)
        self.last_phase = phase
        self.held = not judge.lost and not self.released
        if self.held and judge.arrived(point):
            if self.zone_since is None:
                self.zone_since = tick
            self.in_zone = tick - self.zone_since >= round(.1*HZ)
            if self.in_zone and self.first_arrival is None:
                self.first_arrival = tick
        else:
            self.zone_since = None
            self.in_zone = False

    def valid_start(self, label, skill, tool, point, width, planned):
        """A disturbance is eligible only if it actually causes the declared state."""
        if not self.door or self.origin is None:
            return False
        if label in ("approach", "empty"):
            expected_width = (width >= self.hand.open_width-.005 if label == "approach"
                              else width <= self.hand.closed_width+.004)
            return bool(not self.judge.stages["grasp"] and expected_width
                        and np.linalg.norm(point - self.origin) < .025)
        if not self.held:
            return False
        if label == "misaligned":
            return bool(not self.judge.arrived(point) and np.linalg.norm(tool[:3]-planned[:3]) > .04)
        return bool(skill == "transport" or self.in_zone)

    def result(self):
        judge = self.judge
        outcome = judge.outcome()
        if not self.door:
            outcome = "door_not_open"
        elif judge.disturbed:
            outcome = "disturbed_on_retreat"
        elif outcome == "delivery_success" and not judge.placed:
            outcome = "placement_not_stable"
        return dict(target=self.case["target"], outcome=outcome, success=outcome == "delivery_success",
                    stages=dict(grasp=judge.stages["grasp"], transport=judge.stages["transport"],
                                release=judge.stages["release"], place=judge.placed,
                                retreat=outcome == "delivery_success"),
                    hold_tick=self.first_hold, arrival_tick=self.first_arrival,
                    clearance_m=judge.clearance, seating=judge.seating)
