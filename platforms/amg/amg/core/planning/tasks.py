"""Scripted pick-and-place reference trajectory.

Builds a timed waypoint path that drives the end-effector from its start pose, down to the
can, then (after closing the gripper) up and over to the bowl, where the can is released.

The reference exposes ``position(t)`` and ``gripperAt(t)`` so it can be plugged directly
into ``EeTrackingController`` in place of the tracking references. Positions are smoothly
blended (smoothstep) between waypoints; the gripper switches at fixed event times.
"""

import numpy as np

from amg.core.model.gripper import GripperConfig
from amg.core.planning.references import EeReference


class PickPlacePlan:
    approachTime = 3.0
    descendTime = 2.0
    closeTime = 1.2
    liftTime = 3.5
    transferTime = 3.0
    placeTime = 2.5
    releaseTime = 1.2
    retreatTime = 1.5

    approachHeight = 0.12
    liftHeight = 0.20
    placeHeight = 0.045

    closeValue = GripperConfig.closeValue
    openValue = GripperConfig.openValue


class PickPlaceReference(EeReference):
    def __init__(self, eeStart, canPos, bowlPos, levelQuat=None, plan=None):
        super().__init__(bowlPos, levelQuat)
        self.plan = plan if plan is not None else PickPlacePlan()
        self.eeStart = np.asarray(eeStart, dtype=np.float64)
        self.canPos = np.asarray(canPos, dtype=np.float64)
        self.bowlPos = np.asarray(bowlPos, dtype=np.float64)
        self.buildSchedule()

    def buildSchedule(self):
        plan = self.plan
        can = self.canPos
        bowl = self.bowlPos
        approach = can + np.array([0.0, 0.0, plan.approachHeight])
        lift = can + np.array([0.0, 0.0, plan.liftHeight])
        overBowl = bowl + np.array([0.0, 0.0, plan.liftHeight])
        place = bowl + np.array([0.0, 0.0, plan.placeHeight])

        self.t0 = 0.0
        self.tApproach = self.t0 + plan.approachTime
        self.tDescend = self.tApproach + plan.descendTime
        self.tClose = self.tDescend + plan.closeTime
        self.tLift = self.tClose + plan.liftTime
        self.tTransfer = self.tLift + plan.transferTime
        self.tPlace = self.tTransfer + plan.placeTime
        self.tRelease = self.tPlace + plan.releaseTime
        self.tRetreat = self.tRelease + plan.retreatTime

        self.waypoints = [
            (self.t0, self.eeStart),
            (self.tApproach, approach),
            (self.tDescend, can),
            (self.tClose, can),
            (self.tLift, lift),
            (self.tTransfer, overBowl),
            (self.tPlace, place),
            (self.tRelease, place),
            (self.tRetreat, overBowl),
        ]
        self.gripperEvents = [
            (self.tDescend, plan.closeValue),
            (self.tRelease, plan.openValue),
        ]

    @property
    def duration(self):
        return self.tRetreat

    def position(self, t):
        if t <= self.waypoints[0][0]:
            return self.waypoints[0][1].copy()
        if t >= self.waypoints[-1][0]:
            return self.waypoints[-1][1].copy()
        for i in range(len(self.waypoints) - 1):
            tA, posA = self.waypoints[i]
            tB, posB = self.waypoints[i + 1]
            if tA <= t <= tB:
                span = max(1e-9, tB - tA)
                phase = (t - tA) / span
                blend = phase * phase * (3.0 - 2.0 * phase)
                return posA + blend * (posB - posA)
        return self.waypoints[-1][1].copy()

    def gripperAt(self, t):
        value = self.plan.openValue
        for eventTime, eventValue in self.gripperEvents:
            if t >= eventTime:
                value = eventValue
        return value

    def phaseName(self, t):
        if t < self.tApproach:
            return "approach"
        if t < self.tDescend:
            return "descend"
        if t < self.tClose:
            return "close"
        if t < self.tLift:
            return "lift"
        if t < self.tTransfer:
            return "transfer"
        if t < self.tPlace:
            return "place"
        if t < self.tRelease:
            return "release"
        return "retreat"