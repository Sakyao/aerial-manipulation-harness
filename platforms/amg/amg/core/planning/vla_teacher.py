"""Scripted pick-and-place reference trajectory.

Builds a timed waypoint path that drives the end-effector from its start pose, down to the
can, then (after closing the gripper) up and over to the bowl, where the can is released.

The reference exposes ``position(t)`` and ``gripperAt(t)`` so it can be plugged directly
into ``EeTrackingController`` in place of the tracking references. Positions are smoothly
blended (smoothstep) between waypoints; the gripper switches at fixed event times.
"""

import os

import numpy as np

from amg.core.model.gripper import GripperConfig
from amg.core.planning.references import EeReference


class PickPlacePlan:
    approachTime = 3.0
    descendTime = 2.0
    closeTime = 1.2
    liftTime = 3.5
    # Hold at the top of the climb before translating. Without it the transfer starts while the
    # vehicle is still climbing (measured: end-effector 5 cm above its commanded height), and the
    # lateral move then overshoots by 16 cm, releasing the object 12 cm away from the bowl.
    holdTime = 1.5
    # Slower lateral carry. The measured overshoot in the transfer direction was 7-9 cm at 3 s,
    # which put the release point outside the bowl and dropped the object off the table.
    transferTime = 4.0
    placeTime = 2.5
    releaseTime = 1.2
    retreatTime = 1.5

    approachHeight = 0.12
    liftHeight = 0.20
    placeHeight = 0.045

    closeValue = GripperConfig.closeValue
    openValue = GripperConfig.openValue

    def sampleGeometry(self, rng):
        """Vary the path shape for one demonstration.

        The object position alone is not enough: with a single fixed trajectory every
        demonstration is the same motion translated, and a policy trained on that learns one
        path rather than how to reach whatever it sees. The approach height and the climb height
        are sampled per episode so the trajectories differ in shape as well as position.
        """
        self.approachHeight = float(rng.uniform(0.08, 0.18))
        self.liftHeight = float(rng.uniform(0.18, 0.30))
        return self


class PickPlaceReference(EeReference):
    def __init__(self, eeStart, canPos, bowlPos, levelQuat=None, plan=None, graspOnly=False):
        super().__init__(bowlPos, levelQuat)
        self.plan = plan if plan is not None else PickPlacePlan()
        self.eeStart = np.asarray(eeStart, dtype=np.float64)
        self.canPos = np.asarray(canPos, dtype=np.float64)
        self.bowlPos = np.asarray(bowlPos, dtype=np.float64)
        self.graspOnly = graspOnly
        self.buildSchedule()
        # Gripper events are gated on the plant state, not on the clock. A time-triggered close
        # produced contradictory supervision: with the hand anywhere from 1.2 cm to 4.3 cm from
        # the object, the label was always "close now", so the recorded mapping state->action is
        # one-to-many and the policy can only memorise the episode timing.
        self.graspTolerance = float(os.environ.get("AMG_GRASP_TOL") or "0.015")
        self.placeTolerance = float(os.environ.get("AMG_PLACE_TOL") or "0.035")
        self.graspMaxWait = float(os.environ.get("AMG_GRASP_WAIT") or "1.5")
        self.releaseMaxWait = float(os.environ.get("AMG_RELEASE_WAIT") or "1.5")
        self._eePos = None
        self._canPos = np.asarray(canPos, dtype=np.float64)
        self._bowlPos = np.asarray(bowlPos, dtype=np.float64)
        self._lastT = None
        self._timeShift = 0.0
        self._releaseWait = 0.0
        self._gaveUp = False
        self._gripClosed = False
        self._opened = False
        self.closeTime = None
        self.releaseTime = None
        self.servoGain = float(os.environ.get("AMG_SERVO_GAIN") or "0.12")
        self.servoMaxOffset = float(os.environ.get("AMG_SERVO_MAX") or "0.12")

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
        self.tHold = self.tLift + plan.holdTime
        self.tTransfer = self.tHold + plan.transferTime
        self.tPlace = self.tTransfer + plan.placeTime
        self.tRelease = self.tPlace + plan.releaseTime
        self.tRetreat = self.tRelease + plan.retreatTime

        self.waypoints = [
            (self.t0, self.eeStart),
            (self.tApproach, approach),
            (self.tDescend, can),
            (self.tClose, can),
            (self.tLift, lift),
            (self.tHold, lift),
            (self.tTransfer, overBowl),
            (self.tPlace, place),
            (self.tRelease, place),
            (self.tRetreat, overBowl),
        ]
        self.gripperEvents = [
            (self.tDescend, plan.closeValue),
            (self.tRelease, plan.openValue),
        ]
        if self.graspOnly:
            # Stop after the climb: start, approach, descend, close, lift.
            self.waypoints = self.waypoints[:5]
            self.gripperEvents = self.gripperEvents[:1]

    @property
    def duration(self):
        if self.graspOnly:
            return self.tLift + 1.0
        return self.tRetreat

    def observe(self, eePos, canPos=None, bowlPos=None):
        """Record the actual plant state so the gripper gates can key off it."""
        self._eePos = np.asarray(eePos, dtype=np.float64)
        if canPos is not None:
            self._canPos = np.asarray(canPos, dtype=np.float64)
        if bowlPos is not None:
            self._bowlPos = np.asarray(bowlPos, dtype=np.float64)

    def graspError(self):
        if self._eePos is None:
            return float("inf")
        return float(np.linalg.norm(self._eePos[:2] - self._canPos[:2]))

    def placeError(self):
        return float(np.linalg.norm(self._canPos[:2] - self._bowlPos[:2]))

    def _alignedForGrasp(self):
        if self._eePos is None:
            return False
        # The gripper always sits 3.3 cm above the object centre: the jaws rest on the tabletop,
        # so a lower command is unreachable. Only the horizontal offset is actionable.
        dz = self._eePos[2] - self._canPos[2]
        # Measured: a settled grasp sits 3.3 cm above the object centre (the jaws rest on the
        # table); the frames that missed were at 5.3-5.7 cm. The band below separates the two.
        return self.graspError() < self.graspTolerance and -0.02 < dz < 0.045

    def tick(self, t, eePos, canPos=None, bowlPos=None):
        """Advance the gripper state machine. Call once per control step, before acting."""
        dt = 0.0 if self._lastT is None else max(0.0, t - self._lastT)
        self._lastT = t
        self.observe(eePos, canPos, bowlPos)
        tEff = t - self._timeShift

        if not self._gripClosed and tEff >= self.tDescend:
            if self._alignedForGrasp():
                self._gripClosed = True
                self.closeTime = t
                print("[ref] close at t={:.2f} s, hand {:.3f} m from object".format(t, self.graspError()))
            elif tEff < self.tDescend + self.graspMaxWait:
                # Freeze the trajectory at the grasp pose until the hand arrives.
                self._timeShift += dt
            else:
                self._gripClosed = True
                self.closeTime = t
                print("[ref] close at t={:.2f} s UNALIGNED, hand {:.3f} m from object".format(
                    t, self.graspError()))

        if self.graspOnly or not self._gripClosed or self._opened:
            return
        tEff = t - self._timeShift
        if tEff < self.tTransfer:
            return
        # Release as soon as the object is over the bowl and low enough that the remaining drop
        # cannot bounce it out. Waiting for the nominal place time misses the window: the object
        # passed within 1.6 cm of the bowl at t=17 s but had drifted back out by t=17.7 s.
        lowEnough = self._canPos[2] < self._bowlPos[2] + 0.06
        if self.placeError() < self.placeTolerance and lowEnough:
            self._opened = True
            self.releaseTime = t
            print("[ref] release at t={:.2f} s, object {:.3f} m from bowl centre".format(
                t, self.placeError()))
        elif tEff >= self.tPlace - 0.05:
            if self._releaseWait < self.releaseMaxWait:
                # Hold at the place height and let the servo finish centring the object.
                self._releaseWait += dt
                self._timeShift += dt
            elif not self._gaveUp:
                # Never open the jaws while the object is far from the bowl: releasing there
                # throws it off the table. The episode ends holding the object and is marked
                # failed, which is honest supervision instead of a destructive label.
                self._gaveUp = True
                print("[ref] give up at t={:.2f} s, object {:.3f} m from bowl centre".format(
                    t, self.placeError()))

    def position(self, t):
        tEff = t - self._timeShift
        base = self._positionAt(tEff)
        # While lowering the object onto the bowl, correct for the residual offset between the
        # object and the bowl. The arm settles ~5 cm away from its Cartesian reference, so the
        # open-loop place point lands beside the bowl; here the object's true pose is used to
        # servo it in. Ground truth is available to the scripted expert, so this is legitimate.
        if (not self.graspOnly and self._gripClosed and not self._opened
                and tEff >= self.tTransfer):
            residual = self.bowlPos[:2] - self._canPos[:2]
            if 0.01 < np.linalg.norm(residual) < self.servoMaxOffset:
                base = base.copy()
                base[:2] += self.servoGain * residual
        return base

    def _positionAt(self, t):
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
        if self._opened:
            return self.plan.openValue
        if self._gripClosed:
            return self.plan.closeValue
        return self.plan.openValue

    def phaseName(self, t):
        t = t - self._timeShift
        if t < self.tApproach:
            return "approach"
        if t < self.tDescend:
            return "descend"
        if t < self.tClose:
            return "close"
        if t < self.tLift:
            return "lift"
        if self.graspOnly:
            return "hold"
        if t < self.tTransfer:
            return "transfer"
        if t < self.tPlace:
            return "place"
        if t < self.tRelease:
            return "release"
        return "retreat"
