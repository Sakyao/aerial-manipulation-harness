"""Privileged shelf expert and scoring for extraction and placement."""

from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation

from amg.cfgops.grasp.shelf import (
    BOWL_INNER_RADIUS,
    BOWL_WALL_HEIGHT,
    FRONT_X,
    PICK_SURFACE_Z,
    TIER_CEILINGS,
    TIER_SURFACES,
)
from amg.core.model.gripper import GripperConfig
from amg.core.planning.references import EeReference


def hasPayload(aperture):
    # An empty gripper drives to 0.002 m, while a 5 cm object stops both fingers
    # around 0.025 m. The lift and object motion checks supply the other evidence.
    return 0.009 < aperture < 0.045


def payloadPoints(size, shape):
    if shape == "cylinder":
        angles = np.arange(32) * 2 * np.pi / 32
        ring = 0.5 * size[0] * np.column_stack((np.cos(angles), np.sin(angles)))
        return np.vstack([np.column_stack((ring, np.full(len(ring), z)))
                          for z in (-0.5 * size[2], 0.5 * size[2])])
    return 0.5 * np.asarray(size) * np.array(list(product((-1, 1), repeat=3)))


def orientedPoints(points, rotation):
    if rotation is None:
        return points
    w, x, y, z = rotation
    return Rotation.from_quat([x, y, z, w]).apply(points)


class ShelfExtraction:
    holdRequired = 0.6

    def __init__(self, itemSize, surfaceZ=None):
        # The item may stand on any tier, so the board it rests on decides the height the
        # extraction check has to clear. Defaults to the middle board for older callers.
        self.surfaceZ = PICK_SURFACE_Z if surfaceZ is None else float(surfaceZ)
        self.objectRadius = 0.5 * np.linalg.norm(itemSize)
        self.minimumZ = self.surfaceZ + 0.5 * itemSize[2] + 0.018
        self.heldSince = None
        self.heldSeconds = 0.0

    def clearOfShelf(self, target):
        return target[0] + self.objectRadius < FRONT_X - 0.015 and target[2] >= self.minimumZ

    def update(self, t, ee, target, aperture, closed):
        extracted = (closed and hasPayload(aperture) and self.clearOfShelf(target)
                     and np.linalg.norm(ee - target) < 0.085)
        if not extracted:
            self.heldSince = None
            self.heldSeconds = 0.0
            return False
        if self.heldSince is None:
            self.heldSince = t
        self.heldSeconds = t - self.heldSince
        return self.heldSeconds + 1e-8 >= self.holdRequired


class ShelfPickPlace:
    settleRequired = 0.6

    def __init__(self, item, surfaceZ, bowlCenter):
        self.extraction = ShelfExtraction(item.size, surfaceZ)
        self.bowlCenter = np.asarray(bowlCenter)
        self.points = payloadPoints(item.size, item.shape)
        self.extracted = False
        self.heldSeconds = 0.0
        self.settledSince = None
        self.settledSeconds = 0.0
        self.previous = None

    def update(self, t, ee, target, aperture, closed, rotation=None):
        if not self.extracted:
            self.extracted = self.extraction.update(t, ee, target, aperture, closed)
            self.heldSeconds = self.extraction.heldSeconds

        speed = float("inf")
        if self.previous is not None and t > self.previous[0]:
            speed = np.linalg.norm(target - self.previous[1]) / (t - self.previous[0])
        self.previous = (t, target.copy())
        settled = False
        if self.extracted and not closed and aperture >= 0.045 and speed < 0.035:
            relative = orientedPoints(self.points, rotation) + (target - self.bowlCenter)
            bottom = relative[:, 2].min()
            settled = (np.linalg.norm(relative[:, :2], axis=1).max() < BOWL_INNER_RADIUS - 0.002
                       and -0.009 < bottom < 0.014
                       and np.linalg.norm(ee - target) > 0.10)
        if not settled:
            self.settledSince = None
            self.settledSeconds = 0.0
            return False
        if self.settledSince is None:
            self.settledSince = t
        self.settledSeconds = t - self.settledSince
        return self.settledSeconds + 1e-8 >= self.settleRequired


class ShelfExpertReference(EeReference):
    """Extract straight ahead and optionally carry the payload to the bowl."""

    # The MPC holds the end-effector ~3.2 cm above its commanded height (measured: raising
    # this offset by 1.4 cm raised the EE by exactly 1.4 cm, so the error is a fixed bias).
    # A positive grasp offset stacked on top of that bias pushed the insert-phase error to
    # 5.2 cm against a 4.0 cm tolerance and the rollout timed out without ever closing.
    # Commanding the object centre lands the fingertips ~3 cm above it, which is where the
    # jaws actually close around the item. Verified on blue_box and yellow_can.
    _graspOffsetZ = 0.0
    _liftHeight = 0.045
    _standoffX = FRONT_X - 0.14
    _withdrawX = FRONT_X - 0.23
    # The drone start height is fixed while the target may sit on any tier, so approach
    # and withdraw now cover up to ~0.5 m of vertical travel.
    _timeout = {
        "approach": 8.0, "insert": 7.0, "close": 1.0, "lift": 3.0, "withdraw": 8.0,
        "hold": 2.0, "backoff": 6.0, "transit_height": 8.0, "carry": 18.0,
        "lower": 6.0, "release": 2.0, "retreat": 6.0,
    }

    def __init__(self, start, target, itemSize, surfaceZ=None, bowlCenter=None, itemShape="box"):
        super().__init__(start)
        self.surfaceZ = PICK_SURFACE_Z if surfaceZ is None else float(surfaceZ)
        tier = int(np.argmin([abs(self.surfaceZ - s) for s in TIER_SURFACES]))
        self.ceiling = TIER_CEILINGS[tier]
        self.itemSize = np.asarray(itemSize)
        self.extraction = ShelfExtraction(itemSize, self.surfaceZ)
        self.bowlCenter = None if bowlCenter is None else np.asarray(bowlCenter)
        self.points = payloadPoints(itemSize, itemShape)
        self.correction = np.zeros(3)
        self.targetHome = np.asarray(target).copy()
        self.gripper = GripperConfig.openValue
        self.phase = "approach"
        self.failure = None
        self._eeLast = np.asarray(start).copy()
        self._lastTime = 0.0
        self._alignedSince = None
        self._graspGoal = None
        self._startPhase("approach", 0.0, start, self._approachPoint(target), 0.18)

    def _graspPoint(self, target):
        return np.asarray(target) + [0.0, 0.0, self._graspOffsetZ]

    def _approachPoint(self, target):
        goal = self._graspPoint(target)
        goal[0] = self._standoffX
        return goal

    def _segment(self, t, start, goal, speed):
        self.segmentTime = t
        self.start = np.array(start, dtype=float)
        self.goal = np.array(goal, dtype=float)
        # The maximum speed of smoothstep interpolation is 1.5 times the average.
        self.segmentDuration = max(0.12, 1.5 * np.linalg.norm(self.goal - self.start) / speed)

    def _startPhase(self, phase, t, start, goal, speed):
        self.phase = phase
        self.phaseStart = t
        self._alignedSince = None
        self._segment(t, start, goal, speed)

    def _fail(self, reason):
        self.failure = reason

    def position(self, t):
        u = np.clip((t - self.segmentTime) / self.segmentDuration, 0.0, 1.0)
        return self.start + (u * u * (3.0 - 2.0 * u)) * (self.goal - self.start) + self.correction

    def gripperAt(self, t):
        return self.gripper

    def phaseName(self, t):
        return self.phase

    def atGoal(self, t, ee, speed, xyTolerance=0.040):
        error = ee - self.goal
        # The stock controller can settle a few centimetres above the Z reference.
        return (t >= self.segmentTime + self.segmentDuration and speed < 0.050
                and np.linalg.norm(error[:2]) < xyTolerance and abs(error[2]) < 0.050)

    def update(self, t, ee, target, aperture, rotation=None):
        ee = np.asarray(ee)
        target = np.asarray(target)
        elapsed = t - self.phaseStart
        dt = t - self._lastTime
        speed = np.linalg.norm(ee - self._eeLast) / dt if dt > 0 else 0.0
        self._eeLast, self._lastTime = ee.copy(), t
        phase = self.phase
        if elapsed > self._timeout[phase]:
            self._fail(f"{phase}_timeout")
            return

        if phase in ("approach", "insert", "close"):
            if (target[2] < self.surfaceZ + 0.5 * self.itemSize[2] - 0.025
                    or np.linalg.norm(target - self.targetHome) > 0.10):
                self._fail("target_displaced")
                return
        elif phase not in ("release", "retreat") and (
            not hasPayload(aperture) or np.linalg.norm(ee - target) > 0.10
        ):
            self._fail("payload_lost")
            return

        if phase == "approach":
            goal = self._approachPoint(target)
            if np.linalg.norm(goal - self.goal) > 0.007:
                self._segment(t, ee, goal, 0.18)
            if self.atGoal(t, ee, speed, xyTolerance=0.030):
                self._startPhase("insert", t, self.goal, self._graspPoint(target), 0.12)
        elif phase == "insert":
            goal = self._graspPoint(target)
            if np.linalg.norm(goal - self.goal) > 0.007:
                self._segment(t, ee, goal, 0.12)
            error = ee - target
            # 20 mm lateral: the MPC keeps a steady-state offset that grows with reach, and
            # a deep target (x=0.446) sat at 16.5 mm against the old 16 mm bound -- stopped,
            # not still converging. The goods are ~50 mm across, so a 20 mm centre error
            # still closes the jaws on both flanks.
            aligned = (np.linalg.norm(error[:2]) < 0.020
                       and -0.008 < error[2] < 0.040 and speed < 0.050)
            if not aligned:
                self._alignedSince = None
            elif self._alignedSince is None:
                self._alignedSince = t
            elif t - self._alignedSince >= 0.12:
                self._graspGoal = self._graspPoint(target)
                self.gripper = GripperConfig.closeValue
                self._startPhase("close", t, self.goal, self._graspGoal, 0.055)
        elif phase == "close":
            if elapsed >= 0.45 and hasPayload(aperture):
                goal = self._graspGoal + [0.0, 0.0, self._liftHeight]
                # Keep the payload and gripper clear of the board above THIS tier. The top
                # tier is open, so its ceiling is infinite and the clamp is a no-op. Using
                # the middle tier's ceiling everywhere turned a top-tier lift into a
                # descent, so the phase always timed out.
                goal[2] = min(goal[2], self.ceiling - 0.5 * self.itemSize[2] - 0.045)
                self._startPhase("lift", t, self.goal, goal, 0.065)
        elif phase == "lift":
            lifted = target[2] > self.targetHome[2] + 0.025
            if lifted and self.atGoal(t, ee, speed, xyTolerance=0.030):
                goal = self.goal.copy()
                goal[0] = self._withdrawX
                self._startPhase("withdraw", t, self.goal, goal, 0.14)
        elif phase == "withdraw":
            if self.extraction.clearOfShelf(target) and self.atGoal(t, ee, speed):
                self._startPhase("hold", t, self.goal, self.goal, 0.065)
        elif phase == "hold":
            if self.bowlCenter is not None and self.extraction.update(t, ee, target, aperture, True):
                goal = self.goal.copy()
                goal[0] = self.bowlCenter[0]
                self._startPhase("backoff", t, self.goal, goal, 0.14)
        elif phase == "backoff":
            if self.atGoal(t, ee, speed):
                goal = self.goal.copy()
                goal[2] = self.bowlCenter[2] + BOWL_WALL_HEIGHT + 0.15
                self._startPhase("transit_height", t, self.goal, goal, 0.13)
        elif phase == "transit_height":
            if self.atGoal(t, ee, speed):
                goal = self.goal.copy()
                goal[1] = self.bowlCenter[1]
                self._startPhase("carry", t, self.goal, goal, 0.18)
        elif phase == "carry":
            if self.atGoal(t, ee, speed):
                self._carryGoal = self.goal.copy()
                points = orientedPoints(self.points, rotation)
                bottomOffset = points[:, 2].min()
                # Use a shallow drop while keeping the fingers above the rim, even
                # if the object is held a little higher or lower between the jaws.
                self._releaseBottom = max(0.026, BOWL_WALL_HEIGHT + 0.025
                                          + bottomOffset - (ee[2] - target[2]))
                desired = self.bowlCenter + [0.0, 0.0, self._releaseBottom - bottomOffset]
                goal = self.goal + (desired - target)
                self._startPhase("lower", t, self.goal, goal, 0.075)
        elif phase == "lower":
            if t < self.segmentTime + self.segmentDuration:
                return
            delta = target - self.bowlCenter
            bottom = delta[2] + orientedPoints(self.points, rotation)[:, 2].min()
            error = np.array([-delta[0], -delta[1], self._releaseBottom - bottom])
            self.correction = np.clip(self.correction + dt * np.clip(2 * error, -0.045, 0.045),
                                      -0.06, 0.06)
            rimClearance = ee[2] - self.bowlCenter[2] - BOWL_WALL_HEIGHT
            aligned = (np.linalg.norm(delta[:2]) < 0.030
                       and np.linalg.norm(ee[:2] - self.bowlCenter[:2]) < 0.045
                       and 0.010 < bottom < 0.055 and rimClearance > 0.020
                       and speed < 0.040)
            if not aligned:
                self._alignedSince = None
            elif self._alignedSince is None:
                self._alignedSince = t
            elif t - self._alignedSince >= 0.15:
                goal = self.goal + self.correction
                self.correction.fill(0)
                self.gripper = GripperConfig.openValue
                self._startPhase("release", t, goal, goal, 0.065)
        elif phase == "release":
            if elapsed >= 0.45 and aperture >= 0.045:
                goal = self.goal.copy()
                goal[2] = self._carryGoal[2]
                self._startPhase("retreat", t, self.goal, goal, 0.10)
