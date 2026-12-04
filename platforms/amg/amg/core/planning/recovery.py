"""Independent stuck-recovery layer.

The FUEL exploration stack assumes the local planner can always start from a free pose.
When the base has already entered the inflation band, A* cannot build a path out. This
class owns that failure mode explicitly: it brakes, searches for a nearby ESDF-safe
retreat point, checks the straight escape segment, and flies a short slow linear
reference. It is not part of the frontier/tour policy and never changes frontier state.
"""

import numpy as np


class RecoveryConfig:
    failureLimit = 4
    clearanceTrigger = 0.25
    clearanceHold = 0.8
    clearanceSpeed = 0.08
    recoveryCooldown = 5.0
    targetClearance = 0.95
    lineClearance = 0.30
    ignoreEscapeDistance = 0.50
    radiusMin = 0.8
    radiusMax = 2.0
    radiusCount = 4
    angleCount = 16
    zOffsets = (-0.50, -0.25, 0.0, 0.25)
    minRetreatZ = 1.0
    retreatRepeatRadius = 0.55
    retreatMemory = 6
    holdTime = 0.6
    attemptCooldown = 1.0
    maxAttempts = 3
    flightSpeed = 0.15
    reachedTolerance = 0.30
    maxFlightTime = 8.0
    repeatLimit = 3
    repeatRadius = 0.35
    repeatBaseDistance = 0.80
    repeatWindow = 4.0
    suppressTime = 8.0
    suppressRadius = 0.45


class StuckRecovery:
    def __init__(self, cfg, avoidance, esdf, eventBus=None):
        self.cfg = cfg
        self.avoidance = avoidance
        self.esdf = esdf
        self.eventBus = eventBus
        self.active = False
        self.flightActive = False
        self.activeSince = -1e9
        self.lastAttempt = -1e9
        self.flightStart = -1e9
        self.escapeGoal = None
        self.attempts = 0
        self.failures = 0
        self.seenPlannerFailures = int(getattr(avoidance, "failedReplans", 0))
        self.lastGoal = None
        self.lastGoalTime = -1e9
        self.repeatCount = 0
        self.repeatStuck = False
        self.blockedGoal = None
        self.blockedUntil = -1e9
        self.recentRetreats = []
        self.lastBasePos = None
        self.lastUpdateTime = None
        self.lastGoalBasePos = None
        self.lowClearanceSince = None
        self.lastFinish = -1e9
        self.boundsMin = None
        self.boundsMax = None

    def setBounds(self, boundsMin, boundsMax):
        self.boundsMin = None if boundsMin is None else np.asarray(
            boundsMin, dtype=np.float64).reshape(3)
        self.boundsMax = None if boundsMax is None else np.asarray(
            boundsMax, dtype=np.float64).reshape(3)

    def noteGoal(self, goal, basePos, time):
        goal = np.asarray(goal, dtype=np.float64).reshape(3)
        basePos = np.asarray(basePos, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(basePos - goal)) > float(self.cfg.repeatBaseDistance):
            self.lastGoal = None
            self.repeatCount = 0
            self.lastGoalBasePos = basePos.copy()
            return
        if self.lastGoalBasePos is not None \
                and float(np.linalg.norm(basePos - self.lastGoalBasePos)) > 0.50:
            self.repeatCount = 0
        self.lastGoalBasePos = basePos.copy()
        if self.lastGoal is not None \
                and float(np.linalg.norm(goal - self.lastGoal)) <= float(self.cfg.repeatRadius) \
                and float(time) - self.lastGoalTime <= float(self.cfg.repeatWindow):
            self.repeatCount += 1
        else:
            self.repeatCount = 1
        self.lastGoal = goal.copy()
        self.lastGoalTime = float(time)
        if self.repeatCount >= int(self.cfg.repeatLimit):
            self.repeatStuck = True
            self.failures = max(self.failures, int(self.cfg.failureLimit))

    def noteReplan(self, ok):
        if ok:
            self.failures = 0

    def update(self, time, basePos, refPos, clearance, allow=True):
        if not allow:
            return self.active
        plannerFailures = int(getattr(self.avoidance, "failedReplans", 0))
        if plannerFailures > self.seenPlannerFailures:
            self.failures += plannerFailures - self.seenPlannerFailures
        self.seenPlannerFailures = plannerFailures

        basePos = np.asarray(basePos, dtype=np.float64).reshape(3)
        refPos = np.asarray(refPos, dtype=np.float64).reshape(3)
        actualClearance = float(clearance)
        if self.esdf is not None:
            distances, _ = self.esdf.queryEsdf(basePos.reshape(1, 3))
            if len(distances) > 0:
                actualClearance = float(distances[0])
        speed = 0.0
        if self.lastBasePos is not None:
            dt = float(time) - float(self.lastUpdateTime) if hasattr(self, "lastUpdateTime") else 0.0
            if dt > 1e-6:
                speed = float(np.linalg.norm(basePos - self.lastBasePos)) / dt
        self.lastBasePos = basePos.copy()
        self.lastUpdateTime = float(time)

        if not self.active:
            if float(time) - float(self.lastFinish) < float(self.cfg.recoveryCooldown):
                self.lowClearanceSince = None
                return False
            low = actualClearance < float(self.cfg.clearanceTrigger) \
                and speed < float(self.cfg.clearanceSpeed)
            if low:
                if self.lowClearanceSince is None:
                    self.lowClearanceSince = float(time)
            else:
                self.lowClearanceSince = None
            lowClearance = (self.lowClearanceSince is not None
                            and time - self.lowClearanceSince >= float(self.cfg.clearanceHold))
            if self.failures < int(self.cfg.failureLimit) and not lowClearance \
                    and not self.repeatStuck:
                return False
            self.begin(time, refPos)
            return True

        if self.flightActive:
            distance = float(np.linalg.norm(basePos - self.escapeGoal))
            if distance <= float(self.cfg.reachedTolerance) \
                    or actualClearance >= float(self.cfg.targetClearance):
                self.finish(time, "recovered")
                return False
            if time - self.flightStart > float(self.cfg.maxFlightTime):
                self.avoidance.holdCurrent(time, refPos)
                self.flightActive = False
                self.lastAttempt = time
                self.emit("recovery_failed", time, {
                    "reason": "escape_timeout",
                    "base": basePos.tolist(),
                    "goal": self.escapeGoal.tolist(),
                })
            return True

        if time - self.activeSince < float(self.cfg.holdTime):
            return True
        if time - self.lastAttempt < float(self.cfg.attemptCooldown):
            return True
        if self.attempts >= int(self.cfg.maxAttempts):
            return True

        candidate = self.findRetreat(basePos)
        self.lastAttempt = time
        self.attempts += 1
        if candidate is None:
            self.avoidance.holdCurrent(time, refPos)
            self.emit("recovery_attempt", time, {
                "status": "no_safe_point",
                "base": basePos.tolist(),
            })
            return True
        self.escapeGoal = candidate
        self.recentRetreats.append(candidate.copy())
        if len(self.recentRetreats) > int(self.cfg.retreatMemory):
            self.recentRetreats = self.recentRetreats[-int(self.cfg.retreatMemory):]
        self.avoidance.setGoal(candidate)
        self.avoidance.holdMode = False
        self.avoidance.reference.updateLinear(
            basePos, candidate, speed=float(self.cfg.flightSpeed), tStart=time)
        self.flightActive = True
        self.flightStart = time
        self.emit("recovery_attempt", time, {
            "status": "escape",
            "base": basePos.tolist(),
            "goal": candidate.tolist(),
        })
        return True

    def begin(self, time, refPos):
        self.active = True
        self.blockedGoal = self.lastGoal.copy() if self.lastGoal is not None else None
        self.flightActive = False
        self.activeSince = time
        self.lastAttempt = -1e9
        self.attempts = 0
        self.escapeGoal = None
        self.lastGoal = None
        self.repeatCount = 0
        self.repeatStuck = False
        self.avoidance.holdYaw = True
        self.avoidance.holdCurrent(time, refPos)
        self.emit("recovery_started", time, {
            "failures": self.failures,
            "holdPos": np.asarray(refPos, dtype=np.float64).tolist(),
        })

    def isSuppressed(self, goal, time):
        if self.blockedGoal is None or float(time) > self.blockedUntil:
            return False
        return bool(float(np.linalg.norm(np.asarray(goal, dtype=np.float64).reshape(3) - self.blockedGoal))
                    <= float(self.cfg.suppressRadius))

    def finish(self, time, reason):
        self.active = False
        self.flightActive = False
        self.escapeGoal = None
        self.failures = 0
        self.lastGoal = None
        self.repeatCount = 0
        self.blockedGoal = self.blockedGoal if self.blockedGoal is not None else self.lastGoal
        if self.blockedGoal is not None:
            self.blockedUntil = float(time) + float(self.cfg.suppressTime)
        self.repeatStuck = False
        self.avoidance.holdYaw = False
        self.lastFinish = float(time)
        self.emit("recovery_done", time, {"reason": reason})

    def findRetreat(self, basePos):
        if self.esdf is None:
            return None
        z = float(basePos[2])
        radii = np.linspace(float(self.cfg.radiusMin), float(self.cfg.radiusMax),
                            int(self.cfg.radiusCount))
        angles = np.linspace(-np.pi, np.pi, int(self.cfg.angleCount), endpoint=False)
        zOffsets = [float(offset) for offset in self.cfg.zOffsets]
        candidates = []
        for offset in zOffsets:
            candidateZ = max(float(self.cfg.minRetreatZ), z + offset)
            for radius in radii:
                for angle in angles:
                    candidates.append(basePos + np.array([
                        radius * np.cos(angle), radius * np.sin(angle),
                        candidateZ - z]))
        candidates = np.asarray(candidates, dtype=np.float64)
        if self.boundsMin is not None and self.boundsMax is not None:
            margin = float(self.cfg.lineClearance)
            inside = ((candidates >= self.boundsMin + margin) &
                      (candidates <= self.boundsMax - margin)).all(axis=1)
            candidates = candidates[inside]
            if candidates.shape[0] == 0:
                return None
        distances, _ = self.esdf.queryEsdf(candidates)
        order = np.argsort(-np.asarray(distances, dtype=np.float64))
        recent = list(getattr(self, "recentRetreats", []))
        for allowRepeat in (False, True):
            for index in order:
                candidate = candidates[index]
                if float(distances[index]) < float(self.cfg.targetClearance):
                    break
                if not allowRepeat and any(
                        float(np.linalg.norm(candidate - previous))
                        <= float(self.cfg.retreatRepeatRadius) for previous in recent):
                    continue
                if not self.escapeLineSafe(basePos, candidate):
                    continue
                return candidate.copy()
        return None

    def escapeLineSafe(self, start, end):
        distance = float(np.linalg.norm(end - start))
        if distance <= 1e-6:
            return False
        count = max(4, int(np.ceil(distance / 0.20)))
        points = np.linspace(start, end, count)
        distances, _ = self.esdf.queryEsdf(points)
        lengths = np.linspace(0.0, distance, count)
        mask = lengths >= float(self.cfg.ignoreEscapeDistance)
        if not np.any(mask):
            return True
        return bool(np.min(np.asarray(distances)[mask]) >= float(self.cfg.lineClearance))

    def emit(self, eventType, time, data):
        if self.eventBus is not None:
            self.eventBus.emit(eventType, time, data)
        print("[recovery] {} t={:.2f} {}".format(eventType, time, data), flush=True)