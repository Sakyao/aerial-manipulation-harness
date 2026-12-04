"""Obstacle-avoidance orchestrator: perception -> ESDF -> planner -> MPC avoidance terms.

The planner itself lives behind PlannerBase (planners/fastplanner, planners/egoplanner).
This class owns the replan triggers, the reference swap, the safety monitor, the ESDF
linearisation consumed by the MPC, and the visualiser exports. The sensors are read
through callbacks in the engine, so this module never imports Isaac directly.
"""

import numpy as np

from amg.core.planning.planners import PlannerFactory


class AvoidanceManager:
    # Reference samples per forward check (over the safety horizon).
    forwardSamples = 12

    def __init__(self, cfg, esdf, mpc, reference=None, goal=None, nominalQuat=None):
        self.cfg = cfg
        self.esdf = esdf
        self.mpc = mpc
        self.reference = reference
        self.goal = np.asarray(goal, dtype=np.float64) if goal is not None else None
        self.nominalQuat = nominalQuat
        self.planner = None
        self.plannerKind = PlannerFactory.normalizeKind(cfg.plannerKind)
        self.vizMargin = float(cfg.astarMargin)
        self.lastReplanTime = -1e9
        self.replanPeriod = 1.0 / max(cfg.avoidHz, 1e-6)
        # Collision-triggered replans are rate-limited independently of the periodic trigger.
        self.minReplanInterval = cfg.minReplanInterval
        # Hysteresis latch: after a collision-triggered replan the trigger stays disarmed until
        # clearance recovers above replanCollisionMargin + replanHysteresis, so a persistently
        # low clearance (hovering next to an obstacle) fires the planner only once.
        self.collisionReplanArmed = True
        # Last EE position seen by replan; used to stop replanning once the goal is reached.
        self.lastEePos = None
        self.lastClearance = np.inf
        self.replanCount = 0
        self.failedReplans = 0
        self.pathYaw = None
        self.lastYawTime = None
        self.enabled = True
        self.holdMode = False
        self.holdYaw = False
        self.forcedYaw = None
        self.path = []
        # Planner-specific replay anchor state (distance-triggered replans).
        self.lastReplanAnchor = None
        # Replan timing (ms), for the end-of-run statistics.
        self.replanMillis = []
        # Unified grid exports for the visualisers (every planner feeds these).
        self.gridView = None
        self.gridRes = None
        self.gridMin = None
        self.visited = []

    def buildPlanner(self):
        self.planner = PlannerFactory.build(self.plannerKind, self.cfg, self.esdf)
        self.vizMargin = float(self.planner.vizMargin)
        self.syncVizFromPlanner()
        return self.planner

    def setGoal(self, goal, yaw=None):
        # Exploration swaps goals at a much lower cadence than the fallback replan period;
        # resetting the triggers makes the next explicit replan immediate instead of waiting
        # for a stale anchor/period to expire.
        self.goal = None if goal is None else np.asarray(goal, dtype=np.float64).reshape(3)
        self.forcedYaw = None if yaw is None else float(yaw)
        self.holdMode = False
        self.lastReplanTime = -1e9
        self.lastReplanAnchor = None
        self.lastEePos = None
        self.collisionReplanArmed = True
        if self.planner is not None and hasattr(self.planner, "setGoal"):
            self.planner.setGoal(self.goal)

    def holdCurrent(self, time, position=None):
        # Brake to the current reference position and latch holdMode so exploration and
        # fallback triggers cannot keep replanning. A failed braking plan leaves an empty
        # trajectory anchored at the current reference.
        if self.reference is None:
            return False
        start = self.reference.position(time)
        target = start
        if position is not None:
            candidate = np.asarray(position, dtype=np.float64).reshape(3)
            if float(np.linalg.norm(candidate - start)) <= self.cfg.reanchorDistance:
                target = candidate
        self.holdMode = True
        self.forcedYaw = None
        self.goal = np.asarray(target, dtype=np.float64).reshape(3)
        ok = self.replan(start, time, accOverride=np.zeros(3))
        if not ok:
            if hasattr(self.reference, "spline"):
                self.reference.spline = None
                self.reference.center = start.copy()
                self.reference.tableTimes = None
                self.reference.tablePositions = None
            elif hasattr(self.reference, "updateWaypoints"):
                self.reference.updateWaypoints([start], tStart=time)
        return ok

    def dueReplan(self, time, clearance=None):
        if self.holdMode:
            return False
        # Once the EE sits at the goal the reference holds at the path end, so replanning
        # would only churn the planner.
        if self.atGoal(time):
            return False
        dt = time - self.lastReplanTime
        # Collision trigger is unaffected by the hysteresis latch arming state.
        if clearance is not None:
            margin = self.cfg.replanCollisionMargin
            if clearance >= margin + self.cfg.replanHysteresis:
                self.collisionReplanArmed = True
            if self.collisionReplanArmed and 0.0 <= clearance < margin and dt >= self.minReplanInterval:
                self.collisionReplanArmed = False
                return True
        if self.plannerKind in ("fastplanner", "egoplanner"):
            # Distance cadence + trajectory-exhaustion + slow fallback. A local-horizon plan
            # can stop short of the goal, so there is no "close to goal -> no replan"
            # suppression; a failed replan leaves lastReplanTime untouched so the fallback
            # (or a safety event) retries soon after.
            if dt >= self.minReplanInterval:
                if self.lastReplanAnchor is not None and self.reference is not None:
                    travelled = float(np.linalg.norm(self.reference.position(time) - self.lastReplanAnchor))
                    if travelled >= self.cfg.replanDistance:
                        return True
                if self.reference is not None and hasattr(self.reference, "remaining"):
                    if self.reference.remaining(time) <= self.cfg.replanHoldTime:
                        return True
            if dt >= self.cfg.replanFallbackPeriod:
                return True
            return False
        # Grid fallback keeps the legacy periodic trigger.
        if dt >= self.replanPeriod:
            return True
        return False

    def atGoal(self, time=None):
        if self.goal is None:
            return False
        if time is not None and self.reference is not None:
            position = self.reference.position(float(time))
        elif self.lastEePos is not None:
            position = self.lastEePos
        else:
            return False
        return float(np.linalg.norm(position - self.goal)) < self.cfg.goalTolerance

    def forwardCheck(self, time):
        # Event-triggered collision prediction (Fast-Planner checkTrajCollision, trimmed):
        # sample the current reference over [time + safetySkipTime, time + horizon],
        # batch-query the ESDF and report the minimum clearance. Skipping the already
        # committed stretch avoids a permanent trigger when the reference legitimately skims
        # an obstacle it is flying past. The horizon is capped in space (like Fast-Planner's
        # 6 m lookahead); at low speed the time window dominates, at cruise speed the range
        # does.
        if self.reference is None or not hasattr(self.reference, "position") or self.esdf is None:
            return False, np.inf
        horizon = self.cfg.safetyHorizonTime
        vRef = 0.0
        if hasattr(self.reference, "velocity"):
            try:
                vRef = float(np.linalg.norm(self.reference.velocity(time)))
            except Exception:
                vRef = 0.0
        if vRef > 1e-3:
            horizon = min(horizon, self.cfg.safetyHorizonRange / max(vRef, 0.1))
        skip = min(float(self.cfg.safetySkipTime), 0.5 * horizon)
        start = time + skip
        end = max(start + 0.5 * horizon, time + horizon)
        times = np.linspace(start, end, self.forwardSamples)
        points = np.asarray([self.reference.position(float(t)) for t in times], dtype=np.float64)
        distances, _ = self.esdf.queryEsdf(points)
        minDist = float(np.min(distances)) if len(distances) > 0 else np.inf
        return minDist < self.cfg.safetyMargin, minDist

    def replan(self, startPos, time, speedScale=None, accOverride=None):
        # Rebuild the reference from the current anchor. speedScale is a time dilation
        # (trajectory planners: reference time axis, grid: path-speed multiplier); a failed
        # replan keeps the old reference untouched.
        if self.goal is None:
            return False
        if self.planner is None:
            self.buildPlanner()
        startPos = np.asarray(startPos, dtype=np.float64).reshape(3)
        self.lastEePos = startPos
        v0 = np.zeros(3)
        if self.planner.providesVelocity and self.cfg.kinoVelocityContinuity \
                and self.reference is not None and hasattr(self.reference, "velocity"):
            v0 = np.asarray(self.reference.velocity(time), dtype=np.float64)
        a0 = np.zeros(3)
        if self.planner.providesAcceleration and self.reference is not None \
                and hasattr(self.reference, "acceleration") and accOverride is None:
            a0 = np.asarray(self.reference.acceleration(time), dtype=np.float64)
        elif accOverride is not None:
            a0 = np.asarray(accOverride, dtype=np.float64).reshape(3)
        scale = 1.0 if speedScale is None else float(speedScale)
        out = self.planner.replan(startPos, v0, self.goal, time, scale, startAcc=a0)
        self.syncVizFromPlanner()
        if out is None:
            # Throttle retries: a failed replan keeps the old reference running, and the
            # very next perception tick would otherwise retry immediately.
            self.failedReplans += 1
            self.lastReplanTime = time
            return False
        self.lastReplanAnchor = startPos.copy()
        self.lastReplanTime = time
        self.replanCount += 1
        self.path = out.path
        millis = out.stats.get("totalMs")
        if millis is not None:
            self.replanMillis.append(float(millis))
        if self.reference is not None and self.forcedYaw is not None:
            self.applyYaw(self.forcedYaw, time)
        elif self.cfg.facePathDirection and self.reference is not None:
            if out.spline is not None:
                self.faceTrajectory(out.spline, time)
            else:
                self.facePath(out.path, time)
        if self.reference is not None:
            if out.spline is not None and hasattr(self.reference, "updateTrajectory"):
                self.reference.updateTrajectory(out.spline, tStart=time, speedScale=out.speedScale)
            elif hasattr(self.reference, "updateWaypoints") and out.waypointsSpeed is not None:
                self.reference.updateWaypoints(out.path, speed=out.waypointsSpeed, tStart=time)
        return True

    def syncVizFromPlanner(self):
        if self.planner is None:
            return
        self.gridView = self.planner.gridView
        self.gridRes = self.planner.gridRes
        self.gridMin = self.planner.gridMin
        self.visited = np.asarray(self.planner.visited, dtype=np.float64).reshape(-1, 3)
        self.path = np.asarray(self.planner.path, dtype=np.float64).reshape(-1, 3)

    def facePath(self, path, time=None):
        # Grid mode: point the nose along the first few waypoints.
        pts = np.asarray(path, dtype=np.float64).reshape(-1, 3)
        ahead = pts[min(3, len(pts) - 1)] - pts[0]
        if np.hypot(ahead[0], ahead[1]) < 0.2:
            return
        self.applyYaw(float(np.arctan2(ahead[1], ahead[0])), time)

    def faceTrajectory(self, traj, time=None):
        # Trajectory mode: time-based lookahead, clamped to the trajectory end so a short
        # horizon shot still yields a usable heading.
        ahead = traj.positionAt(min(self.cfg.yawLookahead, traj.duration)) - traj.positionAt(0.0)
        if np.hypot(ahead[0], ahead[1]) < 0.2:
            return
        self.applyYaw(float(np.arctan2(ahead[1], ahead[0])), time)

    def applyYaw(self, yaw, time=None, force=False):
        # Low-pass the yaw across replans so the reference orientation cannot jump; the EE
        # reference for a level base at yaw phi is Rz(phi) * nominalQuat (see AvoidanceParams).
        # Keep the stored yaw on the principal branch: an unwrapped value (e.g. 401 deg)
        # makes the blend wind up across a full turn instead of taking the short path.
        from scipy.spatial.transform import Rotation

        yaw = float(yaw)
        if self.pathYaw is not None:
            delta = (yaw - self.pathYaw + np.pi) % (2.0 * np.pi) - np.pi
            yaw = self.pathYaw + self.cfg.pathYawBlend * delta
            if time is not None and not force and self.lastYawTime is not None:
                dt = max(0.0, float(time) - float(self.lastYawTime))
                rate = float(getattr(self.cfg, "pathYawRateLimit", 0.0))
                if rate > 0.0 and dt > 0.0:
                    delta = (yaw - self.pathYaw + np.pi) % (2.0 * np.pi) - np.pi
                    yaw = self.pathYaw + float(np.clip(delta, -rate * dt, rate * dt))
        if time is not None:
            self.lastYawTime = float(time)
        yaw = (yaw + np.pi) % (2.0 * np.pi) - np.pi
        self.pathYaw = yaw
        nominal = self.reference.nominalQuat
        eeRot = Rotation.from_euler("z", yaw) * Rotation.from_quat(
            [nominal[1], nominal[2], nominal[3], nominal[0]])
        xyzw = eeRot.as_quat()
        self.reference.levelQuat = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])

    def sampleEsdfHorizon(self, eePosRefs, basePosRefs, clearance):
        # Query the ESDF at the base and EE reference positions over the horizon and pack the
        # linearisation [distance, grad_x, grad_y, grad_z] for the MPC. Distances are clipped to
        # a bounded band and gradients are normalised, so the first-order clearance term stays
        # well scaled for the QP (an unbounded distance/gradient makes the NLP ill-conditioned).
        n = len(eePosRefs)
        baseQuery = np.asarray(basePosRefs, dtype=np.float64).reshape(-1, 3)
        eeQuery = np.asarray(eePosRefs, dtype=np.float64).reshape(-1, 3)
        baseDist, baseGrad = self.esdf.queryEsdf(baseQuery)
        eeDist, eeGrad = self.esdf.queryEsdf(eeQuery)
        esdfBase = self.packLinearisation(baseDist, baseGrad)
        esdfEe = self.packLinearisation(eeDist, eeGrad)
        clearanceArr = np.full(n, clearance)
        self.lastClearance = float(min(np.min(baseDist), np.min(eeDist))) if n > 0 else np.inf
        return esdfBase, esdfEe, clearanceArr

    def sampleBaseEsdfHorizon(self, basePosRefs, clearance):
        refs = np.asarray(basePosRefs, dtype=np.float64).reshape(-1, 3)
        distances, gradients = self.esdf.queryEsdf(refs)
        esdfBase = self.packLinearisation(distances, gradients)
        clearanceArr = np.full(len(refs), clearance)
        self.lastClearance = float(np.min(distances)) if len(distances) > 0 else np.inf
        return esdfBase, clearanceArr

    def packLinearisation(self, distances, gradients):
        # Clip each distance into [bandMin, bandMax] and keep only the direction of the gradient
        # (unit vector) so the linear clearance term is O(distance) in magnitude.
        bandMax = self.cfg.clearanceBand
        distances = np.clip(np.asarray(distances, dtype=np.float64), 0.0, bandMax)
        gradients = np.asarray(gradients, dtype=np.float64).reshape(-1, 3)
        norms = np.linalg.norm(gradients, axis=1, keepdims=True)
        safe = np.where(norms > 1e-6, norms, 1.0)
        gradients = np.where(norms > 1e-6, gradients / safe, 0.0)
        return np.concatenate([distances.reshape(-1, 1), gradients], axis=1)