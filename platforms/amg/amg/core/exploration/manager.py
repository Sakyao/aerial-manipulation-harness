"""FUEL-style exploration state machine: frontier -> viewpoint -> tour -> replan.

The manager owns *where* to fly next. ``AvoidanceManager`` owns *how* to fly there.
There is no grid sweep, no stagnation timer and no failure blacklist: the next goal is
always selected from the current frontier clusters and their sampled viewpoints.
"""

import numpy as np
from time import perf_counter

from amg.core.exploration.frontier import FrontierConfig, FrontierMap
from amg.core.exploration.headingplanner import HeadingConfig, TrajectoryHeadingPlanner
from amg.core.exploration.target_manager import TargetConfig
from amg.core.exploration.pathcost3d import FrontierPathCost3D
from amg.core.exploration.tour import TourPlanner
from amg.core.exploration.viewpoint import ViewpointConfig, ViewpointSampler
from amg.core.planning.recovery import RecoveryConfig, StuckRecovery


class ExploreConfig:
    exploreHz = 2.0
    minPlanInterval = 0.5
    replanPeriod = 1.5
    maxVel = 2.0
    viewpointTolerance = 0.5
    minViewFinishFraction = 0.2
    pathClearance = 0.9
    recoveryEnabled = True
    headingPlanner = False
    scanEnabled = False
    scanTime = 4.0
    scanRangeDeg = 180.0
    refinedTopK = 7
    refinedRadius = 5.0
    viewpointMaxDecay = 0.8
    holdAfterDone = 5.0
    stopAfterFound = 5.0
    frontierLogPeriod = 2.0
    autoTrigger = True
    targetPolicy = "first"
    farGoalDistance = 5.0
    intermediateDistance = 4.0
    nearGoalDistance = 1.5

    def __init__(self):
        self.frontier = FrontierConfig()
        self.viewpoint = ViewpointConfig()
        self.target = TargetConfig()
        self.heading = HeadingConfig()
        self.recovery = RecoveryConfig()


class ExploreManager:
    STATE_INIT = "INIT"
    STATE_PLAN = "PLAN"
    STATE_EXEC = "EXEC"
    STATE_SCAN = "SCAN"
    STATE_FINISH = "FINISH"
    STATE_INTERRUPTED = "INTERRUPTED"

    def __init__(self, cfg, avoidance, eventBus=None):
        self.cfg = cfg
        self.avoidance = avoidance
        self.eventBus = eventBus
        self.reference = avoidance.reference if avoidance is not None else None
        self.frontierMap = FrontierMap(cfg.frontier, avoidance.esdf)
        self.viewpointSampler = ViewpointSampler(cfg.viewpoint, avoidance.esdf)
        self.pathCost = FrontierPathCost3D(
            self.frontierMap, clearance=float(getattr(cfg, "pathClearance", 0.21)))
        self.tourPlanner = TourPlanner(self.pathCost)
        self.tourPlanner.refinedNum = int(getattr(cfg, "refinedTopK", 7))
        self.tourPlanner.refinedRadius = float(getattr(cfg, "refinedRadius", 5.0))
        self.tourPlanner.maxDecay = float(getattr(cfg, "viewpointMaxDecay", 0.8))
        self.tourPlanner.maxVel = float(getattr(cfg, "maxVel", 2.0))
        self.tourPlanner.minCandidateDist = float(cfg.viewpoint.minCandidateDist)
        self.tourPlanner.topViewNum = int(cfg.viewpoint.topViewNum)
        self.headingPlanner = None
        if bool(getattr(cfg, "headingPlanner", False)):
            self.headingPlanner = TrajectoryHeadingPlanner(
                self.frontierMap, cfg.viewpoint.fovDeg, cfg.heading)
        self.recovery = None
        if bool(getattr(cfg, "recoveryEnabled", True)):
            self.recovery = StuckRecovery(
                cfg.recovery, avoidance, avoidance.esdf, eventBus=eventBus)
            self.recovery.setBounds(self.frontierMap.boxMin, self.frontierMap.boxMax)

        self.state = self.STATE_INIT
        self.clusters = []
        self.dormantFrontiers = set()
        self.tour = None
        self.refined = []
        self.target = None
        self.currentYaw = 0.0
        self.lastFrontierTime = -1e9
        self.lastPlanTime = -1e9
        self.lastFrontierLog = -1e9
        self.startTime = None
        self.finishTime = None
        self.interruptTime = None
        self.interruptTarget = None
        self.planCount = 0
        self.failedPlans = 0
        self.lastStats = {}
        self.triggered = False
        self.lastUpdateTime = 0.0
        self.activeGoal = None
        self.scanStart = -1e9
        self.scanBaseYaw = 0.0
        self.scanDuration = 0.0

    def start(self, time):
        if self.startTime is not None:
            return
        self.startTime = float(time)
        self.triggered = True
        if self.eventBus is not None:
            self.eventBus.emit("exploration_started", time, {
                "boxMin": self.frontierMap.boxMin.tolist(),
                "boxMax": self.frontierMap.boxMax.tolist(),
            })

    def update(self, time, basePos, refPos, clearance=np.inf, allowReplan=True, yaw=0.0):
        if self.state in (self.STATE_FINISH, self.STATE_INTERRUPTED):
            return False
        if not self.triggered:
            if not self.cfg.autoTrigger:
                return False
            self.start(time)

        basePos = np.asarray(basePos, dtype=np.float64).reshape(3)
        refPos = np.asarray(refPos, dtype=np.float64).reshape(3)
        self.currentYaw = float(yaw)
        self.lastUpdateTime = float(time)
        replanned = False

        clearance = np.inf if clearance is None else float(clearance)
        if self.state == self.STATE_SCAN:
            self.scanStep(time, refPos)
            return False

        if self.recovery is not None:
            recoveryWasActive = self.recovery.active or self.recovery.flightActive
            recoveryHandled = self.recovery.update(
                time, basePos, refPos, clearance, allow=True)
            if recoveryHandled or recoveryWasActive:
                if self.recovery.active or self.recovery.flightActive:
                    return True
                self.target = None
                self.activeGoal = None
                self.state = self.STATE_PLAN
                return False

        if (self.state == self.STATE_INIT and
                time - self.lastFrontierTime >= 1.0 / max(self.cfg.exploreHz, 1e-6)):
            self.refreshFrontiers(basePos, time)

        if self.state == self.STATE_INIT:
            self.state = self.STATE_PLAN

        # FUEL replans the global tour periodically while the current trajectory is
        # executing, not only after reaching a viewpoint.
        if (self.state == self.STATE_EXEC and self.target is not None and allowReplan and
                time - self.lastPlanTime >= float(self.cfg.replanPeriod)):
            self.state = self.STATE_PLAN

        if self.state == self.STATE_EXEC:
            if self.target is None:
                self.state = self.STATE_PLAN
            else:
                replanned = self.execStep(time, refPos, basePos, clearance, allowReplan)
                if self.state != self.STATE_EXEC:
                    return replanned

        if self.state == self.STATE_PLAN:
            if not allowReplan:
                return False
            replanned = self.planStep(time, refPos, basePos)
        return replanned

    def refreshFrontiers(self, position, time):
        clusters = self.frontierMap.update(position)
        self.clusters = [
            cluster for cluster in clusters
            if self.frontierMap.coverageFraction(cluster) >= float(self.cfg.minViewFinishFraction)
        ]
        self.dormantFrontiers = {
            int(cluster.id) for cluster in self.frontierMap.dormantFrontiers}
        self.lastFrontierTime = time
        stats = self.frontierMap.stats()
        stats["dormant"] = len(self.dormantFrontiers)
        self.lastStats = stats
        if time - self.lastFrontierLog >= float(self.cfg.frontierLogPeriod):
            self.lastFrontierLog = time
            if self.eventBus is not None:
                self.eventBus.emit("frontier_update", time, {
                    "clusters": len(self.clusters),
                    "dormant": int(stats["dormant"]),
                    "known": stats["knownFraction"],
                    "free": stats["freeFraction"],
                    "queryMs": stats["queryMs"],
                })

    def execStep(self, time, refPos, basePos, clearance, allowReplan):
        cluster = self.clusterForTarget()
        if cluster is None:
            self.target = None
            self.activeGoal = None
            self.state = self.STATE_PLAN
            return False
        if (self.frontierMap.isAnyFrontierCovered(
                float(self.cfg.minViewFinishFraction)) or
                self.frontierMap.isFrontierCovered(
                    cluster, float(self.cfg.minViewFinishFraction))):
            self.target = None
            self.activeGoal = None
            self.state = self.STATE_PLAN
            return False

        distance = float(np.linalg.norm(basePos - (
            self.activeGoal if self.activeGoal is not None else self.target.position)))
        if distance <= float(self.cfg.viewpointTolerance):
            if float(np.linalg.norm(self.activeGoal - self.target.position)) > 1e-6:
                print("[explore] intermediate goal reached dist={:.2f}".format(distance),
                      flush=True)
                return self.advanceGoal(time, refPos)
            print("[explore] viewpoint reached dist={:.2f}".format(distance), flush=True)
            if bool(self.cfg.scanEnabled):
                self.beginScan(time, refPos)
                return False
            self.target = None
            self.activeGoal = None
            self.state = self.STATE_PLAN
            return False

        if not allowReplan:
            return False
        if self.avoidance.dueReplan(time, clearance):
            ok = self.avoidance.replan(refPos, time)
            if self.recovery is not None:
                self.recovery.noteReplan(ok)
            if ok:
                self.planCount += 1
                self.applyHeadingPlan(self.target, time)
                return True
            self.failedPlans += 1
        return False

    def beginScan(self, time, refPos):
        self.state = self.STATE_SCAN
        self.scanStart = float(time)
        self.scanDuration = max(float(self.cfg.scanTime), 0.1)
        self.scanBaseYaw = float(self.currentYaw)
        self.avoidance.holdCurrent(time, refPos)
        print("[explore] scan started at t={:.2f}s range={:.0f}deg time={:.1f}s".format(
            time, float(self.cfg.scanRangeDeg), self.scanDuration), flush=True)
        if self.eventBus is not None:
            self.eventBus.emit("scan_started", time, {
                "rangeDeg": float(self.cfg.scanRangeDeg),
                "time": self.scanDuration,
                "pos": None if self.target is None else self.target.position.tolist(),
            })

    def scanStep(self, time, refPos):
        elapsed = float(time) - self.scanStart
        if elapsed >= self.scanDuration:
            print("[explore] scan done at t={:.2f}s".format(time), flush=True)
            if self.eventBus is not None:
                self.eventBus.emit("scan_done", time, {})
            self.target = None
            self.activeGoal = None
            self.state = self.STATE_PLAN
            return False
        halfRange = np.deg2rad(0.5 * float(self.cfg.scanRangeDeg))
        phase = 2.0 * np.pi * elapsed / self.scanDuration
        yaw = self.scanBaseYaw + halfRange * np.sin(phase)
        reference = self.avoidance.reference
        if reference is not None and hasattr(reference, "yawTimes"):
            reference.yawTimes = None
            reference.yawValues = None
        self.avoidance.applyYaw(yaw, time, force=True)
        self.currentYaw = yaw
        return False

    def advanceGoal(self, time, refPos):
        if self.target is None:
            return False
        goal = self.target.position.copy()
        self.avoidance.setGoal(goal)
        ok = self.avoidance.replan(refPos, time)
        if self.recovery is not None:
            self.recovery.noteReplan(ok)
        if ok:
            self.activeGoal = goal
            self.planCount += 1
            self.applyHeadingPlan(self.target, time)
            return True
        self.failedPlans += 1
        self.target = None
        self.activeGoal = None
        self.state = self.STATE_PLAN
        return False

    def referenceVelocity(self, time):
        reference = self.avoidance.reference if self.avoidance is not None else None
        velocity = getattr(reference, "velocity", None)
        if velocity is None:
            return np.zeros(3, dtype=np.float64)
        try:
            return np.asarray(velocity(float(time)), dtype=np.float64).reshape(3)
        except Exception:
            return np.zeros(3, dtype=np.float64)

    def planStep(self, time, refPos, basePos):
        if time - self.lastPlanTime < float(self.cfg.minPlanInterval):
            return False
        if time - self.lastFrontierTime >= 1.0 / max(self.cfg.exploreHz, 1e-6):
            self.refreshFrontiers(basePos, time)
        if not self.clusters:
            if self.frontierMap.updateCount >= 3:
                self.finish(time, refPos)
            return False

        clusters = list(self.clusters)
        tSample = perf_counter()
        for cluster in clusters:
            for viewpoint in cluster.viewpoints:
                viewpoint.distance = float(np.linalg.norm(viewpoint.position - refPos))
            if cluster.viewpoints:
                continue
            margin = float(getattr(self.cfg, "viewpointBoxMargin", 0.0))
            self.viewpointSampler.sample(
                cluster, refPos, self.frontierMap,
                np.asarray(self.frontierMap.boxMin, dtype=np.float64) + margin,
                np.asarray(self.frontierMap.boxMax, dtype=np.float64) - margin)
            if cluster.viewpoints:
                continue
            cluster.dormant = True
            self.frontierMap.moveToDormant(cluster)
            self.dormantFrontiers.add(int(cluster.id))
        clusters = [cluster for cluster in clusters if cluster.viewpoints]
        self.clusters = clusters
        sampleMs = (perf_counter() - tSample) * 1e3
        if not clusters:
            self.lastPlanTime = time
            if self.frontierMap.updateCount >= 3:
                self.finish(time, refPos)
            return False

        tTour = perf_counter()
        self.tour, self.refined = self.tourPlanner.refine(
            refPos, self.currentYaw, clusters, topK=int(self.cfg.refinedTopK),
            startVel=self.referenceVelocity(time))
        tourMs = (perf_counter() - tTour) * 1e3
        if sampleMs + tourMs > 200.0:
            stats = self.tourPlanner.lastStats
            print("[explore] plan timing sample={:.0f}ms tour={:.0f}ms clusters={} "
                  "matrix={:.0f}ms lkh={:.0f}ms local={:.0f}ms "
                  "cache={}/{}".format(
                      sampleMs, tourMs, len(clusters),
                      float(stats.get("matrixMs", 0.0)),
                      float(stats.get("lkhMs", 0.0)),
                      float(stats.get("localMs", 0.0)),
                      int(stats.get("cacheHits", 0)),
                      int(stats.get("cacheMisses", 0))), flush=True)
        if self.refined:
            viewpoint = self.refined[0]
        elif self.tour is not None and self.tour.order:
            viewpoint = self.tour.first()
        else:
            viewpoint = None
        if viewpoint is None:
            self.lastPlanTime = time
            self.target = None
            self.activeGoal = None
            self.state = self.STATE_PLAN
            return False
        return self.startViewpoint(viewpoint, time, refPos, basePos)

    def startViewpoint(self, viewpoint, time, refPos, basePos):
        self.target = viewpoint
        if self.recovery is not None:
            self.recovery.noteGoal(viewpoint.position, basePos, time)
        pathLength = self.pathCost.cost(refPos, viewpoint.position)
        goal = viewpoint.position.copy()
        if pathLength > float(self.cfg.farGoalDistance):
            pathPoints = self.pathCost.path(refPos, viewpoint.position)
            if len(pathPoints) > 2:
                candidate = FrontierPathCost3D.pointAtDistance(
                    pathPoints, refPos,
                    min(float(self.cfg.intermediateDistance), 0.5 * pathLength))
                if float(np.linalg.norm(candidate - refPos)) >= float(self.cfg.nearGoalDistance):
                    goal = candidate
        self.activeGoal = goal.copy()
        self.avoidance.setGoal(goal)
        ok = self.avoidance.replan(refPos, time)
        if self.recovery is not None:
            self.recovery.noteReplan(ok)
        self.lastPlanTime = time
        if ok:
            self.state = self.STATE_EXEC
            self.planCount += 1
            self.applyHeadingPlan(viewpoint, time)
            if self.eventBus is not None:
                self.eventBus.emit("viewpoint_selected", time, {
                    "pos": viewpoint.position.tolist(),
                    "yaw": float(viewpoint.yaw),
                    "cluster": viewpoint.clusterId,
                    "visib": viewpoint.visibNum,
                    "distance": viewpoint.distance,
                    "pathLength": float(pathLength),
                    "goal": goal.tolist(),
                    "frontiers": len(self.clusters),
                    "tourLength": self.tour.length if self.tour is not None else 0.0,
                })
            return True
        self.failedPlans += 1
        print("[explore] replan failed for viewpoint {} from {}".format(
            np.round(viewpoint.position, 2), np.round(refPos, 2)), flush=True)
        self.target = None
        self.activeGoal = None
        self.state = self.STATE_PLAN
        return False

    def applyHeadingPlan(self, viewpoint, time):
        if self.headingPlanner is None or self.avoidance.reference is None:
            return
        trajectory = getattr(self.avoidance.reference, "spline", None)
        if trajectory is None:
            return
        try:
            times, yaws = self.headingPlanner.plan(
                trajectory, time, self.currentYaw, viewpoint.yaw)
            self.avoidance.reference.setYawTable(times, yaws)
        except Exception as exc:
            print("[explore] heading planner disabled: {}".format(exc), flush=True)
            self.headingPlanner = None

    def clusterForTarget(self):
        if self.target is None:
            return None
        for cluster in self.clusters:
            if cluster.id == self.target.clusterId:
                return cluster
        return None

    def finish(self, time, refPos):
        if self.state in (self.STATE_FINISH, self.STATE_INTERRUPTED):
            return
        self.state = self.STATE_FINISH
        self.finishTime = float(time)
        self.target = None
        self.activeGoal = None
        if self.avoidance is not None:
            self.avoidance.holdCurrent(time, refPos)
        stats = self.frontierMap.stats()
        elapsed = 0.0 if self.startTime is None else float(time - self.startTime)
        print("[explore] finished: elapsed={:.1f}s clusters={} known={:.2%} free={:.2%}".format(
            elapsed, stats["clusters"], stats["knownFraction"], stats["freeFraction"]), flush=True)
        if self.eventBus is not None:
            self.eventBus.emit("exploration_done", time, {
                "elapsed": elapsed,
                "clusters": stats["clusters"],
                "known": stats["knownFraction"],
                "free": stats["freeFraction"],
                "plans": self.planCount,
                "failedPlans": self.failedPlans,
                "holdPos": np.asarray(refPos, dtype=np.float64).tolist(),
            })

    def interrupt(self, time, refPos, target):
        if self.state in (self.STATE_FINISH, self.STATE_INTERRUPTED):
            return False
        self.state = self.STATE_INTERRUPTED
        self.interruptTime = float(time)
        self.interruptTarget = target
        self.target = None
        self.activeGoal = None
        if self.avoidance is not None:
            self.avoidance.holdCurrent(time, refPos)
        print("[explore] interrupted at t={:.1f}s, target={} conf={:.2f}".format(
            time, np.round(target.position, 2), target.confidence), flush=True)
        if self.eventBus is not None:
            self.eventBus.emit("exploration_interrupted", time, {
                "reason": "found_target",
                "pos": np.asarray(target.position, dtype=np.float64).tolist(),
                "conf": float(target.confidence),
                "bbox": target.bbox,
                "holdPos": np.asarray(refPos, dtype=np.float64).tolist(),
            })
        return True

    def isDone(self):
        return self.state in (self.STATE_FINISH, self.STATE_INTERRUPTED)

    def statusLine(self):
        stats = self.lastStats or self.frontierMap.stats()
        target = "none" if self.target is None else np.round(self.target.position, 2).tolist()
        return "state={} clusters={} target={} plans={} failed={} known={:.1%} free={:.1%}".format(
            self.state, len(self.clusters), target, self.planCount, self.failedPlans,
            stats.get("knownFraction", 0.0), stats.get("freeFraction", 0.0))

    def summary(self):
        stats = self.frontierMap.stats()
        if self.startTime is None:
            elapsed = 0.0
        else:
            elapsed = (self.finishTime or self.interruptTime or self.lastUpdateTime) - self.startTime
        return {
            "state": self.state,
            "elapsed": float(elapsed),
            "plans": self.planCount,
            "failedPlans": self.failedPlans,
            "clusters": stats["clusters"],
            "dormant": len(self.dormantFrontiers),
            "knownFraction": stats["knownFraction"],
            "freeFraction": stats["freeFraction"],
            "targets": [] if self.interruptTarget is None else [self.interruptTarget.position.tolist()],
        }