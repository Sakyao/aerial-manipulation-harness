"""EGO-Planner port: occupancy A* front end + ESDF-free B-spline rebound optimization."""

import os
from time import perf_counter

import numpy as np

from amg.core.planning.planners.base import PlanOutput, PlannerBase
from amg.core.planning.planners.egoplanner.astar import EgoAstar
from amg.core.planning.planners.egoplanner.bspline import EgoBspline
from amg.core.planning.planners.egoplanner.collision import EgoCollision
from amg.core.planning.planners.egoplanner.config import EgoPlannerConfig
from amg.core.planning.planners.egoplanner.optimizer import EgoOptimizer
from amg.core.planning.planners.fastplanner.trajectory import TrajectoryBspline, TrajectoryConfig
from amg.core.planning.planners.gridmap import LocalEsdfGrid


class EgoPlanner(PlannerBase):
    kind = "egoplanner"
    providesVelocity = True
    providesAcceleration = True

    def __init__(self, cfg, esdf):
        super().__init__(cfg, esdf)
        self.egoCfg = self.buildConfig(cfg)
        self.grid = LocalEsdfGrid(self.egoCfg.unknownDistance, self.egoCfg.unobservedValue)
        self.astar = EgoAstar(self.egoCfg, self.grid)
        self.collision = EgoCollision(self.egoCfg, self.grid, self.astar)
        self.optimizer = EgoOptimizer(self.egoCfg)
        self.trajCfg = TrajectoryConfig()
        self.trajCfg.order = 3
        self.trajCfg.sampleDt = 0.02
        self.vizMargin = float(self.egoCfg.inflation)
        self.logCount = 0
        self.lastStretch = 1.0
        self.guideTarget = None
        self.globalAstar = None
        self.globalPath = None
        self.lastGlobalTime = -1e9
        self.warmUpOptimizer()

    def warmUpOptimizer(self):
        # Pay scipy's shared-library load once instead of inside a perception tick.
        try:
            from scipy.optimize import minimize

            x0 = np.zeros(60)
            minimize(lambda x: (float(np.sum(x * x)), 2.0 * x), x0, jac=True,
                     method="L-BFGS-B", bounds=[(-1.0, 1.0)] * len(x0),
                     options={"maxiter": 2})
        except Exception:
            pass

    def buildConfig(self, cfg):
        ego = EgoPlannerConfig()
        ego.resolution = cfg.egoResolution
        ego.horizon = cfg.egoHorizon
        ego.gridPadding = cfg.egoGridPadding
        ego.gridHalfHeight = cfg.egoGridHalfHeight
        ego.gridMaxPoints = cfg.egoGridMaxPoints
        ego.gridFetchChunk = cfg.egoGridFetchChunk
        ego.gridInflation = cfg.egoGridInflation
        ego.maxSearchTime = cfg.egoMaxSearchTime
        ego.targetHorizon = cfg.egoTargetHorizon
        ego.globalResolution = cfg.egoGlobalResolution
        ego.globalPadding = cfg.egoGlobalPadding
        ego.globalMaxPoints = cfg.egoGlobalMaxPoints
        ego.globalReplanPeriod = cfg.egoGlobalReplanPeriod
        ego.floorGuardZ = cfg.egoFloorGuardZ
        ego.tsScale = cfg.egoTsScale
        ego.inflation = cfg.egoInflation
        ego.maxVel = cfg.egoMaxVel
        ego.maxAcc = cfg.egoMaxAcc
        ego.clearance = cfg.clearance
        ego.ctrlPointSpacing = cfg.egoCtrlPointSpacing
        ego.minCtrlPoints = cfg.egoMinCtrlPoints
        ego.maxIterations = cfg.egoMaxIter
        ego.maxFun = cfg.egoMaxFun
        ego.lambdaSmooth = cfg.egoLambdaSmooth
        ego.lambdaCollision = cfg.egoLambdaCollision
        ego.lambdaFeasibility = cfg.egoLambdaFeasibility
        ego.terminalWeight = cfg.egoTerminalWeight
        ego.feasibilityTolerance = cfg.egoFeasibilityTolerance
        ego.optimizeBound = cfg.egoOptimizeBound
        ego.restartMax = cfg.egoRestartMax
        ego.maxStretch = cfg.egoMaxStretch
        ego.refineEnabled = cfg.egoRefineEnabled
        ego.refineIterations = cfg.egoRefineIterations
        ego.unobservedValue = cfg.egoUnobservedValue
        ego.topGuard = cfg.egoTopGuard
        ego.dist0 = cfg.egoDist0
        ego.enableNumba = os.environ.get("AMG_EGO_NUMBA", "1") != "0"
        ego.debug = bool(os.environ.get("AMG_EGO_DEBUG"))
        return ego

    def setGoal(self, goal):
        # A new exploration viewpoint invalidates the cached global guide and carrot.
        self.globalPath = None
        self.globalAstar = None
        self.guideTarget = None
        self.lastGlobalTime = -1e9

    def buildGrid(self, start):
        cfg = self.egoCfg
        start = np.asarray(start, dtype=np.float64).reshape(3)
        half = float(cfg.horizon + cfg.gridPadding)
        lo = start - np.array([half, half, cfg.gridHalfHeight])
        hi = start + np.array([half, half, cfg.gridHalfHeight])
        self.grid.build(self.esdf, lo, hi, cfg.resolution, cfg.gridMaxPoints,
                        cfg.gridFetchChunk, inflation=float(cfg.gridInflation),
                        topGuardMargin=(float(cfg.inflation) if cfg.topGuard else None),
                        floorGuardZ=float(cfg.floorGuardZ))
        return self.grid

    def occupied(self, point):
        dist = self.grid.distances(np.asarray(point, dtype=np.float64).reshape(1, 3))[0]
        return bool(dist <= self.egoCfg.inflation)

    def localTarget(self, start, goal):
        carrot = self.globalCarrot(start, goal)
        if carrot is not None:
            self.guideTarget = carrot.copy()
            return carrot
        return self.lineTarget(start, goal)

    def buildGlobalGuide(self, start, goal, time):
        cfg = self.egoCfg
        if self.globalAstar is None:
            from amg.core.planning.planners.fastplanner.grid import AstarConfig, GridAstar

            astarCfg = AstarConfig()
            astarCfg.resolution = cfg.globalResolution
            astarCfg.margin = cfg.inflation
            astarCfg.boundPadding = cfg.globalPadding
            astarCfg.maxGridPoints = cfg.globalMaxPoints
            astarCfg.unknownDistance = cfg.unknownDistance
            # The coarse guide must not climb through unobserved space above racks. The
            # local grid already applies a top guard; leaving unknown cells free here made
            # the carrot jump to z~4.7 m over a shelf, and the local planner then rejected
            # every trajectory built toward that carrot. Unknown is blocked for the guide;
            # if no observed-free route exists, localTarget falls back to the local grid.
            astarCfg.unobservedValue = 0.0
            self.globalAstar = GridAstar(self.esdf, astarCfg)
        path = self.globalAstar.search(start, goal)
        self.lastGlobalTime = time
        if path is None or len(path) < 2:
            self.globalPath = None
        else:
            self.globalPath = np.asarray(path, dtype=np.float64)
        return self.globalPath

    def globalCarrot(self, start, goal):
        if self.globalPath is None or len(self.globalPath) < 2:
            return None
        path = self.globalPath
        distances = np.linalg.norm(path - start, axis=1)
        idx = int(np.argmin(distances))
        if float(distances[idx]) > 3.0:
            return None
        segments = np.linalg.norm(np.diff(path, axis=0), axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(segments)])
        carrot = path[-1]
        for j in range(idx + 1, len(path)):
            if cumulative[j] - cumulative[idx] >= float(self.egoCfg.targetHorizon):
                carrot = path[j]
                break
        if float(np.linalg.norm(carrot - start)) < 1.0:
            carrot = path[-1]
        if self.occupied(carrot):
            delta = np.asarray(goal, dtype=np.float64) - start
            norm = float(np.linalg.norm(delta))
            direction = delta / norm if norm > 1e-9 else np.array([0.0, 0.0, 0.0])
            free = self.findFreeNear(carrot, direction, maxDistance=1.5)
            if free is not None:
                carrot = free
        return np.asarray(carrot, dtype=np.float64)

    def lineTarget(self, start, goal):
        cfg = self.egoCfg
        delta = np.asarray(goal, dtype=np.float64) - start
        distance = float(np.linalg.norm(delta))
        if distance < 1e-6:
            return start.copy()
        if self.guideTarget is not None:
            # Carrot hysteresis: keep the committed guide point until it is reached, blocked
            # or behind the goal. Recomputing a fresh point every replan makes the target
            # flip sides of a rack as the map grows (observed as left-right oscillation).
            guideDelta = self.guideTarget - start
            guideDistance = float(np.linalg.norm(guideDelta))
            forward = float(np.dot(guideDelta, delta))
            if guideDistance > 1.0 and forward > 0.0 and not self.occupied(self.guideTarget):
                return self.guideTarget.copy()
        direction = delta / distance
        low = (self.grid.gridMin + 1) * self.grid.res
        high = (self.grid.gridMin + np.asarray(self.grid.gridShape) - 2) * self.grid.res
        tMax = distance
        for axis in range(3):
            if direction[axis] > 1e-9:
                tMax = min(tMax, (high[axis] - start[axis]) / direction[axis])
            elif direction[axis] < -1e-9:
                tMax = min(tMax, (low[axis] - start[axis]) / direction[axis])
        tMax = max(0.0, min(distance, tMax, float(cfg.targetHorizon)))
        target = start + direction * tMax
        if self.occupied(target):
            # Do NOT pull the target back toward the start: in a warehouse the straight-line
            # horizon point often sits inside a rack. Pick the free voxel with the largest
            # progress along the goal direction instead.
            free = self.findFreeNear(target, direction, radiusVoxels=8, maxDistance=1.2)
            if free is not None:
                target = free
        self.guideTarget = target.copy()
        return target

    def findFreeNear(self, point, direction, radiusVoxels=12, maxDistance=None):
        # Free voxel around a blocked target with the largest projection along `direction`.
        # Choosing the nearest free voxel instead can pick the near side of a rack and make
        # the reference reverse (observed in the warehouse at t=10-18 s).
        idx = self.grid.posToIndex(point)
        local = idx - self.grid.gridMin
        shape = self.grid.gridShape
        radius = int(radiusVoxels)
        x0 = max(0, int(local[0]) - radius)
        x1 = min(shape[0], int(local[0]) + radius + 1)
        y0 = max(0, int(local[1]) - radius)
        y1 = min(shape[1], int(local[1]) + radius + 1)
        z0 = max(0, int(local[2]) - radius)
        z1 = min(shape[2], int(local[2]) + radius + 1)
        block = self.grid.grid[x0:x1, y0:y1, z0:z1]
        free = np.argwhere(block > self.egoCfg.inflation)
        if free.shape[0] == 0:
            return None
        world = (free + np.array([x0, y0, z0]) + self.grid.gridMin) * self.grid.res
        if self.egoCfg.floorGuardZ is not None:
            world = world[world[:, 2] > float(self.egoCfg.floorGuardZ)]
        if world.shape[0] == 0:
            return None
        point = np.asarray(point, dtype=np.float64).reshape(3)
        if maxDistance is not None:
            nearby = np.linalg.norm(world - point, axis=1) <= float(maxDistance)
            if not np.any(nearby):
                return None
            world = world[nearby]
        progress = (world - point) @ np.asarray(direction, dtype=np.float64)
        lateral = np.linalg.norm(world - point, axis=1)
        vertical = np.abs(world[:, 2] - float(point[2]))
        # Keep the escape point at the current flight altitude. Without this term a blocked
        # coarse-guide carrot is often projected onto the nearest free ceiling voxel (z~4.7
        # in the warehouse), which sends the local planner over the racks and makes the
        # subsequent B-spline fail its 0.9 m clearance check.
        sameHeight = vertical <= 0.75
        if np.any(sameHeight):
            progress = progress[sameHeight]
            lateral = lateral[sameHeight]
            vertical = vertical[sameHeight]
            world = world[sameHeight]
        score = progress - 0.25 * lateral - 2.0 * vertical
        return world[int(np.argmax(score))]

    def initialControlPoints(self, path, startVel, startAcc):
        cfg = self.egoCfg
        path = np.asarray(path, dtype=np.float64).reshape(-1, 3)
        if len(path) < 2:
            return None
        segments = np.linalg.norm(np.diff(path, axis=0), axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(segments)])
        total = float(cumulative[-1])
        if total < 1e-6:
            return None
        count = max(int(cfg.minCtrlPoints), int(np.ceil(total / cfg.ctrlPointSpacing)) + 1)
        arcTargets = np.linspace(0.0, total, count)
        points = np.empty((count, 3), dtype=np.float64)
        segIdx = 0
        for i, arc in enumerate(arcTargets):
            while segIdx < len(cumulative) - 2 and cumulative[segIdx + 1] < arc:
                segIdx += 1
            span = cumulative[segIdx + 1] - cumulative[segIdx]
            ratio = (arc - cumulative[segIdx]) / max(span, 1e-9)
            points[i] = path[segIdx] + ratio * (path[segIdx + 1] - path[segIdx])
        points[0] = path[0]
        points[-1] = path[-1]
        scale = 5.0 if total < 0.1 else float(cfg.tsScale)
        ts = cfg.ctrlPointSpacing / max(cfg.maxVel, 1e-6) * scale
        derivatives = [np.asarray(startVel, dtype=np.float64).reshape(3),
                       np.asarray(startAcc, dtype=np.float64).reshape(3),
                       np.zeros(3), np.zeros(3)]
        return points, derivatives, ts

    def replan(self, startPos, startVel, goal, time=0.0, speedScale=1.0, startAcc=None):
        cfg = self.egoCfg
        tBegin = perf_counter()
        startPos = np.asarray(startPos, dtype=np.float64).reshape(3)
        startAcc = (np.zeros(3) if startAcc is None
                    else np.asarray(startAcc, dtype=np.float64).reshape(3))

        tGrid0 = perf_counter()
        self.buildGrid(startPos)
        tGrid = perf_counter() - tGrid0
        inflation = cfg.inflation
        if self.globalPath is None or (time - self.lastGlobalTime) >= self.egoCfg.globalReplanPeriod:
            self.buildGlobalGuide(startPos, goal, time)
        target = self.localTarget(startPos, goal)

        tAstar0 = perf_counter()
        path = self.astar.search(startPos, target, inflation=inflation)
        if path is None and self.globalPath is not None:
            # The coarse guide may point through a gap the fine grid rejects. Rebuild the
            # global guide once and retry.
            self.globalPath = None
            self.buildGlobalGuide(startPos, goal, time)
            target = self.localTarget(startPos, goal)
            path = self.astar.search(startPos, target, inflation=inflation)
        tAstar = perf_counter() - tAstar0
        self.syncViz()
        if path is None:
            self.printReplan(time, "no_path", 0, tGrid, tAstar, 0.0, 0.0, 0.0,
                             perf_counter() - tBegin)
            return None
        if cfg.debug:
            print("[ego] start={} target={} pathLen={:.2f}".format(
                np.round(startPos, 2), np.round(target, 2),
                float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))), flush=True)

        init = self.initialControlPoints(path, startVel, startAcc)
        if init is None:
            return None
        points, derivatives, ts = init
        points[0] = startPos
        ctrl = EgoBspline.parameterize(points, derivatives, ts)
        if ctrl is None:
            return None
        # The overdetermined parameterisation trades the start position against the boundary
        # derivatives. Shift (not overwrite) the first three control points so position(0) is
        # exactly the current anchor while the start velocity/acceleration are preserved --
        # overwriting them forces every replan to restart from rest, which traps the reference
        # in the slow start of the spline.
        startOffset = points[0] - (ctrl[0] + 4.0 * ctrl[1] + ctrl[2]) / 6.0
        ctrl[0] += startOffset
        ctrl[1] += startOffset
        ctrl[2] += startOffset
        knots = EgoBspline.uniformKnots(len(ctrl), ts)

        tOpt0 = perf_counter()
        traj = self.optimizer.rebound(ctrl, knots, target, self.collision, self.grid,
                                      self.trajCfg, fixEnd=False)
        tOpt = perf_counter() - tOpt0
        if traj is None:
            self.printReplan(time, "optimize_failed", len(self.collision.segments), tGrid,
                             tAstar, tOpt, 0.0, 0.0, perf_counter() - tBegin,
                             failure=getattr(self.optimizer, "lastFailure", ""))
            return None

        tTime0 = perf_counter()
        traj = self.enforceFeasibility(traj)
        stretchOpt = float(self.lastStretch)
        if (traj is None or stretchOpt > 1.5) and self.optimizer.fallbackTraj is not None:
            # The optimized free-end trajectory can violate the time limits badly (the
            # terminal cost pulls the last control points). The A*-path fallback preserves
            # the geometric safety and is only a little slower, so prefer it to dropping
            # the replan entirely or to a 2-3x crawl.
            fallback = self.enforceFeasibility(self.optimizer.fallbackTraj)
            if fallback is not None and self.lastStretch < stretchOpt:
                traj = fallback
        tTime = perf_counter() - tTime0
        if traj is None:
            self.printReplan(time, "infeasible", len(self.collision.segments), tGrid,
                             tAstar, tOpt, 0.0, 0.0, perf_counter() - tBegin)
            return None

        _, pathOut = traj.sampleTable()
        self.path = pathOut
        total = perf_counter() - tBegin
        stretch = float(self.lastStretch)
        stats = {
            "astarMs": tAstar * 1e3,
            "astarIters": self.astar.iterations,
            "gridMs": tGrid * 1e3,
            "segments": len(self.collision.segments),
            "controlPoints": int(len(ctrl)),
            "optMs": tOpt * 1e3,
            "optIters": self.optimizer.lastIterations,
            "timeMs": tTime * 1e3,
            "stretch": stretch,
            "totalMs": total * 1e3,
            "startAcc": np.round(startAcc, 3).tolist(),
        }
        self.stats = stats
        self.printReplan(time, "ok", stats["segments"], tGrid, tAstar, tOpt, tTime,
                         stretch, total)
        return PlanOutput(pathOut, spline=traj, status="ok", stats=stats,
                          speedScale=speedScale)

    def enforceFeasibility(self, traj):
        cfg = self.egoCfg
        originalKnots = traj.knots
        feasible, ratio = EgoBspline.checkFeasibility(
            traj.ctrlPoints, traj.knots, cfg.maxVel, cfg.maxAcc, cfg.feasibilityTolerance)
        if not feasible:
            # A global affine stretch is exact for a fixed control polygon: velocity scales
            # as 1/s and acceleration as 1/s^2. EGO's knot-level lengthen followed by
            # re-parameterisation re-imposes the original (zero) boundary derivatives and
            # can amplify the acceleration instead of reducing it, so it is kept as an
            # offline helper rather than the operational path.
            for _ in range(2):
                scale = min(max(float(ratio), 1.0) * 1.02, float(cfg.maxStretch))
                knots = originalKnots[3] + (originalKnots - originalKnots[3]) * scale
                traj = TrajectoryBspline(traj.ctrlPoints, knots, self.trajCfg)
                feasible, ratio = EgoBspline.checkFeasibility(
                    traj.ctrlPoints, traj.knots, cfg.maxVel, cfg.maxAcc, cfg.feasibilityTolerance)
                if feasible:
                    break
        self.lastStretch = EgoBspline.totalStretch(originalKnots, traj.knots)
        if not feasible:
            return None
        if self.lastStretch > float(cfg.maxStretch):
            return None
        if cfg.refineEnabled:
            refined = self.optimizer.refine(traj.ctrlPoints, traj.knots, self.trajCfg, self.grid)
            traj = TrajectoryBspline(refined, traj.knots, self.trajCfg)
        return traj

    def syncViz(self):
        self.gridView = self.grid.grid
        self.gridRes = self.grid.res
        self.gridMin = self.grid.gridMin
        self.visited = np.asarray(self.astar.visited, dtype=np.float64).reshape(-1, 3)
        self.path = np.asarray(self.astar.path, dtype=np.float64).reshape(-1, 3)

    def printReplan(self, time, status, segments, tGrid, tAstar, tOpt, tTime, stretch, total,
                    failure=""):
        self.logCount += 1
        if status == "ok" and self.logCount > 5 and self.logCount % 10 != 0:
            return
        extra = ""
        if failure:
            extra = " failure={} clearance={:.2f}".format(
                failure, float(self.optimizer.lastClearance))
        print("[replan] t={:.1f} kind=egoplanner status={} segments={} astar={:.0f}ms "
              "opt={:.0f}ms iters={} time={:.0f}ms stretch={:.2f} total={:.0f}ms{}".format(
                  time, status, segments, tAstar * 1e3, tOpt * 1e3,
                  self.optimizer.lastIterations, tTime * 1e3, stretch, total * 1e3, extra),
              flush=True)