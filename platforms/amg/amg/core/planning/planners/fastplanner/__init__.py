"""Fast-Planner port: kinodynamic A* + time-parameterised B-spline (and the legacy grid)."""

from time import perf_counter

import numpy as np

from amg.core.planning.planners.base import PlanOutput, PlannerBase


class FastPlanner(PlannerBase):
    kind = "fastplanner"
    providesVelocity = True
    providesAcceleration = True

    def __init__(self, cfg, esdf):
        super().__init__(cfg, esdf)
        from amg.core.planning.planners.fastplanner.kino import KinoAstar, KinoAstarConfig
        from amg.core.planning.planners.fastplanner.trajectory import TrajectoryBuilder, TrajectoryConfig

        kinoCfg = KinoAstarConfig()
        kinoCfg.maxVel = cfg.kinoMaxVel
        kinoCfg.maxAcc = cfg.kinoMaxAcc
        kinoCfg.maxTau = cfg.kinoMaxTau
        kinoCfg.initMaxTau = cfg.kinoInitMaxTau
        kinoCfg.horizon = cfg.kinoHorizon
        kinoCfg.wTime = cfg.kinoWTime
        kinoCfg.lambdaHeu = cfg.kinoLambdaHeu
        kinoCfg.axisSteps = cfg.kinoAxisSteps
        kinoCfg.checkNum = cfg.kinoCheckNum
        kinoCfg.allocateNum = cfg.kinoAllocateNum
        kinoCfg.maxSearchTime = cfg.kinoMaxSearchTime
        kinoCfg.resolution = cfg.kinoResolution
        kinoCfg.margin = (cfg.kinoMargin if cfg.kinoMargin is not None else cfg.astarMargin)
        kinoCfg.shotEnabled = cfg.kinoShotEnabled
        kinoCfg.gridResolution = cfg.kinoGridResolution
        kinoCfg.gridPadding = cfg.kinoGridPadding
        kinoCfg.gridHalfHeight = cfg.kinoGridHalfHeight
        kinoCfg.gridMaxPoints = cfg.kinoGridMaxPoints
        kinoCfg.gridFetchChunk = cfg.kinoGridFetchChunk
        kinoCfg.gridInflation = cfg.kinoGridInflation
        kinoCfg.topGuard = cfg.kinoTopGuard
        kinoCfg.floorGuardZ = cfg.kinoFloorGuardZ
        self.kino = KinoAstar(kinoCfg, esdf)

        trajCfg = TrajectoryConfig()
        trajCfg.wSmooth = cfg.wSmooth
        trajCfg.wDist = cfg.wDist
        trajCfg.wFeas = cfg.wFeas
        trajCfg.limitVel = cfg.kinoMaxVel
        trajCfg.limitAcc = cfg.kinoMaxAcc
        trajCfg.safeDist = (cfg.bsplineSafeDist if cfg.bsplineSafeDist is not None
                            else cfg.clearance)
        trajCfg.optMaxIter = cfg.optMaxIter
        trajCfg.optMaxFun = cfg.optMaxFun
        trajCfg.optTimeBudget = cfg.optTimeBudget
        trajCfg.reallocIterations = cfg.reallocIterations
        trajCfg.reallocRatioCap = cfg.reallocRatioCap
        self.builder = TrajectoryBuilder(trajCfg)
        self.vizMargin = kinoCfg.margin
        self.logCount = 0
        self.warmUpOptimizer()

    def warmUpOptimizer(self):
        # Pay the shared-library load (~200 ms) once at construction instead of in a
        # perception tick.
        try:
            from scipy.optimize import minimize

            x0 = np.zeros(60)
            minimize(lambda x: (float(np.sum(x * x)), 2.0 * x), x0, jac=True,
                     method="L-BFGS-B", bounds=[(-1.0, 1.0)] * len(x0),
                     options={"maxiter": 2})
        except Exception:
            pass

    def replan(self, startPos, startVel, goal, time=0.0, speedScale=1.0, startAcc=None):
        from amg.core.planning.planners.fastplanner.kino import KinoAstar

        cfg = self.cfg
        tBegin = perf_counter()
        startPos = np.asarray(startPos, dtype=np.float64).reshape(3)
        v0 = np.asarray(startVel, dtype=np.float64).reshape(3) if cfg.kinoVelocityContinuity else np.zeros(3)
        a0 = (np.zeros(3) if startAcc is None
              else np.asarray(startAcc, dtype=np.float64).reshape(3))

        tGrid0 = perf_counter()
        self.kino.buildGrid(startPos)
        tGrid = perf_counter() - tGrid0
        tSearch0 = perf_counter()
        status = self.kino.search(startPos, v0, a0, goal, np.zeros(3), init=True)
        if status == KinoAstar.NO_PATH:
            status = self.kino.search(startPos, v0, a0, goal, np.zeros(3), init=False)
        tSearch = perf_counter() - tSearch0
        self.syncViz()
        if status == KinoAstar.NO_PATH:
            self.printReplan(time, status, tGrid, tSearch, None, perf_counter() - tBegin)
            return None

        samples = self.kino.getSamples(cfg.ctrlPointSpacing / max(cfg.kinoMaxVel, 1e-6))
        if samples is None:
            self.printReplan(time, status, tGrid, tSearch, None, perf_counter() - tBegin)
            return None
        pointSet, derivatives, ts = samples
        tTraj0 = perf_counter()
        traj = self.builder.build(pointSet, derivatives, ts, self.kino.grid.distanceAndGradient)
        tTraj = perf_counter() - tTraj0
        if traj is None:
            self.printReplan(time, status, tGrid, tSearch, tTraj, perf_counter() - tBegin)
            return None

        _, path = traj.sampleTable()
        total = perf_counter() - tBegin
        self.printReplan(time, status, tGrid, tSearch, tTraj, total)
        stats = {
            "nodes": self.kino.useNodeNum,
            "iters": self.kino.iterNum,
            "shot": int(self.kino.isShotSucc),
            "gridMs": tGrid * 1e3,
            "searchMs": tSearch * 1e3,
            "trajMs": tTraj * 1e3,
            "totalMs": total * 1e3,
            "status": status,
            "startAcc": np.round(a0, 3).tolist(),
        }
        return PlanOutput(path, spline=traj, status=str(status), stats=stats,
                          speedScale=speedScale)

    def syncViz(self):
        if self.kino is not None and self.kino.grid.grid is not None:
            self.gridView = self.kino.grid.grid
            self.gridRes = self.kino.grid.res
            self.gridMin = self.kino.grid.gridMin
            self.visited = np.asarray(self.kino.visited, dtype=np.float64).reshape(-1, 3)
            self.path = np.asarray([node.state[:3] for node in self.kino.pathNodes], dtype=np.float64)

    def printReplan(self, time, status, tGrid, tSearch, tTraj, tTotal):
        self.logCount += 1
        # Always surface NO_PATH; throttle successful replans after the first few.
        if int(status) != 3 and self.logCount > 5 and self.logCount % 50 != 0 \
                and tTotal is not None and tTotal * 1e3 < 1000.0:
            return
        trajMs = "n/a" if tTraj is None else "{:.0f}".format(tTraj * 1e3)
        extra = ""
        if int(status) == 3:
            extra = " reason={} rootDist={:.2f} ramp={} cand={} vel={} pass={}".format(
                self.kino.lastFailure, self.kino.rootClearance, int(self.kino.rootRamping),
                self.kino.rootCandidates, self.kino.rootVelOk, self.kino.rootCollisionPass)
        print("[replan] t={:.1f} kind=fastplanner status={} nodes={} iters={} shot={} "
              "grid={:.0f}ms search={:.0f}ms traj={}ms total={:.0f}ms{}".format(
                  time, status, self.kino.useNodeNum, self.kino.iterNum, int(self.kino.isShotSucc),
                  tGrid * 1e3, tSearch * 1e3, trajMs, tTotal * 1e3, extra), flush=True)


class GridPlanner(PlannerBase):
    kind = "grid"

    def __init__(self, cfg, esdf):
        super().__init__(cfg, esdf)
        from amg.core.planning.planners.fastplanner.bspline import BsplineConfig, BsplineSmoother
        from amg.core.planning.planners.fastplanner.grid import AstarConfig, GridAstar

        astarCfg = AstarConfig()
        astarCfg.resolution = cfg.astarResolution
        astarCfg.margin = cfg.astarMargin
        self.astar = GridAstar(esdf, astarCfg)
        bsplineCfg = BsplineConfig()
        bsplineCfg.smoothEnabled = cfg.smoothEnabled
        bsplineCfg.safeDist = (cfg.bsplineSafeDist if cfg.bsplineSafeDist is not None
                               else cfg.clearance)
        bsplineCfg.maxVel = cfg.bsplineMaxVel
        bsplineCfg.maxAcc = cfg.bsplineMaxAcc
        self.smoother = BsplineSmoother(bsplineCfg)
        self.vizMargin = cfg.astarMargin
        self.logCount = 0

    def replan(self, startPos, startVel, goal, time=0.0, speedScale=1.0, startAcc=None):
        tBegin = perf_counter()
        startPos = np.asarray(startPos, dtype=np.float64).reshape(3)
        path = self.astar.search(startPos, goal)
        self.syncViz()
        if len(path) == 0:
            return None
        path = self.astar.simplify(path, maxPoints=self.cfg.maxPathWaypoints)
        speed = self.cfg.pathSpeed * (float(speedScale) if speedScale is not None else 1.0)
        if self.cfg.smoothEnabled and len(path) >= 3:
            path, speed = self.smoothPath(path, speed)
        self.path = path
        self.logCount += 1
        if self.logCount <= 5 or self.logCount % 50 == 0:
            zs = [float(p[2]) for p in path]
            print("[replan] t={:.1f} kind=grid n={} z={:.2f}..{:.2f} speed={:.2f}".format(
                time, len(path), min(zs), max(zs), speed), flush=True)
        total = perf_counter() - tBegin
        return PlanOutput(path, waypointsSpeed=speed, speedScale=speedScale,
                          stats={"totalMs": total * 1e3})

    def smoothPath(self, path, speed):
        try:
            result = self.smoother.smooth(path, self.esdf.queryEsdf)
            if result is None:
                print("[warn] bspline smoothing infeasible, keeping raw A* path")
                return path, speed
            smoothWaypoints, feasibleSpeed = result
            return smoothWaypoints, min(speed, feasibleSpeed)
        except Exception as exc:
            print("[warn] bspline smoothing failed ({}), keeping raw A* path".format(exc))
            return path, speed

    def syncViz(self):
        if self.astar is not None:
            self.gridView = self.astar.grid
            self.gridRes = self.astar.res
            self.gridMin = self.astar.gridMin
            self.visited = np.asarray(self.astar.visited, dtype=np.float64).reshape(-1, 3)
            self.path = np.asarray(self.astar.path, dtype=np.float64).reshape(-1, 3)