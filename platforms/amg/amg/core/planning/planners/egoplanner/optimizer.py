"""EGO-Planner B-spline optimizer: rebound collision cost + feasibility + terminal cost."""

import numpy as np

try:
    from amg.core.planning.planners.kernels import (
        NUMBA_AVAILABLE,
        egoCostKernel,
        smoothFeasCostKernel,
    )
except Exception:
    NUMBA_AVAILABLE = False
    egoCostKernel = None
    smoothFeasCostKernel = None


class EgoOptimizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lastIterations = 0
        self.lastFailure = ""
        self.lastClearance = float("inf")
        self.fallbackTraj = None
        self.useNumba = NUMBA_AVAILABLE and bool(getattr(cfg, "enableNumba", True))
        self.warmUpNumba()

    def warmUpNumba(self):
        if not self.useNumba:
            return
        try:
            q = np.zeros((7, 3), dtype=np.float64)
            base = np.zeros((7, 3), dtype=np.float64)
            dirs = np.zeros((7, 3), dtype=np.float64)
            valid = np.zeros(7, dtype=bool)
            target = np.zeros(3, dtype=np.float64)
            egoCostKernel(q, 0.4, target, base, dirs, valid, 1.0, 0.5, 0.1, 0.5,
                          0.3, 1.2, 0.8)
            smoothFeasCostKernel(q, 0.4, 1.2, 0.8, 1.0, 0.1)
        except Exception:
            self.useNumba = False

    def rebound(self, ctrl, knots, target, collision, grid, trajCfg, fixEnd=False):
        # EGO rebound loop: free the last three control points (free end) and retry with a
        # doubled collision weight when the sampled trajectory is still occupied. At most
        # cfg.restartMax retries, mirroring BsplineOptimizer::rebound_optimize. The initial
        # (A* path) spline is kept as a fallback: the control points are collision-free even
        # when the curve itself dips slightly inside the safety band, and flying the A* path
        # is strictly better than dropping the reference.
        from amg.core.planning.planners.fastplanner.trajectory import TrajectoryBspline

        self.lastFailure = ""
        current = np.array(ctrl, dtype=np.float64)
        fallback = TrajectoryBspline(current, knots, trajCfg)
        self.fallbackTraj = fallback
        fallbackSafe = not self.sampleCollision(fallback, grid)
        basePoints, directions = collision.initControlPoints(current)
        if basePoints is None:
            self.lastFailure = "base_points_none"
            return fallback if fallbackSafe else None
        weight = float(self.cfg.lambdaCollision)
        for _ in range(int(self.cfg.restartMax) + 1):
            optimized = self.optimize(current, knots, target, basePoints, directions, weight,
                                      fixEnd=fixEnd)
            if optimized is None:
                self.lastFailure = "optimize_none"
                return fallback if fallbackSafe else None
            current = optimized
            traj = TrajectoryBspline(current, knots, trajCfg)
            if not self.sampleCollision(traj, grid):
                return traj
            basePoints, directions = collision.initControlPoints(current)
            if basePoints is None:
                self.lastFailure = "base_points_none_after_opt"
                return fallback if fallbackSafe else None
            weight *= 2.0
        self.lastFailure = "restarts_exhausted"
        return fallback if fallbackSafe else None

    def optimize(self, ctrl, knots, target, basePoints, directions, collisionWeight,
                 fixEnd=False):
        from scipy.optimize import minimize

        cfg = self.cfg
        base = np.array(ctrl, dtype=np.float64)
        end = len(base) - 3 if fixEnd else len(base)
        freeIdx = np.arange(3, end)
        if len(freeIdx) == 0:
            return base
        x0 = base[freeIdx].ravel()
        scale = float(cfg.optimizeBound)
        collisionData = self.prepareCollisionData(base, basePoints, directions)

        def objective(z):
            q = base.copy()
            q[freeIdx] = (x0 + z * scale).reshape(-1, 3)
            cost, grad = self.combinedCost(q, knots, target, basePoints, directions,
                                           collisionWeight, collisionData)
            return cost, grad[freeIdx].ravel() * scale

        try:
            result = minimize(objective, np.zeros_like(x0), method="L-BFGS-B", jac=True,
                              bounds=[(-1.0, 1.0)] * len(x0),
                              options={"maxiter": int(cfg.maxIterations),
                                       "maxfun": int(cfg.maxFun)})
        except Exception:
            return None
        self.lastIterations = int(result.nit)
        q = base.copy()
        q[freeIdx] = (x0 + np.asarray(result.x, dtype=np.float64) * scale).reshape(-1, 3)
        if not np.all(np.isfinite(q)):
            return None
        return q

    def combinedCost(self, q, knots, target, basePoints, directions, collisionWeight,
                     collisionData=None):
        if collisionData is None:
            collisionData = self.prepareCollisionData(q, basePoints, directions)
        if self.useNumba:
            try:
                base, dirs, valid = collisionData
                ts = float(knots[4] - knots[3])
                cfg = self.cfg
                return egoCostKernel(
                    q, ts, np.asarray(target, dtype=np.float64), base, dirs, valid,
                    float(cfg.lambdaSmooth), float(collisionWeight),
                    float(cfg.lambdaFeasibility), float(cfg.terminalWeight),
                    float(cfg.dist0), float(cfg.maxVel), float(cfg.maxAcc))
            except Exception:
                self.useNumba = False
        smoothCost, smoothGrad = self.smoothnessCost(q)
        collCost, collGrad = self.collisionCost(q, basePoints, directions, collisionData)
        feasCost, feasGrad = self.feasibilityCost(q, knots)
        termCost, termGrad = self.terminalCost(q, target)
        cfg = self.cfg
        cost = (cfg.lambdaSmooth * smoothCost
                + float(collisionWeight) * collCost
                + cfg.lambdaFeasibility * feasCost
                + cfg.terminalWeight * termCost)
        grad = (cfg.lambdaSmooth * smoothGrad
                + float(collisionWeight) * collGrad
                + cfg.lambdaFeasibility * feasGrad
                + cfg.terminalWeight * termGrad)
        return cost, grad

    def smoothnessCost(self, q):
        jerk = q[3:] - 3.0 * q[2:-1] + 3.0 * q[1:-2] - q[:-3]
        cost = float(np.sum(jerk * jerk))
        grad = np.zeros_like(q)
        temp = 2.0 * jerk
        m = len(jerk)
        grad[0:m] -= temp
        grad[1:m + 1] += 3.0 * temp
        grad[2:m + 2] -= 3.0 * temp
        grad[3:m + 3] += temp
        return cost, grad

    def prepareCollisionData(self, q, basePoints, directions):
        # Collision base points/directions are constant during one L-BFGS run. Convert the
        # Python lists to packed arrays once so every objective call is branch-free.
        count = len(q)
        base = np.zeros((count, 3), dtype=np.float64)
        dirs = np.zeros((count, 3), dtype=np.float64)
        valid = np.zeros(count, dtype=bool)
        limit = min(count - 3, len(basePoints), len(directions))
        for i in range(3, limit):
            basePoint = basePoints[i]
            direction = directions[i]
            if basePoint is None or direction is None:
                continue
            base[i] = basePoint
            dirs[i] = direction
            valid[i] = True
        return base, dirs, valid

    def collisionCost(self, q, basePoints, directions, collisionData=None):
        # EGO's piecewise projection cost. `dist` is the signed distance from the control
        # point to the obstacle-boundary base point along the A* escape direction; the cost
        # is zero beyond `dist0`, cubic below it and a C1 quadratic continuation further in.
        cfg = self.cfg
        clearance = float(cfg.dist0)
        grad = np.zeros_like(q)
        if collisionData is None:
            collisionData = self.prepareCollisionData(q, basePoints, directions)
        base, dirs, valid = collisionData
        idx = np.nonzero(valid)[0]
        if idx.size == 0:
            return 0.0, grad
        delta = q[idx] - base[idx]
        dist = np.einsum("ij,ij->i", delta, dirs[idx])
        err = clearance - dist
        active = err > 0.0
        if not np.any(active):
            return 0.0, grad
        idx = idx[active]
        err = err[active]
        activeDirs = dirs[idx]
        cost = 0.0
        cubic = err < clearance
        if np.any(cubic):
            cubicErr = err[cubic]
            cost += float(np.sum(cubicErr ** 3))
            grad[idx[cubic]] += (-3.0 * cubicErr * cubicErr)[:, None] * activeDirs[cubic]
        quadratic = ~cubic
        if np.any(quadratic):
            quadraticErr = err[quadratic]
            a = 3.0 * clearance
            b = -3.0 * clearance * clearance
            c = clearance ** 3
            cost += float(np.sum(a * quadraticErr * quadraticErr + b * quadraticErr + c))
            coef = -(2.0 * a * quadraticErr + b)
            grad[idx[quadratic]] += coef[:, None] * activeDirs[quadratic]
        return cost, grad

    def feasibilityCost(self, q, knots):
        # EGO calcFeasibilityCost: one-sided quadratic, per axis. Velocity is additionally
        # scaled by 1/ts^2 (the C++ convention) so it stays comparable to acceleration.
        cfg = self.cfg
        ts = float(knots[4] - knots[3])
        if ts <= 1e-9:
            return 0.0, np.zeros_like(q)
        maxVel = float(cfg.maxVel)
        maxAcc = float(cfg.maxAcc)
        grad = np.zeros_like(q)
        cost = 0.0

        vel = (q[1:] - q[:-1]) / ts
        excess = vel - maxVel
        mask = excess > 0.0
        if np.any(mask):
            cost += float(np.sum(excess[mask] ** 2)) / (ts * ts)
            coef = np.where(mask, 2.0 * excess / ts, 0.0) / (ts * ts)
            grad[:-1] -= coef
            grad[1:] += coef
        deficit = -vel - maxVel
        mask = deficit > 0.0
        if np.any(mask):
            cost += float(np.sum(deficit[mask] ** 2)) / (ts * ts)
            coef = np.where(mask, -2.0 * deficit / ts, 0.0) / (ts * ts)
            grad[:-1] -= coef
            grad[1:] += coef

        acc = (q[2:] - 2.0 * q[1:-1] + q[:-2]) / (ts * ts)
        excess = acc - maxAcc
        mask = excess > 0.0
        if np.any(mask):
            cost += float(np.sum(excess[mask] ** 2))
            coef = np.where(mask, 2.0 * excess / (ts * ts), 0.0)
            grad[:-2] += coef
            grad[1:-1] -= 2.0 * coef
            grad[2:] += coef
        deficit = -acc - maxAcc
        mask = deficit > 0.0
        if np.any(mask):
            cost += float(np.sum(deficit[mask] ** 2))
            coef = np.where(mask, -2.0 * deficit / (ts * ts), 0.0)
            grad[:-2] += coef
            grad[1:-1] -= 2.0 * coef
            grad[2:] += coef
        return cost, grad

    def terminalCost(self, q, target):
        qEnd = (q[-3] + 4.0 * q[-2] + q[-1]) / 6.0
        err = qEnd - np.asarray(target, dtype=np.float64)
        cost = float(np.sum(err * err))
        grad = np.zeros_like(q)
        grad[-3] += 2.0 * err / 6.0
        grad[-2] += 8.0 * err / 6.0
        grad[-1] += 2.0 * err / 6.0
        return cost, grad

    def sampleClearance(self, traj, grid, ignoreTime=0.3):
        # EGO samples the first 2/3 of the trajectory. The early stretch is skipped when the
        # anchor sits inside the map's inflation band (escape ramp, same rationale as the
        # kinodynamic planner): otherwise a freshly revealed obstacle around the current
        # reference would make every replan fail instead of pulling away.
        duration = float(traj.duration)
        if duration <= 1e-6:
            self.lastClearance = float("inf")
            return float("inf")
        startTime = min(float(ignoreTime), 0.5 * duration)
        endTime = duration
        step = max(0.02, 0.5 * float(self.cfg.resolution) / max(float(self.cfg.maxVel), 0.1))
        times = np.arange(startTime, endTime, step)
        if times.size == 0:
            times = np.array([startTime])
        points = traj.evaluateBatch(times + traj.knots[traj.order])
        dist = grid.distances(points)
        self.lastClearance = float(np.min(dist)) if dist.size > 0 else float("inf")
        return self.lastClearance

    def sampleCollision(self, traj, grid, ignoreTime=0.3):
        return self.sampleClearance(traj, grid, ignoreTime) <= float(self.cfg.clearance)

    def refine(self, ctrl, knots, trajCfg, grid):
        from scipy.optimize import minimize
        from amg.core.planning.planners.fastplanner.trajectory import TrajectoryBspline

        cfg = self.cfg
        base = np.array(ctrl, dtype=np.float64)
        freeIdx = np.arange(3, len(base) - 3)
        if len(freeIdx) == 0:
            return base
        x0 = base[freeIdx].ravel()
        scale = float(cfg.optimizeBound)

        def objective(z):
            q = base.copy()
            q[freeIdx] = (x0 + z * scale).reshape(-1, 3)
            if self.useNumba:
                try:
                    ts = float(knots[4] - knots[3])
                    cost, grad = smoothFeasCostKernel(
                        q, ts, float(cfg.maxVel), float(cfg.maxAcc),
                        float(cfg.lambdaSmooth), float(cfg.lambdaFeasibility))
                except Exception:
                    self.useNumba = False
                    smoothCost, smoothGrad = self.smoothnessCost(q)
                    feasCost, feasGrad = self.feasibilityCost(q, knots)
                    cost = (cfg.lambdaSmooth * smoothCost
                            + cfg.lambdaFeasibility * feasCost)
                    grad = (cfg.lambdaSmooth * smoothGrad
                            + cfg.lambdaFeasibility * feasGrad)
            else:
                smoothCost, smoothGrad = self.smoothnessCost(q)
                feasCost, feasGrad = self.feasibilityCost(q, knots)
                cost = cfg.lambdaSmooth * smoothCost + cfg.lambdaFeasibility * feasCost
                grad = cfg.lambdaSmooth * smoothGrad + cfg.lambdaFeasibility * feasGrad
            return cost, grad[freeIdx].ravel() * scale

        try:
            result = minimize(objective, np.zeros_like(x0), method="L-BFGS-B", jac=True,
                              bounds=[(-1.0, 1.0)] * len(x0),
                              options={"maxiter": int(cfg.refineIterations)})
        except Exception:
            return base
        q = base.copy()
        q[freeIdx] = (x0 + np.asarray(result.x, dtype=np.float64) * scale).reshape(-1, 3)
        if not np.all(np.isfinite(q)):
            return base
        traj = TrajectoryBspline(q, knots, trajCfg)
        if self.sampleCollision(traj, grid):
            return base
        return q