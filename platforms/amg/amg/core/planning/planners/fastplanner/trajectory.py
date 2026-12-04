"""Time-parameterised B-spline trajectories for the kinodynamic planner.

Port of Fast-Planner's ``bspline/src/non_uniform_bspline.cpp`` plus the surrounding
``planner_manager`` orchestration:

- parameterizeToBspline: solve the overdetermined K+4 system (K position samples + start/end
  velocity/acceleration) for K+2 control points of a uniform cubic B-spline;
- optimize: push the interior control points out of the ESDF and smooth the curve with
  L-BFGS-B (scipy replacing NLopt), keeping the feasibility term as the first line of
  defence (Fast-Planner sets its weight to 1e-5 -- effectively off -- and relies on the
  time reallocation alone, which amg deliberately does not copy);
- checkFeasible / reallocateTime: per-axis velocity/acceleration checks via the derivative
  control-point formulas and knot-level time reallocation (ratio capped per pass, at most
  ``reallocIterations`` passes), with a global affine stretch as the amg fallback.

ESDF queries go through a callable ``esdfQuery(points) -> (distances, gradients)``; the kino
planner wires in the LocalEsdfGrid CPU array so the optimisation never touches the GPU.
"""

import math
import time

import numpy as np


class TrajectoryConfig:
    wSmooth = 1.0
    wDist = 10.0
    wFeas = 1.0
    safeDist = 0.55
    limitVel = 3.0
    limitAcc = 2.0
    optMaxIter = 30
    # Hard cap on objective evaluations (L-BFGS-B line searches can otherwise run away);
    # together with optTimeBudget this bounds the planner-side optimisation to a few ms.
    optMaxFun = 60
    # The budget guard must not fire inside the very first line search: aborting with a
    # zero gradient before any step is taken makes L-BFGS-B report "converged" at the
    # start point. Guarantee this many evaluations before the guard may engage.
    optMinEvals = 15
    optTimeBudget = 0.008
    optimizeEnabled = True
    # L-BFGS-B box on each free control point, relative to its initial value (Fast-Planner
    # uses absolute +/-10 which only makes sense around the world origin; amg waypoints are
    # world-frame positions tens of metres out, so the box is anchored at the init value).
    bound = 10.0
    reallocIterations = 3
    reallocRatioCap = 1.1
    reallocMaxStretch = 3.0
    order = 3
    sampleDt = 0.02


class TrajectoryBspline:
    def __init__(self, ctrlPoints, knots, cfg=None):
        self.cfg = cfg if cfg is not None else TrajectoryConfig()
        self.ctrlPoints = np.asarray(ctrlPoints, dtype=np.float64).reshape(-1, 3)
        self.knots = np.asarray(knots, dtype=np.float64).ravel()
        self.order = int(self.cfg.order)
        self.m = len(self.ctrlPoints) + self.order
        self.tableTimes = None
        self.tablePositions = None

    @property
    def duration(self):
        p = self.order
        return float(self.knots[self.m - p] - self.knots[p])

    def evaluate(self, u):
        # de Boor at absolute knot coordinate u (Fast-Planner evaluateDeBoor).
        p = self.order
        knots = self.knots
        ctrl = self.ctrlPoints
        ub = min(max(float(knots[p]), float(u)), float(knots[self.m - p]))
        k = p
        while knots[k + 1] < ub:
            k += 1
        d = [ctrl[k - p + i].copy() for i in range(p + 1)]
        for r in range(1, p + 1):
            for i in range(p, r - 1, -1):
                alpha = (ub - knots[i + k - p]) / (knots[i + 1 + k - r] - knots[i + k - p])
                d[i] = (1.0 - alpha) * d[i - 1] + alpha * d[i]
        return d[p]

    def evaluateBatch(self, us):
        # Vectorised de Boor for many knot coordinates at once (used to build the
        # reference lookup table without a Python loop per sample).
        p = self.order
        knots = self.knots
        ctrl = self.ctrlPoints
        us = np.asarray(us, dtype=np.float64).ravel()
        ub = np.clip(us, knots[p], knots[self.m - p])
        k = np.searchsorted(knots, ub, side="left") - 1
        k = np.clip(k, p, self.m - p - 1)
        d = np.empty((len(us), p + 1, 3), dtype=np.float64)
        for i in range(p + 1):
            d[:, i] = ctrl[k - p + i]
        for r in range(1, p + 1):
            for i in range(p, r - 1, -1):
                denom = knots[i + 1 + k - r] - knots[i + k - p]
                alpha = (ub - knots[i + k - p]) / denom
                d[:, i] = (1.0 - alpha)[:, None] * d[:, i - 1] + alpha[:, None] * d[:, i]
        return d[:, p]

    def positionAt(self, tRel):
        p = self.order
        u = self.knots[p] + min(max(float(tRel), 0.0), self.duration)
        return self.evaluate(u)

    def derivativeCurve(self, order=1):
        ctrl = self.ctrlPoints
        knots = self.knots
        p = self.order
        for _ in range(max(0, int(order))):
            denom = knots[p + 1:p + len(ctrl)] - knots[1:len(ctrl)]
            ctrl = p * (ctrl[1:] - ctrl[:-1]) / denom[:, None]
            knots = knots[1:-1]
            p -= 1
        return ctrl, knots, p

    def evaluateDerivative(self, u, order=1):
        ctrl, knots, p = self.derivativeCurve(order)
        if p < 0 or len(ctrl) == 0:
            return np.zeros(3)
        m = len(ctrl) + p
        ub = min(max(float(knots[p]), float(u)), float(knots[m - p]))
        k = p
        while knots[k + 1] < ub:
            k += 1
        d = [ctrl[k - p + i].copy() for i in range(p + 1)]
        for r in range(1, p + 1):
            for i in range(p, r - 1, -1):
                alpha = (ub - knots[i + k - p]) / (knots[i + 1 + k - r] - knots[i + k - p])
                d[i] = (1.0 - alpha) * d[i - 1] + alpha * d[i]
        return d[p]

    def derivativeAt(self, tRel, order=1):
        p = self.order
        u = self.knots[p] + min(max(float(tRel), 0.0), self.duration)
        return self.evaluateDerivative(u, order=order)

    def sampleTable(self):
        if self.tableTimes is None:
            dt = float(self.cfg.sampleDt)
            dur = self.duration
            count = max(2, int(math.ceil(dur / max(dt, 1e-6))))
            self.tableTimes = np.linspace(0.0, dur, count + 1)
            self.tablePositions = self.evaluateBatch(self.tableTimes + self.knots[self.order])
        return self.tableTimes, self.tablePositions


class TrajectoryBuilder:
    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else TrajectoryConfig()

    def uniformKnots(self, ctrlCount, ts):
        p = self.cfg.order
        return np.arange(-p, ctrlCount + 1, dtype=np.float64) * float(ts)

    def fromKino(self, pointSet, derivatives, ts):
        # Fast-Planner parameterizeToBspline: rows 0..K-1 are the trilinear [1,4,1]/6 mix of
        # three control points per sample, rows K..K+1 the start/end velocity, rows K+2..K+3
        # the start/end acceleration. Superdetermined -> least squares.
        K = len(pointSet)
        if K < 2 or ts <= 0.0:
            return None
        prow = np.array([1.0, 4.0, 1.0]) / 6.0
        vrow = np.array([-1.0, 0.0, 1.0]) / (2.0 * ts)
        arow = np.array([1.0, -2.0, 1.0]) / (ts * ts)
        A = np.zeros((K + 4, K + 2), dtype=np.float64)
        for i in range(K):
            A[i, i:i + 3] = prow
        A[K, 0:3] = vrow
        A[K + 1, K - 1:K + 2] = vrow
        A[K + 2, 0:3] = arow
        A[K + 3, K - 1:K + 2] = arow
        b = np.zeros((K + 4, 3), dtype=np.float64)
        b[:K] = np.asarray(pointSet, dtype=np.float64).reshape(K, 3)
        b[K:] = np.asarray(derivatives, dtype=np.float64).reshape(4, 3)
        try:
            ctrl, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(ctrl)):
            return None
        return ctrl

    def optimize(self, ctrlPoints, knots, esdfQuery):
        from scipy.optimize import minimize

        cfg = self.cfg
        freeIdx = np.arange(3, len(ctrlPoints) - 3)
        if len(freeIdx) == 0:
            return ctrlPoints
        base = np.array(ctrlPoints, dtype=np.float64)
        x0 = base[freeIdx].ravel()
        # Optimise z in [-1, 1] with x = x0 + z * bound. World-frame control points are
        # tens of metres out; L-BFGS-B's bounded line search expects O(1) variables and
        # otherwise aborts with ABNORMAL_TERMINATION_IN_LNSRCH before taking any step.
        scale = np.full(x0.shape, float(cfg.bound))
        z0 = np.zeros_like(x0)
        t0 = time.perf_counter()
        evals = [0]

        def objective(z):
            x = x0 + z * scale
            q = base.copy()
            q[freeIdx] = x.reshape(-1, 3)
            cost, grad = self.combinedCost(q, knots, esdfQuery)
            evals[0] += 1
            if evals[0] > cfg.optMinEvals and time.perf_counter() - t0 > cfg.optTimeBudget:
                # A zero gradient makes L-BFGS-B stop at the current point; the trajectory
                # stays valid (optimisation is best-effort within the budget).
                return cost, np.zeros_like(z)
            return cost, grad[freeIdx].ravel() * scale

        def callback(zk):
            return time.perf_counter() - t0 > cfg.optTimeBudget

        try:
            result = minimize(objective, z0, method="L-BFGS-B", jac=True,
                              bounds=[(-1.0, 1.0)] * len(z0),
                              callback=callback,
                              options={"maxiter": cfg.optMaxIter, "maxfun": cfg.optMaxFun})
        except Exception:
            return None
        q = base.copy()
        q[freeIdx] = (x0 + np.asarray(result.x, dtype=np.float64) * scale).reshape(-1, 3)
        if not np.all(np.isfinite(q)):
            return None
        return q

    def combinedCost(self, q, knots, esdfQuery):
        cfg = self.cfg
        smoothCost, smoothGrad = self.smoothnessCost(q)
        distCost, distGrad = self.distanceCost(q, esdfQuery)
        feasCost, feasGrad = self.feasibilityCost(q, knots)
        cost = cfg.wSmooth * smoothCost + cfg.wDist * distCost + cfg.wFeas * feasCost
        grad = cfg.wSmooth * smoothGrad + cfg.wDist * distGrad + cfg.wFeas * feasGrad
        return cost, grad

    def smoothnessCost(self, q):
        # Third-order finite difference (jerk), same formulation as the existing
        # BsplineSmoother. Plain slice accumulation is used instead of np.add.at: the
        # offsets are a contiguous range, so the fancy-index path only adds overhead.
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

    def distanceCost(self, q, esdfQuery):
        grad = np.zeros_like(q)
        freeIdx = np.arange(3, len(q) - 3)
        if len(freeIdx) == 0:
            return 0.0, grad
        dist, esdfGrad = esdfQuery(q[freeIdx])
        dist = np.asarray(dist, dtype=np.float64)
        violation = dist - self.cfg.safeDist
        mask = violation < 0.0
        if not np.any(mask):
            return 0.0, grad
        esdfGrad = np.asarray(esdfGrad, dtype=np.float64).reshape(-1, 3)
        norms = np.linalg.norm(esdfGrad, axis=1, keepdims=True)
        unit = np.where(norms > 1e-4, esdfGrad / np.where(norms > 1e-4, norms, 1.0), 0.0)
        cost = float(np.sum(violation[mask] * violation[mask]))
        grad[freeIdx[mask]] += (2.0 * violation[mask]).reshape(-1, 1) * unit[mask]
        return cost, grad

    def feasibilityCost(self, q, knots):
        # Soft per-axis penalty on the derivative control-point velocity/acceleration.
        p = self.cfg.order
        u = np.asarray(knots, dtype=np.float64)
        n = len(q)
        limitVel = self.cfg.limitVel
        limitAcc = self.cfg.limitAcc
        grad = np.zeros_like(q)
        cost = 0.0

        denV = u[p + 1:p + n] - u[1:n]
        cV = p / denV
        deltaV = q[1:] - q[:-1]
        vScaled = cV[:, None] * deltaV
        vd = vScaled * vScaled - limitVel * limitVel
        maskV = vd > 0.0
        if np.any(maskV):
            cost += float(np.sum(vd[maskV] * vd[maskV]))
            coefV = np.where(maskV, 4.0 * vd * (cV[:, None] ** 2), 0.0) * deltaV
            grad[0:n - 1] -= coefV
            grad[1:n] += coefV

        denA = u[p + 2:p + n] - u[2:n]
        denB = u[p + 1:p + n - 1] - u[1:n - 1]
        denC = u[p + 1:p + n - 1] - u[2:n]
        pp = p * (p - 1)
        accScaled = pp * ((q[2:] - q[1:-1]) / denA[:, None]
                          - (q[1:-1] - q[:-2]) / denB[:, None]) / denC[:, None]
        ad = accScaled * accScaled - limitAcc * limitAcc
        maskA = ad > 0.0
        if np.any(maskA):
            cost += float(np.sum(ad[maskA] * ad[maskA]))
            coefA = np.where(maskA, 4.0 * ad, 0.0) * accScaled
            dqA = pp / (denA * denC)[:, None]
            dqB = -pp / (denB * denC)[:, None]
            dqC = -dqA - dqB
            grad[2:n] += dqA * coefA
            grad[1:n - 1] += dqB * coefA
            grad[0:n - 2] += dqC * coefA
        return cost, grad

    def checkFeasible(self, ctrlPoints, knots):
        p = self.cfg.order
        u = np.asarray(knots, dtype=np.float64)
        q = np.asarray(ctrlPoints, dtype=np.float64)
        n = len(q)
        denV = u[p + 1:p + n] - u[1:n]
        vel = p * (q[1:] - q[:-1]) / denV[:, None]
        maxVel = float(np.abs(vel).max()) if vel.size else 0.0
        denA = u[p + 2:p + n] - u[2:n]
        denB = u[p + 1:p + n - 1] - u[1:n - 1]
        denC = u[p + 1:p + n - 1] - u[2:n]
        acc = p * (p - 1) * ((q[2:] - q[1:-1]) / denA[:, None]
                             - (q[1:-1] - q[:-2]) / denB[:, None]) / denC[:, None]
        maxAcc = float(np.abs(acc).max()) if acc.size else 0.0
        limitVel = self.cfg.limitVel
        limitAcc = self.cfg.limitAcc
        feasible = maxVel <= limitVel + 1e-4 and maxAcc <= limitAcc + 1e-4
        ratio = max(maxVel / max(limitVel, 1e-6), math.sqrt(max(maxAcc, 0.0) / max(limitAcc, 1e-6)))
        return feasible, ratio

    def reallocateTime(self, ctrlPoints, knots):
        # Fast-Planner reallocateTime: stretch only the knots of the overshooting segment
        # (per pass capped at reallocRatioCap), so straights stay fast and corners slow down.
        p = self.cfg.order
        q = np.asarray(ctrlPoints, dtype=np.float64)
        u = np.array(knots, dtype=np.float64)
        n = len(q)
        limitVel = self.cfg.limitVel
        limitAcc = self.cfg.limitAcc
        cap = self.cfg.reallocRatioCap

        for i in range(n - 1):
            denom = u[i + p + 1] - u[i + 1]
            vel = p * (q[i + 1] - q[i]) / denom
            if np.any(np.abs(vel) > limitVel + 1e-4):
                ratio = float(np.abs(vel).max()) / limitVel + 1e-4
                if ratio > cap:
                    ratio = cap
                deltaT = ratio * denom - denom
                tInc = deltaT / float(p)
                for j in range(i + 2, i + p + 2):
                    u[j] += float(j - i - 1) * tInc
                for j in range(i + p + 2, len(u)):
                    u[j] += deltaT

        for i in range(n - 2):
            acc = p * (p - 1) * ((q[i + 2] - q[i + 1]) / (u[i + p + 2] - u[i + 2])
                                 - (q[i + 1] - q[i]) / (u[i + p + 1] - u[i + 1])) / (u[i + p + 1] - u[i + 2])
            if np.any(np.abs(acc) > limitAcc + 1e-4):
                ratio = math.sqrt(float(np.abs(acc).max()) / limitAcc) + 1e-4
                if ratio > cap:
                    ratio = cap
                denom = u[i + p + 1] - u[i + 2]
                deltaT = ratio * denom - denom
                tInc = deltaT / float(p - 1)
                if i == 1 or i == 2:
                    for j in range(2, 6):
                        u[j] += float(j - 1) * tInc
                    for j in range(6, len(u)):
                        u[j] += 4.0 * tInc
                else:
                    for j in range(i + 3, i + p + 2):
                        u[j] += float(j - i - 2) * tInc
                    for j in range(i + p + 2, len(u)):
                        u[j] += deltaT
        return u

    def stretchTime(self, ctrlPoints, knots):
        # Global affine stretch of the time axis (amg fallback when the knot-level pass does
        # not converge). Velocity scales as 1/ratio, acceleration as 1/ratio^2.
        feasible, ratio = self.checkFeasible(ctrlPoints, knots)
        if feasible:
            return np.array(knots, dtype=np.float64)
        p = self.cfg.order
        u = np.asarray(knots, dtype=np.float64)
        uLo = u[p]
        return uLo + (u - uLo) * max(1.0, ratio)

    def build(self, pointSet, derivatives, ts, esdfQuery):
        cfg = self.cfg
        pointSet = np.asarray(pointSet, dtype=np.float64).reshape(-1, 3)
        if len(pointSet) < 2 or ts <= 0.0:
            return None
        ctrl = self.fromKino(pointSet, derivatives, ts)
        if ctrl is None:
            return None
        knots = self.uniformKnots(len(ctrl), ts)
        if cfg.optimizeEnabled:
            ctrlOpt = self.optimize(ctrl, knots, esdfQuery)
            if ctrlOpt is None:
                return None
            ctrl = ctrlOpt
        p = cfg.order
        baseDuration = float(knots[len(ctrl)] - knots[p])
        feasible, _ = self.checkFeasible(ctrl, knots)
        iterations = 0
        while not feasible and iterations < cfg.reallocIterations:
            knots = self.reallocateTime(ctrl, knots)
            if not np.all(np.diff(knots) > 1e-9):
                return None
            feasible, _ = self.checkFeasible(ctrl, knots)
            iterations += 1
        if not feasible:
            knots = self.stretchTime(ctrl, knots)
            feasible, _ = self.checkFeasible(ctrl, knots)
            if not feasible:
                return None
        newDuration = float(knots[len(ctrl)] - knots[p])
        if baseDuration > 1e-9 and newDuration / baseDuration > cfg.reallocMaxStretch:
            return None
        traj = TrajectoryBspline(ctrl, knots, cfg)
        _, positions = traj.sampleTable()
        dist, _ = esdfQuery(positions)
        if len(dist) > 0 and float(np.min(dist)) <= 0.0:
            return None
        return traj