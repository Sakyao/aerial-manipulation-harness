"""B-spline backend smoothing and time reallocation for A* waypoint paths.

Slim port of Fast-Planner's ``bspline_opt/src/bspline_optimizer.cpp`` (SMOOTHNESS +
DISTANCE + FEASIBILITY terms only; GUIDE/ENDPOINT/WAYPOINTS are intentionally dropped).
The raw A* polyline is re-parameterised as a uniform cubic clamped B-spline whose interior
control points are pushed out of the ESDF by L-BFGS-B (scipy, replacing NLopt). Because a
B-spline segment lies inside the convex hull of its four control points, keeping the control
points clear of obstacles keeps the curve clear, so the distance term only queries the
control points. Afterwards the nominal traversal speed is reduced until the densely sampled
velocity/acceleration stay inside the configured limits.
"""

import numpy as np


class BsplineConfig:
    smoothEnabled = True
    # Arc-length spacing between adjacent distinct control points (meters).
    ctrlPointSpacing = 0.3
    wSmooth = 1.0
    wDist = 10.0
    wFeas = 1.0
    # Repulsion band; keep aligned with the MPC clearance (AvoidanceParams.clearance).
    safeDist = 0.35
    maxVel = 1.0
    maxAcc = 1.5
    maxTimeStretchIter = 5
    optMaxIter = 50


class BsplineSmoother:
    # Cubic uniform B-spline segment basis: P(t) = [t^3 t^2 t 1] * SEGMENT_BASIS * Q[j:j+4] / 6.
    SEGMENT_BASIS = np.array(
        [
            [-1.0, 3.0, -3.0, 1.0],
            [3.0, -6.0, 3.0, 0.0],
            [-3.0, 0.0, 3.0, 0.0],
            [1.0, 4.0, 1.0, 0.0],
        ]
    ) / 6.0

    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else BsplineConfig()

    def smooth(self, waypoints, esdfQuery):
        # Returns (smoothWaypoints, feasibleSpeed) or None when the spline cannot be built
        # or stays in collision; the caller falls back to the raw A* path.
        points = [np.asarray(p, dtype=np.float64).reshape(3) for p in waypoints]
        if len(points) < 2:
            return None
        ctrlPoints = self.parameterize(points)
        if ctrlPoints is None:
            return None
        ctrlPoints = self.optimize(ctrlPoints, esdfQuery)
        if ctrlPoints is None:
            return None
        feasibleSpeed = self.reallocateTime(ctrlPoints)
        if feasibleSpeed is None or not np.isfinite(feasibleSpeed) or feasibleSpeed <= 0.0:
            return None
        smoothWaypoints = self.sampleCurve(ctrlPoints, self.cfg.ctrlPointSpacing / 3.0)
        dist, _ = esdfQuery(smoothWaypoints)
        if len(dist) > 0 and float(np.min(dist)) <= 0.0:
            return None
        return [np.asarray(p, dtype=np.float64) for p in smoothWaypoints], feasibleSpeed

    def parameterize(self, points):
        # Resample the polyline at uniform arc length and clamp the endpoints by triplicating
        # them, giving zero start/end derivative. Distinct control points sit ctrlPointSpacing
        # apart along the path, so one knot interval corresponds to spacing / speed seconds.
        cumulative = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        total = float(cumulative[-1])
        numSpans = int(round(total / self.cfg.ctrlPointSpacing))
        if numSpans < 2:
            return None
        samples = numSpans - 1
        arcTargets = np.linspace(0.0, total, samples + 2)[1:-1]
        interior = []
        segIdx = 0
        for s in arcTargets:
            while segIdx < len(cumulative) - 2 and cumulative[segIdx + 1] < s:
                segIdx += 1
            span = cumulative[segIdx + 1] - cumulative[segIdx]
            ratio = (s - cumulative[segIdx]) / max(span, 1e-9)
            interior.append(points[segIdx] + ratio * (points[segIdx + 1] - points[segIdx]))
        start, end = points[0], points[-1]
        rows = [start, start, start] + interior + [end, end, end]
        return np.asarray(rows, dtype=np.float64)

    def optimize(self, ctrlPoints, esdfQuery):
        from scipy.optimize import minimize

        freeIdx = np.arange(3, len(ctrlPoints) - 3)
        if len(freeIdx) == 0:
            return None
        x0 = ctrlPoints[freeIdx].ravel()

        def objective(x):
            q = ctrlPoints.copy()
            q[freeIdx] = x.reshape(-1, 3)
            cost, grad = self.combinedCost(q, esdfQuery)
            return cost, grad[freeIdx].ravel()

        result = minimize(objective, x0, method="L-BFGS-B", jac=True,
                          options={"maxiter": self.cfg.optMaxIter})
        q = ctrlPoints.copy()
        q[freeIdx] = np.asarray(result.x, dtype=np.float64).reshape(-1, 3)
        if not np.all(np.isfinite(q)):
            return None
        return q

    def combinedCost(self, q, esdfQuery):
        cost, grad = self.smoothnessCost(q)
        distCost, distGrad = self.distanceCost(q, esdfQuery)
        feasCost, feasGrad = self.feasibilityCost(q)
        return (self.cfg.wSmooth * cost + self.cfg.wDist * distCost + self.cfg.wFeas * feasCost,
                self.cfg.wSmooth * grad + self.cfg.wDist * distGrad + self.cfg.wFeas * feasGrad)

    def smoothnessCost(self, q):
        # Third-order finite difference (jerk): |q[i+3] - 3q[i+2] + 3q[i+1] - q[i]|^2.
        jerk = q[3:] - 3.0 * q[2:-1] + 3.0 * q[1:-2] - q[:-3]
        cost = float(np.sum(jerk * jerk))
        grad = np.zeros_like(q)
        temp = 2.0 * jerk
        np.add.at(grad, np.arange(0, len(jerk)), -temp)
        np.add.at(grad, np.arange(1, len(jerk) + 1), 3.0 * temp)
        np.add.at(grad, np.arange(2, len(jerk) + 2), -3.0 * temp)
        np.add.at(grad, np.arange(3, len(jerk) + 3), temp)
        return cost, grad

    def distanceCost(self, q, esdfQuery):
        # Quadratic repulsion on control points closer than safeDist; the gradient follows
        # the ESDF gradient (away from the obstacle), normalised like in Fast-Planner.
        grad = np.zeros_like(q)
        freeIdx = np.arange(3, len(q) - 3)
        if len(freeIdx) == 0:
            return 0.0, grad
        dist, esdfGrad = esdfQuery(q[freeIdx])
        dist = np.asarray(dist, dtype=np.float64)
        esdfGrad = np.asarray(esdfGrad, dtype=np.float64).reshape(-1, 3)
        norms = np.linalg.norm(esdfGrad, axis=1, keepdims=True)
        esdfGrad = np.where(norms > 1e-4, esdfGrad / np.where(norms > 1e-4, norms, 1.0), 0.0)
        violation = dist - self.cfg.safeDist
        mask = violation < 0.0
        cost = float(np.sum(violation[mask] * violation[mask]))
        grad[freeIdx[mask]] += (2.0 * violation[mask]).reshape(-1, 1) * esdfGrad[mask]
        return cost, grad

    def feasibilityCost(self, q):
        # Per-dimension finite-difference velocity/acceleration against the limits, evaluated
        # at the nominal knot interval (spacing traversed at maxVel).
        ts = self.cfg.ctrlPointSpacing / max(self.cfg.maxVel, 1e-6)
        tsInv2 = 1.0 / (ts * ts)
        tsInv4 = tsInv2 * tsInv2
        grad = np.zeros_like(q)
        cost = 0.0

        vel = np.diff(q, axis=0)
        vd = vel * vel * tsInv2 - self.cfg.maxVel * self.cfg.maxVel
        maskV = vd > 0.0
        cost += float(np.sum(vd[maskV] * vd[maskV]))
        tempV = np.where(maskV, 4.0 * vd * tsInv2, 0.0) * vel
        np.add.at(grad, np.arange(0, len(vel)), -tempV)
        np.add.at(grad, np.arange(1, len(vel) + 1), tempV)

        acc = q[2:] - 2.0 * q[1:-1] + q[:-2]
        ad = acc * acc * tsInv4 - self.cfg.maxAcc * self.cfg.maxAcc
        maskA = ad > 0.0
        cost += float(np.sum(ad[maskA] * ad[maskA]))
        tempA = np.where(maskA, 4.0 * ad * tsInv4, 0.0) * acc
        np.add.at(grad, np.arange(0, len(acc)), tempA)
        np.add.at(grad, np.arange(1, len(acc) + 1), -2.0 * tempA)
        np.add.at(grad, np.arange(2, len(acc) + 2), tempA)
        return cost, grad

    def segmentCoeffs(self, q):
        # Polynomial coefficients [t^3 t^2 t 1] of every segment, shape (nSeg, 4, 3).
        blocks = np.stack([q[:-3], q[1:-2], q[2:-1], q[3:]], axis=1)
        return np.einsum("ab,nbd->nad", self.SEGMENT_BASIS, blocks)

    def sampleCurve(self, q, spacing):
        # Dense polyline along the spline; endpoints coincide with the clamped control points.
        coeffs = self.segmentCoeffs(q)
        perSegment = max(2, int(np.ceil(self.cfg.ctrlPointSpacing / max(spacing, 1e-6))))
        t = np.linspace(0.0, 1.0, perSegment + 1)
        powers = np.stack([t ** 3, t ** 2, t, np.ones_like(t)], axis=1)
        points = np.einsum("ta,nad->ntd", powers, coeffs)
        # Drop the shared knot sample (t=0) of all but the first segment to avoid duplicate
        # waypoints at segment junctions.
        points = np.concatenate([points[0], points[1:, 1:].reshape(-1, 3)], axis=0)
        return points

    def sampledLimits(self, q, ts):
        # Max velocity/acceleration norms of the densely sampled curve when one knot interval
        # is traversed in ts seconds.
        coeffs = self.segmentCoeffs(q)
        t = np.linspace(0.0, 1.0, 9)
        velPowers = np.stack([3.0 * t * t, 2.0 * t, np.ones_like(t), np.zeros_like(t)], axis=1)
        accPowers = np.stack([6.0 * t, 2.0 * np.ones_like(t), np.zeros_like(t), np.zeros_like(t)], axis=1)
        vel = np.einsum("ta,nad->ntd", velPowers, coeffs).reshape(-1, 3) / ts
        acc = np.einsum("ta,nad->ntd", accPowers, coeffs).reshape(-1, 3) / (ts * ts)
        return float(np.max(np.linalg.norm(vel, axis=1))), float(np.max(np.linalg.norm(acc, axis=1)))

    def reallocateTime(self, q):
        # Stretch the knot interval until the sampled curve respects maxVel/maxAcc. Velocity
        # scales as 1/ts and acceleration as 1/ts^2, so the limiting ratio rescales both.
        ts = self.cfg.ctrlPointSpacing / max(self.cfg.maxVel, 1e-6)
        for _ in range(self.cfg.maxTimeStretchIter):
            maxV, maxA = self.sampledLimits(q, ts)
            ratio = max(maxV / max(self.cfg.maxVel, 1e-6), np.sqrt(maxA / max(self.cfg.maxAcc, 1e-6)))
            if ratio <= 1.0:
                break
            ts *= ratio
        else:
            return None
        return min(self.cfg.maxVel, self.cfg.ctrlPointSpacing / ts)
