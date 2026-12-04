"""Uniform cubic B-spline helpers used by the EGO-Planner port."""

import math

import numpy as np


class EgoBspline:
    order = 3

    @staticmethod
    def uniformKnots(ctrlCount, ts):
        p = EgoBspline.order
        return np.arange(-p, ctrlCount + 1, dtype=np.float64) * float(ts)

    @staticmethod
    def parameterize(pointSet, derivatives, ts):
        # EGO uniform_bspline.cpp::parameterizeToBspline: K position samples plus the four
        # boundary derivatives give K+2 control points through an overdetermined least
        # squares system. Rows K..K+3 are the start/end velocity and acceleration.
        K = len(pointSet)
        if K < 2 or ts <= 0.0:
            return None
        p = EgoBspline.order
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

    @staticmethod
    def velocityControlPoints(ctrl, knots):
        # Q_i = p * (P_{i+1} - P_i) / (u_{i+p+1} - u_{i+1}).
        p = EgoBspline.order
        u = np.asarray(knots, dtype=np.float64)
        q = np.asarray(ctrl, dtype=np.float64)
        denom = u[p + 1:p + len(q)] - u[1:len(q)]
        return p * (q[1:] - q[:-1]) / denom[:, None]

    @staticmethod
    def accelerationControlPoints(ctrl, knots):
        # a_i = p(p-1) * ((P_{i+2}-P_{i+1})/du_a - (P_{i+1}-P_i)/du_b) / du_c.
        p = EgoBspline.order
        u = np.asarray(knots, dtype=np.float64)
        q = np.asarray(ctrl, dtype=np.float64)
        n = len(q)
        denA = u[p + 2:p + n] - u[2:n]
        denB = u[p + 1:p + n - 1] - u[1:n - 1]
        denC = u[p + 1:p + n - 1] - u[2:n]
        return p * (p - 1) * ((q[2:] - q[1:-1]) / denA[:, None]
                              - (q[1:-1] - q[:-2]) / denB[:, None]) / denC[:, None]

    @staticmethod
    def checkFeasibility(ctrl, knots, limitVel, limitAcc, tolerance=0.05):
        # Per-axis limits, matching EGO's UniformBspline::checkFeasibility.
        vel = EgoBspline.velocityControlPoints(ctrl, knots)
        acc = EgoBspline.accelerationControlPoints(ctrl, knots)
        enlargedVel = float(limitVel) * (1.0 + float(tolerance)) + 1e-4
        enlargedAcc = float(limitAcc) * (1.0 + float(tolerance)) + 1e-4
        maxVel = float(np.abs(vel).max()) if vel.size else 0.0
        maxAcc = float(np.abs(acc).max()) if acc.size else 0.0
        feasible = maxVel <= enlargedVel and maxAcc <= enlargedAcc
        ratio = max(maxVel / max(float(limitVel), 1e-6),
                    math.sqrt(max(maxAcc, 0.0) / max(float(limitAcc), 1e-6)))
        return feasible, float(ratio)

    @staticmethod
    def totalStretch(originalKnots, newKnots):
        p = EgoBspline.order
        oldDuration = float(originalKnots[len(originalKnots) - p] - originalKnots[p])
        newDuration = float(newKnots[len(newKnots) - p] - newKnots[p])
        if oldDuration <= 1e-9:
            return 1.0
        return newDuration / oldDuration