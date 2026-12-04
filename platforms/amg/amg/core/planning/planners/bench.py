"""Offline planner bench: synthetic ESDF scenes + Fast-Planner vs EGO-Planner.

Run with: python -m amg.core.planning.planners.bench
No Isaac Sim required; this is the fast regression harness for planner changes.
"""

import time

import numpy as np

from amg.config.subconfigs import AvoidanceParams
from amg.core.planning.planners import PlannerFactory
from amg.core.planning.planners.egoplanner.bspline import EgoBspline
from amg.core.planning.planners.egoplanner.optimizer import EgoOptimizer


class SyntheticEsdf:
    def __init__(self):
        self.spheres = []
        self.boxes = []
        self.ground = None

    def addSphere(self, center, radius):
        self.spheres.append((np.asarray(center, dtype=np.float64), float(radius)))

    def addBox(self, center, half):
        self.boxes.append((np.asarray(center, dtype=np.float64), np.asarray(half, dtype=np.float64)))

    def addGround(self, z=0.0):
        self.ground = float(z)

    def queryDistance(self, points, radius=0.0):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        dist = np.full(pts.shape[0], 10.0, dtype=np.float64)
        for center, ballRadius in self.spheres:
            norm = np.linalg.norm(pts - center, axis=1)
            d = norm - ballRadius - float(radius)
            dist = np.minimum(dist, d)
        for center, half in self.boxes:
            delta = pts - center
            q = np.abs(delta) - half
            outside = np.maximum(q, 0.0)
            outsideNorm = np.linalg.norm(outside, axis=1)
            inside = np.minimum(np.max(q, axis=1), 0.0)
            dist = np.minimum(dist, outsideNorm + inside - float(radius))
        if self.ground is not None:
            dist = np.minimum(dist, pts[:, 2] - self.ground - float(radius))
        return dist

    def queryEsdf(self, points, radius=0.0):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        dist = np.full(pts.shape[0], 10.0, dtype=np.float64)
        grad = np.zeros((pts.shape[0], 3), dtype=np.float64)
        for center, ballRadius in self.spheres:
            delta = pts - center
            norm = np.linalg.norm(delta, axis=1)
            d = norm - ballRadius - float(radius)
            mask = d < dist
            dist[mask] = d[mask]
            safe = np.where(norm > 1e-9, norm, 1.0)
            grad[mask] = (delta / safe[:, None])[mask]
        for center, half in self.boxes:
            delta = pts - center
            q = np.abs(delta) - half
            outside = np.maximum(q, 0.0)
            outsideNorm = np.linalg.norm(outside, axis=1)
            inside = np.minimum(np.max(q, axis=1), 0.0)
            d = outsideNorm + inside - float(radius)
            mask = d < dist
            dist[mask] = d[mask]
            sign = np.sign(delta)
            direction = np.where(q > 0.0, sign, 0.0)
            norms = np.linalg.norm(direction, axis=1, keepdims=True)
            direction = direction / np.where(norms > 1e-9, norms, 1.0)
            grad[mask] = direction[mask]
        if self.ground is not None:
            d = pts[:, 2] - self.ground - float(radius)
            mask = d < dist
            dist[mask] = d[mask]
            grad[mask] = np.array([0.0, 0.0, 1.0])
        return dist, grad


class BenchScenario:
    def __init__(self, name, build, start, goal):
        self.name = name
        self.build = build
        self.start = np.asarray(start, dtype=np.float64)
        self.goal = np.asarray(goal, dtype=np.float64)


class PlannerBench:
    def __init__(self, repeats=3):
        self.repeats = repeats
        self.scenarios = self.buildScenarios()

    def buildScenarios(self):
        return [
            BenchScenario("corridor", self.buildCorridor, [0.0, 0.0, 1.6], [6.5, 0.0, 1.6]),
            BenchScenario("sphere", self.buildSphere, [0.0, 0.0, 1.6], [4.0, 0.0, 1.6]),
            BenchScenario("pillars", self.buildPillars, [0.0, 0.0, 1.6], [6.0, 0.0, 1.6]),
            BenchScenario("gate", self.buildGate, [0.0, 0.0, 1.6], [6.0, 0.0, 1.6]),
            BenchScenario("column", self.buildColumn, [0.0, 0.0, 1.6], [4.0, 0.0, 1.6]),
        ]

    def buildCorridor(self):
        esdf = SyntheticEsdf()
        esdf.addGround(0.0)
        esdf.addBox([4.0, 1.6, 1.7], [5.0, 0.2, 1.7])
        esdf.addBox([4.0, -1.6, 1.7], [5.0, 0.2, 1.7])
        return esdf

    def buildSphere(self):
        esdf = SyntheticEsdf()
        esdf.addGround(0.0)
        esdf.addSphere([2.0, 0.0, 1.6], 0.6)
        return esdf

    def buildPillars(self):
        esdf = SyntheticEsdf()
        esdf.addGround(0.0)
        esdf.addSphere([2.0, 0.9, 1.6], 0.35)
        esdf.addSphere([4.0, -0.9, 1.6], 0.35)
        return esdf

    def buildGate(self):
        esdf = SyntheticEsdf()
        esdf.addGround(0.0)
        esdf.addBox([3.0, 1.35, 1.7], [0.2, 0.75, 1.7])
        esdf.addBox([3.0, -1.35, 1.7], [0.2, 0.75, 1.7])
        return esdf

    def buildColumn(self):
        esdf = SyntheticEsdf()
        esdf.addGround(0.0)
        esdf.addSphere([2.0, 0.0, 1.6], 0.18)
        return esdf

    def makeConfig(self, kind):
        cfg = AvoidanceParams()
        cfg.plannerKind = kind
        cfg.kinoMaxVel = 1.2
        cfg.kinoMaxAcc = 0.8
        cfg.egoMaxVel = 1.2
        cfg.egoMaxAcc = 0.8
        return cfg

    def runPlanner(self, kind, scenario, esdf):
        cfg = self.makeConfig(kind)
        planner = PlannerFactory.build(kind, cfg, esdf)
        t0 = time.perf_counter()
        out = planner.replan(scenario.start, np.zeros(3), scenario.goal, 0.0, 1.0)
        elapsed = (time.perf_counter() - t0) * 1e3
        if out is None:
            return {"ok": False, "ms": elapsed}
        if out.spline is not None:
            times = np.linspace(0.0, out.spline.duration, 200)
            points = out.spline.sampleTable()[1]
            dist, _ = esdf.queryEsdf(points)
            duration = float(out.spline.duration)
            end = out.spline.positionAt(duration)
        else:
            points = np.asarray(out.path)
            dist, _ = esdf.queryEsdf(points)
            duration = float("nan")
            end = points[-1]
        return {
            "ok": True,
            "ms": elapsed,
            "minDist": float(np.min(dist)),
            "duration": duration,
            "endError": float(np.linalg.norm(end - scenario.goal)),
            "points": len(points),
        }

    def run(self):
        print("scenario      planner      ok   ms      minDist  duration  endErr")
        for scenario in self.scenarios:
            esdf = scenario.build()
            for kind in ("fastplanner", "egoplanner"):
                results = []
                for _ in range(self.repeats):
                    results.append(self.runPlanner(kind, scenario, esdf))
                ok = sum(1 for r in results if r["ok"])
                millis = [r["ms"] for r in results if r["ok"]]
                minDist = [r["minDist"] for r in results if r["ok"]]
                durations = [r["duration"] for r in results if r["ok"]]
                endErr = [r["endError"] for r in results if r["ok"]]
                print("{:<13} {:<12} {:>2}/{:<2} {:>6.1f} {:>8.2f} {:>9.2f} {:>7.3f}".format(
                    scenario.name, kind, ok, self.repeats,
                    float(np.median(millis)) if millis else float("nan"),
                    float(np.min(minDist)) if minDist else float("nan"),
                    float(np.median(durations)) if durations else float("nan"),
                    float(np.median(endErr)) if endErr else float("nan"),
                ))

    def verifyGradients(self):
        # Finite-difference check of the EGO cost gradient (smooth / collision / feasibility /
        # terminal). Uses a hand-built control polygon away from the piecewise kinks.
        optimizer = EgoOptimizer(EgoPlannerConfigStub())
        rng = np.random.default_rng(7)
        q = rng.normal(0.0, 0.5, (12, 3))
        ts = 0.4
        knots = EgoBspline.uniformKnots(len(q), ts)
        target = np.array([3.0, 0.0, 1.6])
        basePoints = [None] * len(q)
        directions = [None] * len(q)
        for i in range(3, len(q) - 3):
            basePoints[i] = q[i] - np.array([0.2, 0.0, 0.0])
            directions[i] = np.array([1.0, 0.0, 0.0])
        cost, grad = optimizer.combinedCost(q, knots, target, basePoints, directions, 0.5)
        eps = 1e-5
        worst = 0.0
        for i in range(3, len(q) - 3):
            for axis in range(3):
                qp = q.copy()
                qp[i, axis] += eps
                qm = q.copy()
                qm[i, axis] -= eps
                cp, _ = optimizer.combinedCost(qp, knots, target, basePoints, directions, 0.5)
                cm, _ = optimizer.combinedCost(qm, knots, target, basePoints, directions, 0.5)
                numeric = (cp - cm) / (2.0 * eps)
                analytic = grad[i, axis]
                worst = max(worst, abs(numeric - analytic))
        print("gradient max abs error = {:.3e}".format(worst))
        return worst


class EgoPlannerConfigStub:
    resolution = 0.15
    maxVel = 1.2
    maxAcc = 0.8
    dist0 = 0.3
    lambdaSmooth = 1.0
    lambdaCollision = 0.5
    lambdaFeasibility = 0.1
    terminalWeight = 0.5


if __name__ == "__main__":
    bench = PlannerBench()
    bench.verifyGradients()
    bench.run()