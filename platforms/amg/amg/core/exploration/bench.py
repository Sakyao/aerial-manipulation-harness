"""Offline regression for the exploration core (no Isaac dependency).

Run with: ``python -m amg.core.exploration.bench``.
"""

import time

import numpy as np

from amg.core.exploration.detector import Detection
from amg.core.exploration.frontier import FrontierConfig, FrontierMap
from amg.core.exploration.manager import ExploreConfig, ExploreManager
from amg.core.exploration.target_manager import TargetCandidateManager, TargetConfig, TargetObservation
from amg.core.exploration.tour import TourPlanner
from amg.core.exploration.viewpoint import ViewpointConfig, ViewpointSampler


class SyntheticEsdfConfig:
    unknownDistance = 10.0


class SyntheticEsdf:
    # Axis-aligned boxes plus a spherical observed region: TSDF weight is 1 inside the
    # observed region and 0 outside, exactly the known/unknown split the frontier code sees
    # from nvblox.
    def __init__(self, boxes, center, radius):
        self.boxes = [(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))
                      for lo, hi in boxes]
        self.center = np.asarray(center, dtype=np.float64)
        self.radius = float(radius)
        self.cfg = SyntheticEsdfConfig()

    def boxDistance(self, points):
        best = np.full(points.shape[0], np.inf)
        for lo, hi in self.boxes:
            outside = np.maximum(np.maximum(lo - points, 0.0), points - hi)
            outsideDistance = np.linalg.norm(outside, axis=1)
            insideDistance = np.min(np.minimum(points - lo, hi - points), axis=1)
            signed = np.where((points >= lo).all(axis=1) & (points <= hi).all(axis=1),
                              -insideDistance, outsideDistance)
            best = np.minimum(best, signed)
        return best

    def queryTsdf(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        distances = self.boxDistance(points)
        observed = np.linalg.norm(points - self.center, axis=1) <= self.radius
        weights = observed.astype(np.float64)
        return distances, weights

    def queryDistance(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        distances = self.boxDistance(points)
        observed = np.linalg.norm(points - self.center, axis=1) <= self.radius
        return np.where(observed, distances, float(self.cfg.unknownDistance))

    def queryEsdf(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        distances = self.queryDistance(points)
        return distances, np.zeros((points.shape[0], 3), dtype=np.float64)


class ReferenceStub:
    def __init__(self, position):
        self.positionValue = np.asarray(position, dtype=np.float64)
        self.levelQuat = np.array([1.0, 0.0, 0.0, 0.0])

    def position(self, time):
        return self.positionValue.copy()

    def velocity(self, time):
        return np.zeros(3)

    def remaining(self, time):
        return 1.0


class AvoidanceStub:
    def __init__(self, esdf, position):
        self.esdf = esdf
        self.reference = ReferenceStub(position)
        self.goal = None
        self.forcedYaw = None
        self.replans = 0

    def setGoal(self, goal, yaw=None):
        self.goal = np.asarray(goal, dtype=np.float64)
        self.forcedYaw = yaw

    def replan(self, startPos, time, speedScale=None):
        self.replans += 1
        self.reference.positionValue = np.asarray(startPos, dtype=np.float64)
        return True

    def dueReplan(self, time, clearance=None):
        return False

    def holdCurrent(self, time, position=None):
        self.goal = np.asarray(position, dtype=np.float64)
        return True


class ExploreBench:
    def buildEsdf(self):
        boxes = [
            ((-6.0, -4.0, 0.0), (-5.8, 4.0, 3.0)),
            ((5.8, -4.0, 0.0), (6.0, 4.0, 3.0)),
            ((-6.0, -4.0, 0.0), (6.0, -3.8, 3.0)),
            ((-6.0, 3.8, 0.0), (6.0, 4.0, 3.0)),
            ((-2.0, -1.0, 0.0), (-1.6, 0.4, 3.0)),
            ((1.5, 1.0, 0.0), (1.9, 2.4, 3.0)),
        ]
        return SyntheticEsdf(boxes, center=(-4.2, -2.6, 1.2), radius=3.2)

    def runFrontier(self, esdf):
        cfg = FrontierConfig()
        cfg.resolution = 0.2
        cfg.boxMin = [-6.0, -4.0, 0.0]
        cfg.boxMax = [6.0, 4.0, 3.0]
        cfg.clusterMin = 4
        frontier = FrontierMap(cfg, esdf)
        t0 = time.perf_counter()
        clusters = frontier.update([-4.2, -2.6, 1.2], radius=8.0)
        elapsed = (time.perf_counter() - t0) * 1e3
        assert len(clusters) > 0, "no frontier clusters found"
        assert frontier.stats()["known"] > 0, "no known voxels"
        print("[bench] frontier clusters={} known={:.2%} query={:.1f}ms total={:.1f}ms".format(
            len(clusters), frontier.stats()["knownFraction"],
            frontier.lastQueryMillis, elapsed))
        return frontier, clusters

    def runViewpoints(self, frontier, clusters, esdf):
        cfg = ViewpointConfig()
        cfg.angleStepDeg = 45.0
        cfg.radiusCount = 2
        cfg.minClearance = 0.5
        cfg.minVisibNum = 1
        sampler = ViewpointSampler(cfg, esdf)
        start = np.array([-4.2, -2.6, 1.2])
        total = 0
        t0 = time.perf_counter()
        for cluster in clusters[:4]:
            viewpoints = sampler.sample(cluster, start, frontier, frontier.boxMin, frontier.boxMax)
            total += len(viewpoints)
            for viewpoint in viewpoints:
                assert np.all(viewpoint.position >= frontier.boxMin)
                assert np.all(viewpoint.position <= frontier.boxMax)
        elapsed = (time.perf_counter() - t0) * 1e3
        assert total > 0, "no viewpoints generated"
        print("[bench] viewpoints={} (first {} clusters) {:.1f}ms".format(
            total, min(4, len(clusters)), elapsed))

    def runPersistentFrontier(self, frontier):
        before = {
            int(cluster.id): (cluster.center.copy(), len(cluster.viewpoints))
            for cluster in frontier.frontiers
        }
        for _ in range(2):
            clusters = frontier.update([-4.2, -2.6, 1.2], radius=8.0)
        assert clusters is frontier.frontiers
        after = {int(cluster.id): (cluster.center.copy(), len(cluster.viewpoints))
                 for cluster in frontier.frontiers}
        for clusterId, (center, viewpointCount) in after.items():
            if clusterId not in before:
                continue
            oldCenter, oldViewpointCount = before[clusterId]
            assert np.allclose(center, oldCenter), "unchanged cluster center moved"
            assert viewpointCount == oldViewpointCount, "unchanged viewpoints were resampled"
        idle = next((cluster for cluster in frontier.frontiers
                     if not cluster.viewpoints), None)
        if idle is not None:
            frontier.moveToDormant(idle)
            assert idle.id not in {cluster.id for cluster in frontier.frontiers}
            assert idle.id in {cluster.id for cluster in frontier.dormantFrontiers}
        print("[bench] persistent FIS ids={} dormant={} stable viewpoints".format(
            len(frontier.frontiers), len(frontier.dormantFrontiers)))

    def runTour(self, clusters):
        planner = TourPlanner()
        available = [cluster for cluster in clusters if cluster.viewpoints]
        tour, refined = planner.refine(np.array([-4.2, -2.6, 1.2]), 0.0, available, topK=3)
        assert refined, "no refined tour"
        assert tour.order, "empty global tour"
        print("[bench] tour nodes={} refined={} length={:.2f}".format(
            len(tour.nodes), len(refined), tour.length))

    def runTargets(self):
        cfg = TargetConfig()
        cfg.dedupRadius = 0.3
        cfg.confThreshold = 0.7
        cfg.confirmHits = 3
        cfg.confirmWindow = 1.5
        manager = TargetCandidateManager(cfg)
        position = np.array([-8.0, -5.0, 1.8])
        confirmed = []
        for index in range(3):
            observations = [TargetObservation(position + 0.02 * index, 0.8, [10, 10, 40, 40])]
            confirmed.extend(manager.addObservations(observations, time=index * 0.3, frameId=index))
        assert len(confirmed) == 1, "target was not confirmed on the third hit"
        duplicate = manager.addObservations(
            [TargetObservation(position, 0.9, [10, 10, 40, 40])], time=1.0, frameId=2)
        assert not duplicate, "duplicate frame was counted"
        other = manager.addObservations(
            [TargetObservation(position + np.array([1.0, 0.0, 0.0]), 0.8)], time=1.2, frameId=3)
        assert not other, "a distant target was merged with the confirmed one"
        assert len(manager.candidates) == 2, "candidate association failed"
        print("[bench] target confirmation/dedup ok, candidates={}".format(len(manager.candidates)))

    def runManager(self, esdf, clusters):
        cfg = ExploreConfig()
        cfg.exploreHz = 100.0
        cfg.minPlanInterval = 0.0
        cfg.frontier.resolution = 0.2
        cfg.frontier.boxMin = [-6.0, -4.0, 0.0]
        cfg.frontier.boxMax = [6.0, 4.0, 3.0]
        cfg.frontier.clusterMin = 4
        cfg.frontier.updateRadius = 8.0
        cfg.viewpoint.angleStepDeg = 45.0
        cfg.viewpoint.radiusCount = 2
        cfg.viewpoint.minClearance = 0.5
        cfg.viewpoint.minVisibNum = 1
        avoidance = AvoidanceStub(esdf, [-4.2, -2.6, 1.2])
        manager = ExploreManager(cfg, avoidance)
        replanned = manager.update(0.0, [-4.2, -2.6, 1.2], [-4.2, -2.6, 1.2])
        assert manager.state in (manager.STATE_EXEC, manager.STATE_PLAN), manager.state
        print("[bench] manager state={} replanned={} clusters={}".format(
            manager.state, replanned, len(manager.clusters)))

    def run(self):
        esdf = self.buildEsdf()
        frontier, clusters = self.runFrontier(esdf)
        self.runViewpoints(frontier, clusters, esdf)
        self.runPersistentFrontier(frontier)
        self.runTour(clusters)
        self.runTargets()
        self.runManager(esdf, clusters)
        print("[bench] PASS")


if __name__ == "__main__":
    ExploreBench().run()