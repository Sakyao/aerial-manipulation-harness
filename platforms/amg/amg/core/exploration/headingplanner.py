"""Trajectory-level heading planning for exploration.

This is the Python counterpart of FUEL's ``HeadingPlanner::searchPathOfYaw``: sample
positions along the position trajectory, score camera yaw candidates by the number of
visible frontier cells, and choose a yaw sequence with a yaw-rate penalty. The output is
a time-indexed yaw table on the position reference; it is not a target tracker.
"""

import numpy as np

from amg.core.exploration.heading import HeadingPlanner


class HeadingConfig:
    segmentCount = 12
    yawStepDeg = 15.0
    yawRangeDeg = 60.0
    maxYawRateDeg = 60.0
    rateWeight = 0.05
    frontierMaxCells = 160
    fovMaxRange = 6.0


class TrajectoryHeadingPlanner:
    def __init__(self, frontierMap, fovDeg, cfg=None):
        self.frontierMap = frontierMap
        self.fovDeg = max(1.0, float(fovDeg))
        self.cfg = cfg if cfg is not None else HeadingConfig()
        self.lastGain = 0.0

    def frontierCells(self):
        indices = np.argwhere(self.frontierMap.frontierMask)
        if indices.shape[0] > int(self.cfg.frontierMaxCells):
            stride = int(np.ceil(indices.shape[0] / float(self.cfg.frontierMaxCells)))
            indices = indices[::stride]
        return (indices + self.frontierMap.gridMin[None, :]) * float(self.frontierMap.res)

    def infoGain(self, position, yaw, cells):
        if cells.shape[0] == 0:
            return 0
        mask = HeadingPlanner.fovMask(
            position, yaw, cells, self.fovDeg, self.cfg.fovMaxRange)
        if not np.any(mask):
            return 0
        return int(self.frontierMap.raycastVisible(position, cells[mask]))

    def plan(self, trajectory, tStart, startYaw, endYaw):
        duration = float(trajectory.duration)
        count = max(2, int(self.cfg.segmentCount))
        times = float(tStart) + np.linspace(0.0, duration, count + 1)
        relative = times - float(tStart)
        positions = np.asarray([trajectory.positionAt(float(t)) for t in relative],
                               dtype=np.float64)
        cells = self.frontierCells()

        delta = (float(endYaw) - float(startYaw) + np.pi) % (2.0 * np.pi) - np.pi
        endYawUnwrapped = float(startYaw) + delta
        baseYaws = np.linspace(float(startYaw), endYawUnwrapped, count + 1)
        offsets = np.deg2rad(np.arange(
            -float(self.cfg.yawRangeDeg),
            float(self.cfg.yawRangeDeg) + 0.5 * float(self.cfg.yawStepDeg),
            float(self.cfg.yawStepDeg)))
        dt = max(duration / count, 1e-6)
        maxStep = np.deg2rad(float(self.cfg.maxYawRateDeg)) * dt

        layers = [np.array([float(startYaw)])]
        prevYaws = layers[0]
        prevScores = np.array([0.0])
        parents = []
        for index in range(1, count):
            candidates = baseYaws[index] + offsets
            gains = np.asarray([
                self.infoGain(positions[index], HeadingPlanner.wrapAngle(yaw), cells)
                for yaw in candidates
            ], dtype=np.float64)
            scores = np.full(candidates.shape[0], -np.inf)
            parent = np.zeros(candidates.shape[0], dtype=np.int64)
            for candidateIndex, yaw in enumerate(candidates):
                differences = np.abs(HeadingPlanner.wrapAngles(yaw - prevYaws))
                penalty = self.cfg.rateWeight * differences
                excess = np.maximum(0.0, differences - maxStep)
                penalty = penalty + 1.0e4 * excess * excess
                values = prevScores + gains[candidateIndex] - penalty
                best = int(np.argmax(values))
                scores[candidateIndex] = values[best]
                parent[candidateIndex] = best
            parents.append(parent)
            layers.append(candidates)
            prevYaws = candidates
            prevScores = scores

        differences = np.abs(HeadingPlanner.wrapAngles(endYawUnwrapped - prevYaws))
        penalty = self.cfg.rateWeight * differences
        excess = np.maximum(0.0, differences - maxStep)
        penalty = penalty + 1.0e4 * excess * excess
        values = prevScores - penalty
        best = int(np.argmax(values))
        self.lastGain = float(values[best])

        indices = [best]
        for parent in reversed(parents):
            indices.append(int(parent[indices[-1]]))
        indices.reverse()
        yaws = [float(layers[layer][indices[layer]]) for layer in range(len(layers))]
        yaws.append(float(endYawUnwrapped))
        return times, np.asarray(yaws, dtype=np.float64)