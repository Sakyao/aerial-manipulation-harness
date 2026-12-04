"""Viewpoint sampling for frontier clusters.

Candidates follow FUEL's frontier sampling: horizontal rings around the cluster
average, a 15 degree angular step, and visibility/gain checks against the frontier
cells. The global and local tour planners choose among the sampled viewpoints.
"""

import numpy as np

from amg.core.exploration.heading import HeadingPlanner


class ViewpointConfig:
    radiusMin = 1.5
    radiusMax = 2.5
    radiusCount = 3
    angleStepDeg = 15.0
    zOffsets = [0.0]
    minClearance = 0.21
    minVisibNum = 15
    minViewpointDistance = 0.75
    minZ = -1e9
    maxZ = 1e9
    topViewNum = 15
    distanceWeight = 0.0
    fovDeg = 60.0
    fovMaxRange = 0.0
    yawStepDeg = 15.0
    yawRangeDeg = 90.0
    yawDeviationWeight = 0.0
    downsampleStep = 3
    minCandidateDist = 0.75
    minUnknownClearance = 0.21


class Viewpoint:
    def __init__(self, position, yaw, clusterId, visibNum, distance):
        self.position = np.asarray(position, dtype=np.float64).reshape(3)
        self.yaw = float(yaw)
        self.clusterId = int(clusterId)
        self.visibNum = int(visibNum)
        self.distance = float(distance)
        self.score = 0.0

    def distanceTo(self, point):
        return float(np.linalg.norm(self.position - np.asarray(point, dtype=np.float64)))


class ViewpointSampler:
    def __init__(self, cfg, esdf):
        self.cfg = cfg
        self.esdf = esdf

    def candidatePositions(self, cluster, boxMin, boxMax):
        cfg = self.cfg
        center = cluster.center
        radiusCount = max(1, int(cfg.radiusCount))
        radiusStep = (float(cfg.radiusMax) - float(cfg.radiusMin)) / float(radiusCount)
        radii = np.arange(
            float(cfg.radiusMin), float(cfg.radiusMax) + 1e-3, radiusStep)
        angles = np.deg2rad(np.arange(-180.0, 180.0, float(cfg.angleStepDeg)))
        zOffsets = list(cfg.zOffsets) if cfg.zOffsets else [0.0]
        positions = []
        for radius in radii:
            for angle in angles:
                for zOffset in zOffsets:
                    position = center + np.array([
                        radius * np.cos(angle),
                        radius * np.sin(angle),
                        float(zOffset),
                    ])
                    position[2] = min(max(float(position[2]), float(cfg.minZ)),
                                      float(cfg.maxZ))
                    if np.any(position < np.asarray(boxMin)) or np.any(position > np.asarray(boxMax)):
                        continue
                    positions.append(position)
        if not positions:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(positions, dtype=np.float64)

    def clearance(self, positions):
        if positions.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        queryDistance = getattr(self.esdf, "queryDistance", None)
        if queryDistance is not None:
            try:
                return np.asarray(queryDistance(positions), dtype=np.float64).reshape(-1)
            except (AttributeError, TypeError):
                pass
        distances, _ = self.esdf.queryEsdf(positions)
        return np.asarray(distances, dtype=np.float64).reshape(-1)

    def downsampleCells(self, cells, frontierMap):
        cells = np.asarray(cells, dtype=np.float64).reshape(-1, 3)
        step = max(1, int(self.cfg.downsampleStep))
        if step > 1 and cells.shape[0] > 0:
            cellSize = float(frontierMap.res) * step
            keys = np.floor((cells - frontierMap.boxMin[None, :]) / cellSize).astype(np.int64)
            _, indices = np.unique(keys, axis=0, return_index=True)
            cells = cells[np.sort(indices)]
        return cells

    def averageYaw(self, position, cells):
        if cells.shape[0] == 0:
            return 0.0
        position = np.asarray(position, dtype=np.float64).reshape(3)
        vectors = cells - position[None, :]
        lengths = np.linalg.norm(vectors, axis=1)
        valid = lengths > 1e-9
        if not np.any(valid):
            return 0.0
        directions = vectors[valid] / lengths[valid, None]
        reference = directions[0]
        dots = np.clip(directions @ reference, -1.0, 1.0)
        yaws = np.arccos(dots)
        cross = reference[0] * directions[:, 1] - reference[1] * directions[:, 0]
        yaws = np.where(cross < 0.0, -yaws, yaws)
        average = float(np.mean(yaws)) + float(np.arctan2(reference[1], reference[0]))
        return HeadingPlanner.wrapAngle(average)

    def nearUnknown(self, frontierMap, position):
        clearance = float(self.cfg.minUnknownClearance)
        if clearance <= 0.0:
            return False
        isNearUnknown = getattr(frontierMap, "isNearUnknown", None)
        if isNearUnknown is not None:
            return bool(isNearUnknown(position, clearance))
        return bool(frontierMap.unknownClearance(position, clearance) < clearance)

    def sample(self, cluster, startPos, frontierMap, boxMin, boxMax):
        cfg = self.cfg
        positions = self.candidatePositions(cluster, boxMin, boxMax)
        if positions.shape[0] == 0:
            cluster.viewpoints = []
            return []
        distances = self.clearance(positions)
        positions = positions[distances >= float(cfg.minClearance)]
        if positions.shape[0] == 0:
            cluster.viewpoints = []
            return []
        if float(cfg.minUnknownClearance) > 0.0:
            positions = np.asarray(
                [position for position in positions
                 if not self.nearUnknown(frontierMap, position)],
                dtype=np.float64).reshape(-1, 3)
        if positions.shape[0] == 0:
            cluster.viewpoints = []
            return []

        cells = self.downsampleCells(cluster.cells, frontierMap)
        startPos = np.asarray(startPos, dtype=np.float64).reshape(3)
        maxRange = float(cfg.fovMaxRange) if float(cfg.fovMaxRange) > 0.0 else None

        viewpoints = []
        for position in positions:
            yaw = self.averageYaw(position, cells)
            mask = HeadingPlanner.fovMask(
                position, yaw, cells, float(cfg.fovDeg), maxRange)
            fovCount = int(np.count_nonzero(mask))
            if fovCount <= int(cfg.minVisibNum):
                continue
            visibleCells = cells[mask]
            visibNum = frontierMap.raycastVisible(position, visibleCells)
            if visibNum <= int(cfg.minVisibNum):
                continue
            distance = float(np.linalg.norm(position - startPos))
            viewpoint = Viewpoint(position, yaw, cluster.id, visibNum, distance)
            viewpoint.score = float(visibNum)
            viewpoints.append(viewpoint)

        viewpoints.sort(key=lambda viewpoint: viewpoint.score, reverse=True)
        cluster.viewpoints = viewpoints[:max(1, int(cfg.topViewNum))]
        return cluster.viewpoints