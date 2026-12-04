"""Frontier extraction from the nvblox TSDF/ESDF map.

The exploration grid is a world-aligned boolean lattice maintained incrementally from the
fused TSDF: a voxel is *known* once its fusion weight is non-zero, *free* when its TSDF is
positive and *occupied* otherwise. Frontier voxels are known-free voxels with at least one
unknown 6-neighbour; connected components above ``clusterMin`` become exploration targets.
"""

import numpy as np


class FrontierConfig:
    resolution = 0.2
    boxMin = [-18.0, -18.0, 1.0]
    boxMax = [-2.0, 2.0, 4.0]
    updateRadius = 8.0
    updateChunk = 100000
    clusterMin = 8
    clusterSizeXy = 1.5
    clusterSizeZ = 10.0
    visibilityStep = 0.25
    visibilityUnknownFraction = 0.0


class FrontierCluster:
    def __init__(self, index, cells):
        self.id = int(index)
        self.cells = np.asarray(cells, dtype=np.float64).reshape(-1, 3)
        self.size = int(self.cells.shape[0])
        self.boxMin = self.cells.min(axis=0)
        self.boxMax = self.cells.max(axis=0)
        self.center = self.cells.mean(axis=0)
        self.viewpoints = []
        self.previousCells = np.empty((0, 3), dtype=np.float64)
        self.dormant = False

    def distanceTo(self, point):
        return float(np.linalg.norm(self.center - np.asarray(point, dtype=np.float64)))


class FrontierMap:
    NEIGHBOR6 = None

    def __init__(self, cfg, esdf):
        from scipy import ndimage

        self.ndimage = ndimage
        self.cfg = cfg
        self.esdf = esdf
        self.res = float(cfg.resolution)
        self.boxMin = np.asarray(cfg.boxMin, dtype=np.float64).reshape(3)
        self.boxMax = np.asarray(cfg.boxMax, dtype=np.float64).reshape(3)
        self.gridMin = np.floor(self.boxMin / self.res).astype(np.int64)
        self.gridMax = np.ceil(self.boxMax / self.res).astype(np.int64)
        shape = (self.gridMax - self.gridMin + 1).astype(np.int64)
        self.shape = tuple(int(v) for v in shape)
        self.reset()

    def reset(self):
        self.known = np.zeros(self.shape, dtype=bool)
        self.free = np.zeros(self.shape, dtype=bool)
        self.occupied = np.zeros(self.shape, dtype=bool)
        self.frontierMask = np.zeros(self.shape, dtype=bool)
        self.frontierFlag = np.zeros(self.shape, dtype=bool)
        self.frontiers = []
        self.dormantFrontiers = []
        self.clusters = self.frontiers
        self.nextClusterId = 1
        self.updateCount = 0
        self.lastQueryMillis = 0.0
        self.lastUpdateMin = None
        self.lastUpdateMax = None

    def buildNeighbor6(self):
        if FrontierMap.NEIGHBOR6 is None:
            structure = np.zeros((3, 3, 3), dtype=bool)
            structure[1, 1, 1] = True
            structure[0, 1, 1] = True
            structure[2, 1, 1] = True
            structure[1, 0, 1] = True
            structure[1, 2, 1] = True
            structure[1, 1, 0] = True
            structure[1, 1, 2] = True
            FrontierMap.NEIGHBOR6 = structure
        return FrontierMap.NEIGHBOR6

    def update(self, center, radius=None):
        # Refresh the TSDF lattice inside a box around the vehicle. Restricting z to the
        # configured exploration band keeps the point count independent of the environment
        # height.
        import time as wallClock

        center = np.asarray(center, dtype=np.float64).reshape(3)
        radius = float(self.cfg.updateRadius if radius is None else radius)
        lo = np.maximum(center - radius, self.boxMin)
        hi = np.minimum(center + radius, self.boxMax)
        lo[2] = self.boxMin[2]
        hi[2] = self.boxMax[2]
        loIdx = np.floor(lo / self.res).astype(np.int64) - self.gridMin
        hiIdx = np.ceil(hi / self.res).astype(np.int64) - self.gridMin
        loIdx = np.clip(loIdx, 0, np.asarray(self.shape) - 1)
        hiIdx = np.clip(hiIdx, 0, np.asarray(self.shape) - 1)
        if np.any(hiIdx < loIdx):
            return self.clusters

        xs = (self.gridMin[0] + np.arange(loIdx[0], hiIdx[0] + 1)) * self.res
        ys = (self.gridMin[1] + np.arange(loIdx[1], hiIdx[1] + 1)) * self.res
        zs = (self.gridMin[2] + np.arange(loIdx[2], hiIdx[2] + 1)) * self.res
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        points = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

        tStart = wallClock.perf_counter()
        distances = np.empty(points.shape[0], dtype=np.float64)
        weights = np.empty(points.shape[0], dtype=np.float64)
        chunk = max(1, int(self.cfg.updateChunk))
        for start in range(0, points.shape[0], chunk):
            blockDistances, blockWeights = self.queryTsdf(points[start:start + chunk])
            distances[start:start + chunk] = blockDistances
            weights[start:start + chunk] = blockWeights
        self.lastQueryMillis = (wallClock.perf_counter() - tStart) * 1e3

        known = weights > 0.0
        free = known & (distances >= 0.0)
        occupied = known & ~free
        sl = (slice(int(loIdx[0]), int(hiIdx[0]) + 1),
              slice(int(loIdx[1]), int(hiIdx[1]) + 1),
              slice(int(loIdx[2]), int(hiIdx[2]) + 1))
        localShape = self.localShape(loIdx, hiIdx)
        newKnown = known.reshape(localShape)
        newFree = free.reshape(localShape)
        newOccupied = occupied.reshape(localShape)
        # Last observation wins for voxels that carry a weight; never-known voxels keep
        # their previous state (nvblox fusion is monotonic in practice).
        self.free[sl] = np.where(newKnown, newFree, self.free[sl])
        self.occupied[sl] = np.where(newKnown, newOccupied, self.occupied[sl])
        self.known[sl] = self.known[sl] | newKnown

        unknown = ~self.known
        unknownNear = self.ndimage.binary_dilation(unknown, structure=self.buildNeighbor6())
        self.frontierMask = self.free & unknownNear

        updateMin = (self.gridMin + loIdx) * self.res
        updateMax = (self.gridMin + hiIdx) * self.res
        self.lastUpdateMin = np.asarray(updateMin, dtype=np.float64)
        self.lastUpdateMax = np.asarray(updateMax, dtype=np.float64)
        self.removeChangedFrontiers(updateMin, updateMax)
        self.addNewFrontiers(loIdx, hiIdx)
        self.clusters = self.frontiers
        self.updateCount += 1
        return self.frontiers

    def boxesOverlap(self, firstMin, firstMax, secondMin, secondMax):
        for axis in range(3):
            if (float(firstMax[axis]) < float(secondMin[axis]) - 1e-3 or
                    float(secondMax[axis]) < float(firstMin[axis]) - 1e-3):
                return False
        return True

    def clearFlags(self, cluster):
        cells = np.asarray(cluster.cells, dtype=np.float64).reshape(-1, 3)
        indices = np.round(cells / self.res).astype(np.int64) - self.gridMin
        valid = ((indices >= 0) & (indices < np.asarray(self.shape))).all(axis=1)
        if valid.any():
            indices = indices[valid]
            self.frontierFlag[indices[:, 0], indices[:, 1], indices[:, 2]] = False

    def frontierChanged(self, cluster):
        cells = np.asarray(cluster.cells, dtype=np.float64).reshape(-1, 3)
        indices = np.round(cells / self.res).astype(np.int64) - self.gridMin
        valid = ((indices >= 0) & (indices < np.asarray(self.shape))).all(axis=1)
        if not valid.all():
            return True
        if not valid.any():
            return False
        indices = indices[valid]
        return bool(np.any(~self.frontierMask[
            indices[:, 0], indices[:, 1], indices[:, 2]]))

    def removeChangedFrontiers(self, updateMin, updateMax):
        for collection in (self.frontiers, self.dormantFrontiers):
            kept = []
            for cluster in collection:
                if (self.boxesOverlap(cluster.boxMin, cluster.boxMax, updateMin, updateMax)
                        and self.frontierChanged(cluster)):
                    self.clearFlags(cluster)
                    continue
                kept.append(cluster)
            collection[:] = kept

    def addNewFrontiers(self, loIdx, hiIdx):
        searchLo = np.maximum(np.asarray(loIdx, dtype=np.int64) - 1, 0)
        searchHi = np.minimum(np.asarray(hiIdx, dtype=np.int64) + 1,
                              np.asarray(self.shape) - 1)
        sl = (slice(int(searchLo[0]), int(searchHi[0]) + 1),
              slice(int(searchLo[1]), int(searchHi[1]) + 1),
              slice(int(searchLo[2]), int(searchHi[2]) + 1))
        unclaimed = self.frontierMask[sl] & ~self.frontierFlag[sl]
        if not unclaimed.any():
            return
        labels, count = self.ndimage.label(
            unclaimed, structure=np.ones((3, 3, 3), dtype=bool))
        for labelId in range(1, int(count) + 1):
            localIndices = np.argwhere(labels == labelId)
            globalIndices = localIndices + searchLo
            self.frontierFlag[
                globalIndices[:, 0], globalIndices[:, 1], globalIndices[:, 2]] = True
            if localIndices.shape[0] <= int(self.cfg.clusterMin):
                continue
            cells = (globalIndices + self.gridMin) * self.res
            for part in self.splitCluster(cells):
                if part.shape[0] <= int(self.cfg.clusterMin):
                    continue
                cluster = FrontierCluster(self.nextClusterId, part)
                self.nextClusterId += 1
                self.frontiers.append(cluster)

    def moveToDormant(self, cluster):
        for index, current in enumerate(self.frontiers):
            if current is cluster or current.id == cluster.id:
                self.frontiers.pop(index)
                break
        cluster.dormant = True
        if not any(current.id == cluster.id for current in self.dormantFrontiers):
            self.dormantFrontiers.append(cluster)
        self.clusters = self.frontiers

    def localShape(self, loIdx, hiIdx):
        return (int(hiIdx[0] - loIdx[0] + 1),
                int(hiIdx[1] - loIdx[1] + 1),
                int(hiIdx[2] - loIdx[2] + 1))

    def queryTsdf(self, points):
        queryTsdf = getattr(self.esdf, "queryTsdf", None)
        if queryTsdf is not None:
            distances, weights = queryTsdf(points)
            return (np.asarray(distances, dtype=np.float64).reshape(-1),
                    np.asarray(weights, dtype=np.float64).reshape(-1))
        distances, _ = self.esdf.queryEsdf(points)
        distances = np.asarray(distances, dtype=np.float64).reshape(-1)
        unknown = distances >= float(getattr(self.esdf.cfg, "unknownDistance", 10.0)) * 0.99
        weights = np.where(unknown, 0.0, 1.0)
        return distances, weights

    def splitCluster(self, cells):
        # FUEL splits an oversized frontier only in the horizontal plane. The vertical
        # extent is deliberately not used here: cluster_size_z is a merge constraint, not
        # a reason to cut one frontier into many short vertical pieces.
        groups = [np.asarray(cells, dtype=np.float64).reshape(-1, 3)]
        result = []
        while groups:
            group = groups.pop()
            mean = group[:, :2].mean(axis=0)
            horizontal = np.linalg.norm(group[:, :2] - mean[None, :], axis=1)
            if float(horizontal.max(initial=0.0)) <= float(self.cfg.clusterSizeXy):
                result.append(group)
                continue
            centered = group[:, :2] - mean[None, :]
            covariance = centered.T @ centered
            try:
                eigvalues, eigvectors = np.linalg.eigh(covariance)
                direction = eigvectors[:, int(np.argmax(eigvalues))]
            except np.linalg.LinAlgError:
                direction = np.array([1.0, 0.0])
            projection = centered @ direction
            order = np.argsort(projection)
            split = group.shape[0] // 2
            left = group[order[:split]]
            right = group[order[split:]]
            if left.shape[0] < int(self.cfg.clusterMin) or right.shape[0] < int(self.cfg.clusterMin):
                result.append(group)
            else:
                groups.extend([left, right])
        return result

    def coverageFraction(self, cluster):
        return self.remainingFraction(cluster.cells)

    def isFrontierCovered(self, cluster, minFraction=0.15):
        reference = cluster.previousCells
        if reference.size == 0:
            reference = cluster.cells
        return self.remainingFraction(reference) <= float(minFraction)

    def isAnyFrontierCovered(self, minFraction=0.15):
        if self.lastUpdateMin is None or self.lastUpdateMax is None:
            return False
        for collection in (self.frontiers, self.dormantFrontiers):
            for cluster in collection:
                if not self.boxesOverlap(
                        cluster.boxMin, cluster.boxMax,
                        self.lastUpdateMin, self.lastUpdateMax):
                    continue
                if self.remainingFraction(cluster.cells) <= float(minFraction):
                    return True
        return False

    def remainingFraction(self, cells):
        cells = np.asarray(cells, dtype=np.float64).reshape(-1, 3)
        if cells.shape[0] == 0:
            return 0.0
        indices = np.round(cells / self.res).astype(np.int64) - self.gridMin
        valid = ((indices >= 0) & (indices < np.asarray(self.shape))).all(axis=1)
        if not valid.any():
            return 1.0
        indices = indices[valid]
        remaining = int(np.count_nonzero(
            self.frontierMask[indices[:, 0], indices[:, 1], indices[:, 2]]))
        return float(remaining) / float(cells.shape[0])

    def unknownClearance(self, position, radius=1.0):
        position = np.asarray(position, dtype=np.float64).reshape(3)
        center = np.round(position / self.res).astype(np.int64) - self.gridMin
        if np.any(center < 0) or np.any(center >= np.asarray(self.shape)):
            return np.inf
        radiusCells = max(1, int(np.ceil(float(radius) / self.res)))
        lo = np.maximum(center - radiusCells, 0)
        hi = np.minimum(center + radiusCells + 1, np.asarray(self.shape))
        crop = self.known[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        unknown = np.argwhere(~crop)
        if unknown.shape[0] == 0:
            return np.inf
        centers = (unknown + lo + self.gridMin) * self.res
        return float(np.min(np.linalg.norm(centers - position[None, :], axis=1)))

    def isNearUnknown(self, position, clearance):
        position = np.asarray(position, dtype=np.float64).reshape(3)
        center = np.round(position / self.res).astype(np.int64) - self.gridMin
        if np.any(center < 0) or np.any(center >= np.asarray(self.shape)):
            return True
        radius = int(np.floor(float(clearance) / self.res))
        lo = np.maximum(center - np.array([radius, radius, 1]), 0)
        hi = np.minimum(center + np.array([radius, radius, 1]) + 1, np.asarray(self.shape))
        crop = self.known[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        return bool(np.any(~crop))

    def isKnownFree(self, position):
        position = np.asarray(position, dtype=np.float64).reshape(3)
        index = np.round(position / self.res).astype(np.int64) - self.gridMin
        if np.any(index < 0) or np.any(index >= np.asarray(self.shape)):
            return False
        cell = tuple(int(value) for value in index)
        return bool(self.known[cell] and not self.occupied[cell])

    def raycastVisible(self, start, targets):
        # CPU visibility check for viewpoint scoring: sample the known lattice along every
        # ray in one vectorised batch per candidate. Occupied cells block; mostly-unknown
        # rays are rejected so a viewpoint cannot "see" the frontier through an unmapped
        # wall.
        start = np.asarray(start, dtype=np.float64).reshape(3)
        targets = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
        if targets.shape[0] == 0:
            return 0
        step = float(self.cfg.visibilityStep)
        maxSteps = 64
        vectors = targets - start[None, :]
        distances = np.linalg.norm(vectors, axis=1)
        counts = np.clip(np.ceil(distances / step).astype(np.int64), 2, maxSteps)
        steps = np.arange(1, maxSteps + 1, dtype=np.float64)[None, :]
        valid = steps <= counts[:, None]
        ratios = steps / counts[:, None].astype(np.float64)
        points = start[None, None, :] + ratios[:, :, None] * vectors[:, None, :]
        indices = np.round(points / self.res).astype(np.int64) - self.gridMin
        shape = np.asarray(self.shape)
        inBounds = ((indices >= 0) & (indices < shape)).all(axis=2) & valid
        flat = indices[inBounds]
        if flat.shape[0] == 0:
            return 0
        occupied = self.occupied[flat[:, 0], flat[:, 1], flat[:, 2]]
        known = self.known[flat[:, 0], flat[:, 1], flat[:, 2]]
        visible = 0
        offset = 0
        for index in range(targets.shape[0]):
            count = int(np.count_nonzero(inBounds[index]))
            if count == 0:
                continue
            occupiedRay = occupied[offset:offset + count]
            knownRay = known[offset:offset + count]
            offset += count
            if occupiedRay.any():
                continue
            unknownFraction = 1.0 - float(np.count_nonzero(knownRay)) / float(count)
            if unknownFraction <= float(self.cfg.visibilityUnknownFraction):
                visible += 1
        return visible

    def stats(self):
        total = int(np.prod(self.shape))
        known = int(np.count_nonzero(self.known))
        free = int(np.count_nonzero(self.free))
        return {
            "voxels": total,
            "known": known,
            "free": free,
            "knownFraction": float(known) / float(max(total, 1)),
            "freeFraction": float(free) / float(max(total, 1)),
            "clusters": len(self.clusters),
            "queryMs": float(self.lastQueryMillis),
        }