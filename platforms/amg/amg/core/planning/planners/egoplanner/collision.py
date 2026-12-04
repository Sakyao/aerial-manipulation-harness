"""EGO collision-segment detection and base-point/direction generation.

Port of BsplineOptimizer::initControlPoints from ego-planner-swarm. The control polygon is
sampled to find occupied segments; for each segment a local A* search provides an escape
path, and every colliding control point gets a base point on the free side of the obstacle
plus a direction pointing into free space. The optimizer then penalises the projection
distance along that direction (the ESDF-free EGO collision cost).
"""

import numpy as np


class EgoCollision:
    ENOUGH_INTERVAL = 2

    def __init__(self, cfg, grid, astar):
        self.cfg = cfg
        self.grid = grid
        self.astar = astar
        self.segments = []
        self.baseMargin = float(cfg.inflation)

    def occupiedBatch(self, points, margin=None):
        limit = self.baseMargin if margin is None else float(margin)
        return self.grid.distances(np.asarray(points, dtype=np.float64).reshape(-1, 3)) <= limit

    def initControlPoints(self, ctrl):
        ctrl = np.asarray(ctrl, dtype=np.float64).reshape(-1, 3)
        count = len(ctrl)
        order = 3
        self.segments = self.findSegments(ctrl, order)
        basePoints = [None] * count
        directions = [None] * count
        if len(self.segments) == 0:
            return basePoints, directions

        for inId, outId in self.segments:
            astarPath = self.astar.search(ctrl[inId], ctrl[outId])
            if astarPath is None or len(astarPath) < 2:
                # The repair path is only used to obtain base points/directions for the
                # optimizer; its inflation does not define the final safety margin. A
                # colliding control point often sits just inside the 0.9 m planning band,
                # which makes the normal 0.9 m search reject its own start/end. Retry on
                # actual occupancy only so the optimizer can pull the curve back out; the
                # final trajectory still has to pass sampleCollision at 0.9 m.
                astarPath = self.astar.search(ctrl[inId], ctrl[outId], inflation=0.0)
            if astarPath is None or len(astarPath) < 2:
                return None, None
            self.assignSegment(ctrl, inId, outId, astarPath, basePoints, directions)
        return basePoints, directions

    def findSegments(self, ctrl, order):
        count = len(ctrl)
        if count < 2 * order + 1:
            return []
        totalLength = float(np.linalg.norm(ctrl[0] - ctrl[-1]))
        averageSpacing = totalLength / max(count - 1, 1)
        stepSize = self.grid.res / max(averageSpacing, 1e-6) / 1.5
        stepSize = min(1.0, max(0.05, stepSize))
        iEnd = count - order - (count - 2 * order) // 3
        entryIds = []
        samplePoints = []
        for i in range(order, iEnd + 1):
            a = 1.0
            while a > 0.0:
                entryIds.append(i)
                samplePoints.append(a * ctrl[i - 1] + (1.0 - a) * ctrl[i])
                a -= stepSize
        if not entryIds:
            return []
        distances = self.grid.distances(np.asarray(samplePoints, dtype=np.float64))
        segments = []
        inId = -1
        outId = -1
        sameOccStateTimes = self.ENOUGH_INTERVAL + 1
        lastOcc = False
        gotStart = False
        gotEnd = False
        gotEndMaybe = False
        for i, distance in zip(entryIds, distances):
            occ = bool(distance <= self.baseMargin)
            if occ and not lastOcc:
                if sameOccStateTimes > self.ENOUGH_INTERVAL or i == order:
                    inId = i - 1
                    gotStart = True
                sameOccStateTimes = 0
                gotEndMaybe = False
            elif not occ and lastOcc:
                outId = i
                gotEndMaybe = True
                sameOccStateTimes = 0
            else:
                sameOccStateTimes += 1
            if gotEndMaybe and (sameOccStateTimes > self.ENOUGH_INTERVAL or i == iEnd):
                gotEndMaybe = False
                gotEnd = True
            lastOcc = occ
            if gotStart and gotEnd:
                gotStart = False
                gotEnd = False
                segments.append((inId, outId))
        if gotStart and not gotEnd:
            segments.append((inId, iEnd))
        return segments

    def assignSegment(self, ctrl, inId, outId, astarPath, basePoints, directions):
        count = len(ctrl)
        path = np.asarray(astarPath, dtype=np.float64).reshape(-1, 3)
        gotId = -1
        for j in range(inId + 1, outId):
            law = ctrl[j + 1] - ctrl[j - 1]
            intersection = self.findIntersection(path, ctrl[j], law)
            if intersection is None:
                continue
            length = float(np.linalg.norm(intersection - ctrl[j]))
            if length <= 1e-5:
                continue
            base = self.findBasePoint(ctrl[j], intersection, length)
            if base is None:
                continue
            basePoints[j] = base
            directions[j] = (intersection - ctrl[j]) / length
            gotId = j

        if outId - inId == 1:
            law = ctrl[outId] - ctrl[inId]
            middle = 0.5 * (ctrl[outId] + ctrl[inId])
            intersection = self.findIntersection(path, middle, law)
            if intersection is not None and float(np.linalg.norm(intersection - middle)) > 0.01:
                basePoints[inId] = ctrl[inId]
                directions[inId] = (intersection - middle) / float(np.linalg.norm(intersection - middle))
                gotId = inId

        if gotId < 0:
            return -1
        for j in range(gotId + 1, min(outId + 1, count)):
            if basePoints[j] is None:
                basePoints[j] = basePoints[j - 1]
                directions[j] = directions[j - 1]
        for j in range(gotId - 1, max(inId - 1, -1), -1):
            if basePoints[j] is None:
                basePoints[j] = basePoints[j + 1]
                directions[j] = directions[j + 1]
        return gotId

    def findIntersection(self, path, point, law):
        # Walk the A* path until (p - point) . law changes sign, then interpolate the crossing.
        astarId = len(path) // 2
        value = float(np.dot(path[astarId] - point, law))
        lastValue = value
        while 0 <= astarId < len(path):
            lastId = astarId
            if value >= 0.0:
                astarId -= 1
            else:
                astarId += 1
            if astarId < 0 or astarId >= len(path):
                break
            value = float(np.dot(path[astarId] - point, law))
            if value * lastValue <= 0.0 and (abs(value) > 0.0 or abs(lastValue) > 0.0):
                denom = float(np.dot(law, path[astarId] - path[lastId]))
                if abs(denom) < 1e-9:
                    break
                t = float(np.dot(law, point - path[astarId])) / denom
                return path[astarId] + (path[astarId] - path[lastId]) * t
            lastValue = value
        return None

    def findBasePoint(self, point, intersection, length):
        # March from the A* side back toward the colliding control point and stop at the
        # first occupied sample, then step one voxel back into free space (EGO behaviour).
        resolution = float(self.grid.res)
        if length <= 1e-9:
            return None
        count = int(np.floor(length / resolution + 1e-9)) + 1
        aValues = length - resolution * np.arange(count, dtype=np.float64)
        aValues = aValues[aValues >= -1e-9]
        if aValues.size == 0:
            return None
        fractions = (aValues / length)[:, None]
        samples = fractions * intersection + (1.0 - fractions) * point
        occupied = self.occupiedBatch(samples)
        hit = np.nonzero(occupied)[0]
        if hit.size > 0:
            a = aValues[hit[0]] + resolution
        else:
            a = aValues[-1]
        return (a / length) * intersection + (1.0 - a / length) * point