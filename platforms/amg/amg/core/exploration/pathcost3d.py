# FUEL-style 3D path costs for the global frontier tour. The global tour uses a
# 0.4 m search lattice, matching FUEL's ViewNode::searchPath. The local EGO planner
# still owns execution safety; this cost only ranks frontier viewpoints.

import heapq

import numpy as np


class FrontierPathCost3D:
    def __init__(self, frontierMap, clearance=0.21, cacheLimit=64):
        self.map = frontierMap
        self.clearance = float(clearance)
        self.cacheLimit = int(cacheLimit)
        self.scale = max(1, int(round(0.4 / max(float(frontierMap.res), 1e-6))))
        self.pathRes = float(frontierMap.res) * float(self.scale)
        shape = np.asarray(frontierMap.shape, dtype=np.int64)
        self.shape = tuple(int(v) for v in (shape + self.scale - 1) // self.scale)
        self.cache = {}
        self.distanceFields = {}
        self.graph = None
        self.blocked = None
        self.fineBlocked = None
        self.cachedUpdate = -1
        self.freeIndex = None
        self.lastFailure = ""

    def fineCell(self, point):
        point = np.asarray(point, dtype=np.float64).reshape(3)
        cell = np.round(point / float(self.map.res)).astype(np.int64) - self.map.gridMin
        return (int(cell[0]), int(cell[1]), int(cell[2]))

    def validFineCell(self, cell):
        return bool(0 <= int(cell[0]) < self.map.shape[0] and
                    0 <= int(cell[1]) < self.map.shape[1] and
                    0 <= int(cell[2]) < self.map.shape[2])

    def cellOf(self, point):
        fine = self.fineCell(point)
        cell = np.floor(np.asarray(fine, dtype=np.float64) / float(self.scale)).astype(
            np.int64)
        return (int(cell[0]), int(cell[1]), int(cell[2]))

    def validCell(self, cell):
        return bool(0 <= int(cell[0]) < self.shape[0] and
                    0 <= int(cell[1]) < self.shape[1] and
                    0 <= int(cell[2]) < self.shape[2])

    def buildBlocked(self):
        if self.blocked is not None and self.cachedUpdate == int(self.map.updateCount):
            return self.blocked
        from scipy import ndimage

        occupied = np.asarray(self.map.occupied, dtype=bool)
        knownFree = np.asarray(self.map.known, dtype=bool) & np.asarray(
            self.map.free, dtype=bool)
        fineBlocked = ~knownFree
        if occupied.any():
            radius = max(1, int(np.ceil(
                float(self.clearance) / max(float(self.map.res), 1e-6))))
            fineBlocked |= ndimage.binary_dilation(
                occupied, structure=np.ones((3, 3, 3), dtype=bool),
                iterations=radius)
        coarseShape = np.asarray(self.shape, dtype=np.int64)
        centers = []
        for axis in range(3):
            values = np.arange(int(coarseShape[axis]), dtype=np.int64) * self.scale
            values = values + self.scale // 2
            values = np.minimum(values, np.asarray(self.map.shape)[axis] - 1)
            centers.append(values)
        blocked = fineBlocked[np.ix_(centers[0], centers[1], centers[2])]
        self.fineBlocked = fineBlocked
        self.blocked = np.asarray(blocked, dtype=bool)
        self.cache.clear()
        self.distanceFields.clear()
        self.graph = None
        self.cachedUpdate = int(self.map.updateCount)
        return self.blocked

    def buildGraph(self):
        blocked = self.buildBlocked()
        if self.graph is not None:
            return self.graph
        from scipy.sparse import csr_matrix

        free = ~blocked
        shape = free.shape
        index = np.full(shape, -1, dtype=np.int64)
        freeIndices = np.argwhere(free)
        index[freeIndices[:, 0], freeIndices[:, 1], freeIndices[:, 2]] = np.arange(
            freeIndices.shape[0], dtype=np.int64)
        self.freeIndex = index
        rows = []
        cols = []
        weights = []
        offsets = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    offsets.append((dx, dy, dz, self.pathRes * np.sqrt(
                        dx * dx + dy * dy + dz * dz)))
        for dx, dy, dz, weight in offsets:
            source = freeIndices
            target = source + np.array([dx, dy, dz], dtype=np.int64)
            valid = ((target[:, 0] >= 0) & (target[:, 0] < shape[0]) &
                     (target[:, 1] >= 0) & (target[:, 1] < shape[1]) &
                     (target[:, 2] >= 0) & (target[:, 2] < shape[2]))
            source = source[valid]
            target = target[valid]
            targetIndex = index[target[:, 0], target[:, 1], target[:, 2]]
            validTarget = targetIndex >= 0
            source = source[validTarget]
            targetIndex = targetIndex[validTarget]
            sourceIndex = index[source[:, 0], source[:, 1], source[:, 2]]
            rows.append(sourceIndex)
            cols.append(targetIndex)
            weights.append(np.full(sourceIndex.shape[0], weight, dtype=np.float64))
        count = int(freeIndices.shape[0])
        if count == 0:
            self.graph = csr_matrix((0, 0), dtype=np.float64)
        else:
            self.graph = csr_matrix(
                (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                shape=(count, count))
        self.distanceFields.clear()
        return self.graph

    def distanceField(self, startCell):
        startCell = (int(startCell[0]), int(startCell[1]), int(startCell[2]))
        cached = self.distanceFields.get(startCell)
        if cached is not None:
            return cached
        blocked = self.buildBlocked()
        if not self.validCell(startCell) or blocked[startCell]:
            return None
        from scipy.sparse.csgraph import dijkstra

        graph = self.buildGraph()
        source = int(self.freeIndex[startCell])
        distances = dijkstra(graph, directed=True, indices=source)
        field = np.full(blocked.shape, np.inf, dtype=np.float64)
        free = ~blocked
        field[free] = distances[self.freeIndex[free]]
        if len(self.distanceFields) >= self.cacheLimit:
            self.distanceFields.clear()
        self.distanceFields[startCell] = field
        return field

    def precompute(self, points):
        # The old implementation searched every source before the cost matrix. FUEL
        # only searches when an edge is actually needed; keep this hook as a no-op.
        return

    def lineClear(self, start, end):
        start = np.asarray(start, dtype=np.float64).reshape(3)
        end = np.asarray(end, dtype=np.float64).reshape(3)
        distance = float(np.linalg.norm(end - start))
        if distance < 1e-6:
            return True
        self.buildBlocked()
        count = max(2, int(np.ceil(distance / (float(self.map.res) * 0.5))))
        ratios = np.linspace(0.0, 1.0, count, endpoint=True)
        points = start[None, :] + ratios[:, None] * (end - start)[None, :]
        cells = np.round(points / float(self.map.res)).astype(np.int64) - self.map.gridMin
        shape = np.asarray(self.map.shape, dtype=np.int64)
        valid = ((cells >= 0) & (cells < shape)).all(axis=1)
        if not bool(valid.all()):
            return False
        return not bool(self.fineBlocked[cells[:, 0], cells[:, 1], cells[:, 2]].any())

    def cost(self, start, end):
        start = np.asarray(start, dtype=np.float64).reshape(3)
        end = np.asarray(end, dtype=np.float64).reshape(3)
        straight = float(np.linalg.norm(end - start))
        if straight < 1e-6:
            return 0.0
        if self.lineClear(start, end):
            return straight
        startCell = self.cellOf(start)
        endCell = self.cellOf(end)
        if not self.validCell(startCell) or not self.validCell(endCell):
            self.lastFailure = "out_of_bounds"
            return 1000.0
        key = (int(startCell[0]), int(startCell[1]), int(startCell[2]),
               int(endCell[0]), int(endCell[1]), int(endCell[2]))
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        field = self.distanceField(startCell)
        if field is None:
            value = 1000.0
            self.lastFailure = "blocked_start"
        else:
            value = float(field[endCell])
            if not np.isfinite(value):
                value = 1000.0
                self.lastFailure = "no_path"
            else:
                value = max(straight, value)
                self.lastFailure = ""
        if len(self.cache) >= 8192:
            self.cache.clear()
        self.cache[key] = value
        return value

    def search(self, start, end):
        start = np.asarray(start, dtype=np.float64).reshape(3)
        end = np.asarray(end, dtype=np.float64).reshape(3)
        startCell = self.cellOf(start)
        endCell = self.cellOf(end)
        blocked = self.buildBlocked()
        if (not self.validCell(startCell) or not self.validCell(endCell)
                or blocked[startCell] or blocked[endCell]):
            return [start, end]
        gScore = np.full(blocked.shape, np.inf, dtype=np.float64)
        parent = {}
        gScore[startCell] = 0.0
        heap = [(0.0, startCell)]
        neighbors = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    neighbors.append((dx, dy, dz, np.sqrt(dx * dx + dy * dy + dz * dz)))
        found = False
        while heap:
            _, current = heapq.heappop(heap)
            if current == endCell:
                found = True
                break
            currentCost = gScore[current]
            for dx, dy, dz, step in neighbors:
                nextCell = (current[0] + dx, current[1] + dy, current[2] + dz)
                if not self.validCell(nextCell) or blocked[nextCell]:
                    continue
                tentative = currentCost + step
                if tentative < gScore[nextCell]:
                    gScore[nextCell] = tentative
                    parent[nextCell] = current
                    heuristic = np.sqrt(
                        (nextCell[0] - endCell[0]) ** 2 +
                        (nextCell[1] - endCell[1]) ** 2 +
                        (nextCell[2] - endCell[2]) ** 2)
                    heapq.heappush(heap, (tentative + heuristic, nextCell))
        if not found:
            return [start, end]
        cells = []
        current = endCell
        while True:
            cells.append(current)
            if current == startCell:
                break
            current = parent[current]
        cells.reverse()
        points = []
        for index, cell in enumerate(cells):
            ratio = float(index) / float(max(1, len(cells) - 1))
            points.append(start + ratio * (end - start))
        points[0] = start.copy()
        points[-1] = end.copy()
        return points

    def path(self, start, end):
        if self.lineClear(start, end):
            return [np.asarray(start, dtype=np.float64).reshape(3),
                    np.asarray(end, dtype=np.float64).reshape(3)]
        return self.search(start, end)

    def intermediate(self, start, end, distance):
        points = self.path(start, end)
        return self.pointAtDistance(points, start, distance)

    @classmethod
    def pointAtDistance(cls, points, start, distance):
        start = np.asarray(start, dtype=np.float64).reshape(3)
        distance = float(distance)
        if distance <= 0.0 or not points:
            return start.copy()
        travelled = 0.0
        previous = start
        for point in points[1:]:
            point = np.asarray(point, dtype=np.float64).reshape(3)
            segment = float(np.linalg.norm(point - previous))
            if segment < 1e-9:
                continue
            if travelled + segment >= distance:
                ratio = (distance - travelled) / segment
                return previous + ratio * (point - previous)
            travelled += segment
            previous = point
        return np.asarray(points[-1], dtype=np.float64).reshape(3).copy()


FrontierPathCost = FrontierPathCost3D