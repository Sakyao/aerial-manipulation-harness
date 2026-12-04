"""Grid A* path search over a Euclidean signed distance field.

Ported from Fast-Planner's ``path_searching/src/astar.cpp`` (``Astar``) to Python and
retargeted at the nvblox ESDF wrapper. The search expands a 27-neighbourhood of voxels,
rejects voxels whose ESDF distance is below ``margin`` (treated as collision) and returns a
world-frame waypoint path suitable for building a reference.

The search is deliberately simple: it is used as a *global hint* that keeps the MPC out of
local minima, not as a full kinodynamic planner.

Performance note: the ESDF lives on the GPU, so querying one voxel at a time would cost a
GPU round-trip per expansion. Instead the ESDF is sampled once into a local dense voxel grid
spanning the start..goal box (plus padding), and the search runs on that array. This mirrors
Fast-Planner operating on a discretized map and keeps the search off the GPU.
"""

import heapq

import numpy as np


class AstarConfig:
    resolution = 0.10
    margin = 0.30
    lambdaHeu = 1.0
    maxIterations = 400000
    # Search is confined to a box spanning start..goal plus this padding (meters) on each side.
    boundPadding = 3.0
    # Samples per batched ESDF query when pre-fetching the local grid.
    fetchChunk = 200000
    # Cap on the number of voxels in the pre-fetched grid; the resolution is coarsened on the
    # fly if the box would exceed this (keeps the per-replan GPU query bounded).
    maxGridPoints = 900000
    # Optional override for sensor-unobserved cells. None preserves the legacy "unknown is
    # free" semantics; a value at/below margin makes the search stay inside observed free
    # space (the safe choice for warehouse transit).
    unknownDistance = 10.0
    unobservedValue = None


class AstarNode:
    free = 0
    open = 1
    closed = 2

    def __init__(self, index, position):
        self.index = index
        self.position = position
        self.gScore = float("inf")
        self.fScore = float("inf")
        self.parent = None
        self.state = AstarNode.free


class GridAstar:
    def __init__(self, esdfMap, cfg=None):
        self.esdf = esdfMap
        self.cfg = cfg if cfg is not None else AstarConfig()
        self.res = self.cfg.resolution
        self.offsets = self.buildOffsets()
        self.reset()

    def buildOffsets(self):
        offsets = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    offsets.append((dx, dy, dz, float(np.linalg.norm((dx, dy, dz)))))
        return offsets

    def reset(self):
        self.openHeap = []
        self.nodes = {}
        self.visited = []
        self.path = []
        self.counter = 0
        self.grid = None
        self.gridMin = None
        self.gridShape = None
        self.res = self.cfg.resolution

    def toIndex(self, position):
        res = self.res
        return (
            int(np.floor(np.round(position[0] / res, 6))),
            int(np.floor(np.round(position[1] / res, 6))),
            int(np.floor(np.round(position[2] / res, 6))),
        )

    def indexToPosition(self, index):
        return np.array(index, dtype=np.float64) * self.res

    def buildLocalGrid(self, start, end):
        # Sample the ESDF into a dense local voxel grid covering the start..goal box. Distances
        # outside the sampled box are treated as free (they are never reached: the search is
        # bounded to this box).
        pad = float(self.cfg.boundPadding)
        lo = np.minimum(start, end) - pad
        hi = np.maximum(start, end) + pad
        res = self.cfg.resolution
        # Coarsen the resolution if the box would produce too many voxels (the A* then works on
        # the coarser lattice; indices/positions stay consistent because everything derives from
        # self.res used below).
        span = hi - lo
        while True:
            counts = np.floor(span / res).astype(np.int64) + 6
            if int(counts[0] * counts[1] * counts[2]) <= self.cfg.maxGridPoints or res >= 1.0:
                break
            res *= 1.5
        self.res = res
        self.gridMin = np.floor(lo / res).astype(np.int64)
        maxIdx = np.ceil(hi / res).astype(np.int64)
        shape = (maxIdx - self.gridMin + 1).astype(np.int64)
        self.gridShape = tuple(int(s) for s in shape)
        nx, ny, nz = self.gridShape

        xs = (self.gridMin[0] + np.arange(nx)) * res
        ys = (self.gridMin[1] + np.arange(ny)) * res
        zs = (self.gridMin[2] + np.arange(nz)) * res
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        points = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

        distances = np.empty(points.shape[0], dtype=np.float32)
        chunk = self.cfg.fetchChunk
        queryDistance = getattr(self.esdf, "queryDistance", None)
        for startIdx in range(0, points.shape[0], chunk):
            block = points[startIdx:startIdx + chunk]
            if queryDistance is not None:
                try:
                    d = queryDistance(block)
                except (AttributeError, TypeError):
                    d, _ = self.esdf.queryEsdf(block)
            else:
                d, _ = self.esdf.queryEsdf(block)
            distances[startIdx:startIdx + chunk] = d
        self.grid = distances.reshape(self.gridShape)
        if self.cfg.unobservedValue is not None:
            unknown = self.grid >= float(self.cfg.unknownDistance) * 0.99
            self.grid[unknown] = float(self.cfg.unobservedValue)
        return self.grid

    def gridIndex(self, index):
        return (
            index[0] - self.gridMin[0],
            index[1] - self.gridMin[1],
            index[2] - self.gridMin[2],
        )

    def inGrid(self, index):
        if self.grid is None:
            return False
        gi = self.gridIndex(index)
        return 0 <= gi[0] < self.gridShape[0] and 0 <= gi[1] < self.gridShape[1] and 0 <= gi[2] < self.gridShape[2]

    def distanceAtIndex(self, index):
        if not self.inGrid(index):
            return np.inf
        gi = self.gridIndex(index)
        return float(self.grid[gi[0], gi[1], gi[2]])

    def distanceAt(self, position):
        return self.distanceAtIndex(self.toIndex(position))

    def isFree(self, position, margin=None):
        limit = self.cfg.margin if margin is None else margin
        return self.distanceAt(position) > limit

    def heuristic(self, a, b):
        return self.cfg.lambdaHeu * float(np.linalg.norm(b - a))

    def nodeFor(self, index, position):
        node = self.nodes.get(index)
        if node is None:
            node = AstarNode(index, position)
            self.nodes[index] = node
        return node

    def search(self, start, end, margin=None):
        self.reset()
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        self.buildLocalGrid(start, end)

        startNode = self.nodeFor(self.toIndex(start), start)
        startNode.gScore = 0.0
        startNode.fScore = self.heuristic(start, end)
        startNode.state = AstarNode.open
        heapq.heappush(self.openHeap, (startNode.fScore, self.counter, startNode))
        self.counter += 1

        endIndex = self.toIndex(end)
        limit = self.cfg.margin if margin is None else margin
        iterations = 0
        while self.openHeap and iterations < self.cfg.maxIterations:
            iterations += 1
            _, _, current = heapq.heappop(self.openHeap)
            if current.state == AstarNode.closed:
                continue
            current.state = AstarNode.closed
            self.visited.append(current.position)

            if self.reached(current.index, endIndex):
                return self.retrieve(current, end)

            for dx, dy, dz, stepNorm in self.offsets:
                proIndex = (current.index[0] + dx, current.index[1] + dy, current.index[2] + dz)
                if not self.inGrid(proIndex):
                    continue
                node = self.nodes.get(proIndex)
                if node is not None and node.state == AstarNode.closed:
                    continue
                if self.distanceAtIndex(proIndex) <= limit:
                    continue
                proPos = self.indexToPosition(proIndex)
                tentative = current.gScore + self.res * stepNorm
                node = self.nodeFor(proIndex, proPos)
                if tentative < node.gScore:
                    node.position = proPos
                    node.gScore = tentative
                    node.fScore = tentative + self.heuristic(proPos, end)
                    node.parent = current
                    node.state = AstarNode.open
                    heapq.heappush(self.openHeap, (node.fScore, self.counter, node))
                    self.counter += 1
        return []

    def reached(self, index, endIndex):
        return abs(index[0] - endIndex[0]) <= 1 and abs(index[1] - endIndex[1]) <= 1 and abs(index[2] - endIndex[2]) <= 1

    def retrieve(self, node, end):
        path = []
        cursor = node
        while cursor is not None:
            path.append(np.asarray(cursor.position, dtype=np.float64))
            cursor = cursor.parent
        path.reverse()
        if len(path) > 0:
            path[-1] = np.asarray(end, dtype=np.float64)
        self.path = path
        return path

    def simplify(self, path, maxPoints=None):
        # Greedy line-of-sight shortcut, mirroring Fast-Planner's shortcut pass.
        if len(path) <= 2:
            return path
        simplified = [path[0]]
        anchor = 0
        for i in range(2, len(path)):
            if not self.lineFree(path[anchor], path[i]):
                simplified.append(path[i - 1])
                anchor = i - 1
        simplified.append(path[-1])
        if maxPoints is not None and len(simplified) > maxPoints:
            idx = np.linspace(0, len(simplified) - 1, maxPoints)
            simplified = [simplified[int(round(j))] for j in idx]
        return simplified

    def lineFree(self, a, b):
        length = float(np.linalg.norm(b - a))
        steps = max(2, int(np.ceil(length / (0.5 * self.res))))
        for s in np.linspace(0.0, 1.0, steps):
            if not self.isFree(a + s * (b - a)):
                return False
        return True