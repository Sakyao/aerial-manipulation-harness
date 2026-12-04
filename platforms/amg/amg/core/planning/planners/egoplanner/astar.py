"""Local occupancy A* used by the EGO-Planner front end.

The search runs on the shared LocalEsdfGrid: a voxel is blocked when its ESDF distance is
at or below `inflation`. This mirrors EGO's getInflateOccupancy semantics on the nvblox
distance field, including "unknown is free" (the grid stores unobservedValue there).
The inner loop is array based (precomputed blocked mask, gScore/parent arrays, integer
heap entries) because a Python object-per-node search is ~10x too slow for the replan
budget. When Numba is available the same loop is compiled by `planners/kernels.py`.
"""

import heapq
import math
import time

import numpy as np

try:
    from amg.core.planning.planners.kernels import NUMBA_AVAILABLE, astarSearch
except Exception:
    NUMBA_AVAILABLE = False
    astarSearch = None


class EgoAstar:
    def __init__(self, cfg, grid):
        self.cfg = cfg
        self.grid = grid
        self.offsets = self.buildOffsets()
        self.offsetArray = np.asarray([(dx, dy, dz) for dx, dy, dz, _ in self.offsets],
                                      dtype=np.int8)
        self.stepNorms = np.asarray([stepNorm for _, _, _, stepNorm in self.offsets],
                                    dtype=np.float64)
        self.visited = []
        self.path = []
        self.iterations = 0
        self.searchInflation = None
        self.useNumba = bool(getattr(cfg, "enableNumba", True)) and NUMBA_AVAILABLE \
            and astarSearch is not None
        self.bufferShape = None
        self.gScoreBuffer = None
        self.parentBuffer = None
        self.closedBuffer = None
        self.blockedBuffer = None
        self.visitedBuffer = np.empty((50000, 3), dtype=np.int32)
        self.warmUpNumba()

    def buildOffsets(self):
        offsets = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    offsets.append((dx, dy, dz, math.sqrt(dx * dx + dy * dy + dz * dz)))
        return offsets

    def warmUpNumba(self):
        if not self.useNumba:
            return
        try:
            blocked = np.zeros((3, 3, 3), dtype=bool)
            low = np.zeros(3, dtype=np.int64)
            start = np.array([0, 0, 0], dtype=np.int64)
            goal = np.array([2, 2, 2], dtype=np.int64)
            astarSearch(blocked, self.offsetArray, self.stepNorms, low, 1.0, start, goal,
                        1.0, 1.0, self.visitedBuffer)
            # Exercise the timeout objmode block as well; otherwise its first real hit
            # would compile inside a perception tick (~30-50 ms).
            blocked = np.zeros((40, 40, 20), dtype=bool)
            blocked[1, :, :] = True
            goal = np.array([20, 0, 0], dtype=np.int64)
            astarSearch(blocked, self.offsetArray, self.stepNorms, low, 1.0, start, goal,
                        1.0, 0.0, self.visitedBuffer)
        except Exception:
            self.useNumba = False

    def ensureBuffers(self, shape):
        if self.bufferShape == shape:
            return
        self.bufferShape = shape
        self.gScoreBuffer = np.empty(shape, dtype=np.float32)
        self.parentBuffer = np.empty(shape, dtype=np.int64)
        self.closedBuffer = np.empty(shape, dtype=bool)
        self.blockedBuffer = np.empty(shape, dtype=bool)

    def posToIndex(self, position):
        return np.floor(np.asarray(position, dtype=np.float64).reshape(3) / self.grid.res).astype(np.int64)

    def occupied(self, index):
        if self.cfg.floorGuardZ is not None and float(index[2]) * self.grid.res < float(self.cfg.floorGuardZ):
            return True
        local = index - self.grid.gridMin
        if not self.inGridIndex(local):
            return True
        limit = self.cfg.inflation if self.searchInflation is None else self.searchInflation
        return bool(self.grid.grid[local[0], local[1], local[2]] <= limit)

    def inGridIndex(self, local):
        shape = self.grid.gridShape
        return bool(0 <= local[0] < shape[0] and 0 <= local[1] < shape[1] and 0 <= local[2] < shape[2])

    def search(self, start, goal, inflation=None):
        self.visited = []
        self.path = []
        self.iterations = 0
        self.searchInflation = inflation
        start = np.asarray(start, dtype=np.float64).reshape(3)
        goal = np.asarray(goal, dtype=np.float64).reshape(3)
        shape = self.grid.gridShape
        nxDim, nyDim, nzDim = shape
        low = self.grid.gridMin
        startIdx = self.posToIndex(start)
        goalIdx = self.posToIndex(goal)
        if not self.inGridIndex(startIdx - low) or not self.inGridIndex(goalIdx - low):
            return None

        limit = self.cfg.inflation if inflation is None else float(inflation)
        self.ensureBuffers(shape)
        blocked = self.blockedBuffer
        np.less_equal(self.grid.grid, limit, out=blocked)
        if self.cfg.floorGuardZ is not None:
            zWorld = (np.arange(nzDim) + low[2]) * self.grid.res
            blocked[:, :, zWorld < float(self.cfg.floorGuardZ)] = True
        res = float(self.grid.res)
        tie = res * float(self.cfg.tieBreaker)
        if self.useNumba:
            try:
                path, expansions, visitedCount = astarSearch(
                    blocked, self.offsetArray, self.stepNorms, low.astype(np.int64), res,
                    startIdx.astype(np.int64), goalIdx.astype(np.int64), tie,
                    float(self.cfg.maxSearchTime), self.visitedBuffer)
                self.iterations = int(expansions)
                if visitedCount > 0:
                    local = self.visitedBuffer[:visitedCount].astype(np.float64)
                    self.visited = (local + low) * res
                else:
                    self.visited = np.empty((0, 3), dtype=np.float64)
                if path.shape[0] == 0:
                    self.path = []
                    return None
                path[0] = start
                path[-1] = goal
                self.path = path
                return path
            except Exception:
                self.useNumba = False
        gScore = self.gScoreBuffer
        parent = self.parentBuffer
        closed = self.closedBuffer
        gScore.fill(np.inf)
        parent.fill(-1)
        closed.fill(False)

        sx, sy, sz = int(startIdx[0] - low[0]), int(startIdx[1] - low[1]), int(startIdx[2] - low[2])
        gx, gy, gz = int(goalIdx[0] - low[0]), int(goalIdx[1] - low[1]), int(goalIdx[2] - low[2])
        gScore[sx, sy, sz] = 0.0
        heap = [(self.heuristic(sx, sy, sz, gx, gy, gz, tie), 0, sx, sy, sz)]
        counter = 1
        offsets = self.offsets
        nyz = nyDim * nzDim
        tStart = time.perf_counter()
        expansions = 0

        while heap:
            fScore, _, x, y, z = heapq.heappop(heap)
            if closed[x, y, z]:
                continue
            closed[x, y, z] = True
            expansions += 1
            self.visited.append(((x + low[0]) * res, (y + low[1]) * res, (z + low[2]) * res))
            if x == gx and y == gy and z == gz:
                self.iterations = expansions
                self.path = self.reconstruct(parent, (sx, sy, sz), (gx, gy, gz), start, goal, low, res)
                return self.path
            if expansions % 64 == 0 and time.perf_counter() - tStart > self.cfg.maxSearchTime:
                self.iterations = expansions
                return None

            gCurrent = float(gScore[x, y, z])
            for dx, dy, dz, stepNorm in offsets:
                px = x + dx
                py = y + dy
                pz = z + dz
                if px < 0 or px >= nxDim or py < 0 or py >= nyDim or pz < 0 or pz >= nzDim:
                    continue
                if blocked[px, py, pz] or closed[px, py, pz]:
                    continue
                tentative = gCurrent + res * stepNorm
                if tentative >= gScore[px, py, pz]:
                    continue
                gScore[px, py, pz] = tentative
                parent[px, py, pz] = (x * nyz + y * nzDim + z)
                heappush = heapq.heappush
                heappush(heap, (tentative + self.heuristic(px, py, pz, gx, gy, gz, tie),
                                counter, px, py, pz))
                counter += 1
        self.iterations = expansions
        return None

    def heuristic(self, x, y, z, gx, gy, gz, scale):
        # 3D octile distance (EGO AStar::getDiagHeu).
        dx = x - gx
        if dx < 0:
            dx = -dx
        dy = y - gy
        if dy < 0:
            dy = -dy
        dz = z - gz
        if dz < 0:
            dz = -dz
        diag = dx if dx < dy else dy
        if dz < diag:
            diag = dz
        dx -= diag
        dy -= diag
        dz -= diag
        if dx == 0:
            h = math.sqrt(3.0) * diag + math.sqrt(2.0) * (dy if dy < dz else dz) + abs(dy - dz)
        elif dy == 0:
            h = math.sqrt(3.0) * diag + math.sqrt(2.0) * (dx if dx < dz else dz) + abs(dx - dz)
        else:
            h = math.sqrt(3.0) * diag + math.sqrt(2.0) * (dx if dx < dy else dy) + abs(dx - dy)
        return h * scale

    def reconstruct(self, parent, startLocal, goalLocal, start, goal, low, res):
        path = []
        x, y, z = goalLocal
        nyz = self.grid.gridShape[1] * self.grid.gridShape[2]
        nzDim = self.grid.gridShape[2]
        while True:
            path.append(((x + low[0]) * res, (y + low[1]) * res, (z + low[2]) * res))
            if x == startLocal[0] and y == startLocal[1] and z == startLocal[2]:
                break
            packed = int(parent[x, y, z])
            if packed < 0:
                break
            x = packed // nyz
            y = (packed // nzDim) % self.grid.gridShape[1]
            z = packed % nzDim
        path.reverse()
        points = np.asarray(path, dtype=np.float64)
        if len(points) > 0:
            points[0] = start
            points[-1] = goal
        return points