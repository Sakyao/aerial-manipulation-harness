"""Local CPU copy of the nvblox ESDF, shared by every planner front end."""

import os

import numpy as np

try:
    from amg.core.planning.planners.kernels import (
        NUMBA_AVAILABLE,
        trilinearDistanceAndGradient,
        trilinearDistances,
    )
except Exception:
    NUMBA_AVAILABLE = False
    trilinearDistances = None
    trilinearDistanceAndGradient = None


class LocalEsdfGrid:
    def __init__(self, unknownDistance=10.0, unobservedValue=0.0):
        self.grid = None
        self.res = 0.15
        self.gridMin = None
        self.gridShape = None
        self.unknownDistance = float(unknownDistance)
        # Value substituted for sensor-unobserved cells (nvblox returns `unknownDistance`
        # for them). Conservative by default: a reference planned along the boundary of
        # the unobserved space skims the back side of every obstacle, which the front
        # camera keeps revealing mid-flight (observed in the warehouse: a stable 0.11 m
        # skim and a permanent safety-trigger/slowdown loop). Keeping the reference inside
        # the observed free space makes the front camera extend the map ahead of the
        # vehicle instead.
        self.unobservedValue = float(unobservedValue)
        self.useNumba = (NUMBA_AVAILABLE and trilinearDistances is not None
                         and trilinearDistanceAndGradient is not None
                         and os.environ.get("AMG_EGO_NUMBA", "1") != "0")
        self.warmUpTrilinear()

    def warmUpTrilinear(self):
        if not self.useNumba:
            return
        try:
            dummyGrid = np.zeros((2, 2, 2), dtype=np.float32)
            dummyMin = np.zeros(3, dtype=np.int64)
            dummyPoints = np.zeros((64, 3), dtype=np.float64)
            trilinearDistances(dummyGrid, dummyMin, 1.0, dummyPoints, 10.0)
            trilinearDistanceAndGradient(dummyGrid, dummyMin, 1.0, dummyPoints, 10.0)
        except Exception:
            self.useNumba = False

    def build(self, esdf, lo, hi, resolution, maxPoints, fetchChunk, inflation=0.0,
              topGuardMargin=None, floorGuardZ=None):
        # Sample the ESDF into a dense CPU voxel array. Outside the sampled box queries
        # return unknownDistance (large = free, the optimistic semantics of the previous
        # grid A*). The resolution is coarsened until the box fits the point budget.
        # `inflation` passes a query radius through to nvblox (the query point becomes a
        # sphere): this widens thin/small obstacle features (box corners, strut ends) so
        # the coarsened grid cannot silently interpolate them away -- otherwise the
        # planner skims what it believes is 1 m of clearance while the true ESDF has a
        # 0.1 m spike there.
        lo = np.asarray(lo, dtype=np.float64).reshape(3)
        hi = np.asarray(hi, dtype=np.float64).reshape(3)
        res = float(resolution)
        span = hi - lo
        while True:
            counts = np.floor(span / res).astype(np.int64) + 2
            if int(counts[0] * counts[1] * counts[2]) <= maxPoints or res >= 1.0:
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
        chunk = int(fetchChunk)
        for startIdx in range(0, points.shape[0], chunk):
            block = points[startIdx:startIdx + chunk]
            d, _ = self.queryBlock(esdf, block, inflation)
            distances[startIdx:startIdx + chunk] = d
        unobserved = distances >= self.unknownDistance * 0.99
        distances[unobserved] = self.unobservedValue
        self.grid = distances.reshape(self.gridShape)
        if topGuardMargin is not None:
            self.applyTopGuard(float(topGuardMargin), unobserved.reshape(self.gridShape))
        if floorGuardZ is not None:
            zWorld = (self.gridMin[2] + np.arange(self.gridShape[2])) * self.res
            self.grid[:, :, zWorld < float(floorGuardZ)] = 0.0
        return self.grid

    def applyTopGuard(self, margin, unobserved):
        # Block unobserved cells above the topmost observed structure cell of every (x, y)
        # column: the search may only cross over a structure whose top was seen to be clear
        # (observed free above it). Columns with only the floor (no structure above
        # `floorGuardZ`) are left untouched so ordinary low flight stays unconstrained.
        floorGuardZ = 0.5
        zWorld = (self.gridMin[2] + np.arange(self.gridShape[2])) * self.res
        structure = (self.grid < margin) & (zWorld > floorGuardZ)[None, None, :]
        hasStructure = structure.any(axis=2)
        if not hasStructure.any():
            return
        topIdx = self.gridShape[2] - 1 - np.argmax(structure[:, :, ::-1], axis=2)
        zIdx = np.arange(self.gridShape[2])[None, None, :]
        above = (zIdx > topIdx[:, :, None]) & hasStructure[:, :, None]
        self.grid[above & unobserved] = 0.0

    @staticmethod
    def queryBlock(esdf, points, inflation):
        # Query with the inflating radius when the backend supports it (nvblox does; the
        # analytic test stubs may not). Grid pre-fetching only needs distances, so use the
        # distance-only nvblox query and avoid computing/transferring three gradients per
        # point.
        queryDistance = getattr(esdf, "queryDistance", None)
        if queryDistance is not None:
            try:
                distances = queryDistance(points, radius=inflation)
                return distances, None
            except (AttributeError, TypeError):
                pass
        if inflation > 0.0:
            try:
                return esdf.queryEsdf(points, radius=inflation)
            except TypeError:
                pass
        return esdf.queryEsdf(points)

    def trilinearIndices(self, points):
        # Continuous voxel coordinates plus the 8-corner indices / weights of every point.
        g = points / self.res - self.gridMin
        i0 = np.floor(g).astype(np.int64)
        f = g - i0
        return i0, f

    def inBounds(self, i0):
        nx, ny, nz = self.gridShape
        return ((i0[:, 0] >= 0) & (i0[:, 0] < nx - 1) &
                (i0[:, 1] >= 0) & (i0[:, 1] < ny - 1) &
                (i0[:, 2] >= 0) & (i0[:, 2] < nz - 1))

    def distances(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        count = points.shape[0]
        out = np.full(count, self.unknownDistance, dtype=np.float64)
        if self.grid is None or count == 0:
            return out
        if count >= 64 and self.useNumba:
            try:
                return trilinearDistances(self.grid, self.gridMin.astype(np.int64),
                                          float(self.res), points,
                                          float(self.unknownDistance))
            except Exception:
                self.useNumba = False
        i0, f = self.trilinearIndices(points)
        sel = np.nonzero(self.inBounds(i0))[0]
        if sel.size == 0:
            return out
        ii = i0[sel]
        ff = f[sel]
        x0 = ii[:, 0]
        y0 = ii[:, 1]
        z0 = ii[:, 2]
        fx = ff[:, 0]
        fy = ff[:, 1]
        fz = ff[:, 2]
        grid = self.grid
        mfx = 1.0 - fx
        mfy = 1.0 - fy
        mfz = 1.0 - fz
        c00 = grid[x0, y0, z0] * mfx + grid[x0 + 1, y0, z0] * fx
        c10 = grid[x0, y0 + 1, z0] * mfx + grid[x0 + 1, y0 + 1, z0] * fx
        c01 = grid[x0, y0, z0 + 1] * mfx + grid[x0 + 1, y0, z0 + 1] * fx
        c11 = grid[x0, y0 + 1, z0 + 1] * mfx + grid[x0 + 1, y0 + 1, z0 + 1] * fx
        c0 = c00 * mfy + c10 * fy
        c1 = c01 * mfy + c11 * fy
        out[sel] = c0 * mfz + c1 * fz
        return out

    def distanceAndGradient(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        count = points.shape[0]
        dist = np.full(count, self.unknownDistance, dtype=np.float64)
        grad = np.zeros((count, 3), dtype=np.float64)
        if self.grid is None or count == 0:
            return dist, grad
        if count >= 16 and self.useNumba:
            try:
                return trilinearDistanceAndGradient(
                    self.grid, self.gridMin.astype(np.int64), float(self.res), points,
                    float(self.unknownDistance))
            except Exception:
                self.useNumba = False
        i0, f = self.trilinearIndices(points)
        sel = np.nonzero(self.inBounds(i0))[0]
        if sel.size == 0:
            return dist, grad
        ii = i0[sel]
        ff = f[sel]
        x0 = ii[:, 0]
        y0 = ii[:, 1]
        z0 = ii[:, 2]
        fx = ff[:, 0]
        fy = ff[:, 1]
        fz = ff[:, 2]
        grid = self.grid
        mfx = 1.0 - fx
        mfy = 1.0 - fy
        mfz = 1.0 - fz
        c000 = grid[x0, y0, z0]
        c100 = grid[x0 + 1, y0, z0]
        c010 = grid[x0, y0 + 1, z0]
        c110 = grid[x0 + 1, y0 + 1, z0]
        c001 = grid[x0, y0, z0 + 1]
        c101 = grid[x0 + 1, y0, z0 + 1]
        c011 = grid[x0, y0 + 1, z0 + 1]
        c111 = grid[x0 + 1, y0 + 1, z0 + 1]
        c00 = c000 * mfx + c100 * fx
        c10 = c010 * mfx + c110 * fx
        c01 = c001 * mfx + c101 * fx
        c11 = c011 * mfx + c111 * fx
        c0 = c00 * mfy + c10 * fy
        c1 = c01 * mfy + c11 * fy
        dist[sel] = c0 * mfz + c1 * fz
        dxa = (c100 - c000) * mfy * mfz + (c110 - c010) * fy * mfz \
            + (c101 - c001) * mfy * fz + (c111 - c011) * fy * fz
        dya = (c010 - c000) * mfx * mfz + (c110 - c100) * fx * mfz \
            + (c011 - c001) * mfx * fz + (c111 - c101) * fx * fz
        dza = (c001 - c000) * mfx * mfy + (c101 - c100) * fx * mfy \
            + (c011 - c010) * mfx * fy + (c111 - c110) * fx * fy
        grad[sel, 0] = dxa / self.res
        grad[sel, 1] = dya / self.res
        grad[sel, 2] = dza / self.res
        return dist, grad

    def posToIndex(self, position):
        return np.floor(np.asarray(position, dtype=np.float64).reshape(3) / self.res).astype(np.int64)