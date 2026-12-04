"""Compiled hot-loop kernels for the local planners.

The Python planners spend most of their time in the A* neighbour loop and in the
trilinear ESDF lookup. Numba is optional: when it is unavailable the planners fall
back to the NumPy/Python implementations in `astar.py` and `gridmap.py`.
"""

import heapq
import math
import time

import numpy as np

try:
    from numba import njit, objmode

    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False


if NUMBA_AVAILABLE:
    @njit(cache=True, inline="always")
    def diagonalHeuristic(x, y, z, gx, gy, gz, scale):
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

    @njit(cache=True)
    def trilinearDistances(grid, gridMin, res, points, unknownDistance):
        nx, ny, nz = grid.shape
        count = points.shape[0]
        out = np.full(count, unknownDistance, dtype=np.float64)
        for k in range(count):
            gx = points[k, 0] / res - gridMin[0]
            gy = points[k, 1] / res - gridMin[1]
            gz = points[k, 2] / res - gridMin[2]
            x0 = int(math.floor(gx))
            y0 = int(math.floor(gy))
            z0 = int(math.floor(gz))
            if x0 < 0 or x0 >= nx - 1 or y0 < 0 or y0 >= ny - 1 or z0 < 0 or z0 >= nz - 1:
                continue
            fx = gx - x0
            fy = gy - y0
            fz = gz - z0
            mfx = 1.0 - fx
            mfy = 1.0 - fy
            mfz = 1.0 - fz
            c00 = grid[x0, y0, z0] * mfx + grid[x0 + 1, y0, z0] * fx
            c10 = grid[x0, y0 + 1, z0] * mfx + grid[x0 + 1, y0 + 1, z0] * fx
            c01 = grid[x0, y0, z0 + 1] * mfx + grid[x0 + 1, y0, z0 + 1] * fx
            c11 = grid[x0, y0 + 1, z0 + 1] * mfx + grid[x0 + 1, y0 + 1, z0 + 1] * fx
            c0 = c00 * mfy + c10 * fy
            c1 = c01 * mfy + c11 * fy
            out[k] = c0 * mfz + c1 * fz
        return out

    @njit(cache=True)
    def trilinearDistanceAndGradient(grid, gridMin, res, points, unknownDistance):
        nx, ny, nz = grid.shape
        count = points.shape[0]
        dist = np.full(count, unknownDistance, dtype=np.float64)
        grad = np.zeros((count, 3), dtype=np.float64)
        for k in range(count):
            gx = points[k, 0] / res - gridMin[0]
            gy = points[k, 1] / res - gridMin[1]
            gz = points[k, 2] / res - gridMin[2]
            x0 = int(math.floor(gx))
            y0 = int(math.floor(gy))
            z0 = int(math.floor(gz))
            if x0 < 0 or x0 >= nx - 1 or y0 < 0 or y0 >= ny - 1 or z0 < 0 or z0 >= nz - 1:
                continue
            fx = gx - x0
            fy = gy - y0
            fz = gz - z0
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
            dist[k] = c0 * mfz + c1 * fz
            dxa = (c100 - c000) * mfy * mfz + (c110 - c010) * fy * mfz \
                + (c101 - c001) * mfy * fz + (c111 - c011) * fy * fz
            dya = (c010 - c000) * mfx * mfz + (c110 - c100) * fx * mfz \
                + (c011 - c001) * mfx * fz + (c111 - c101) * fx * fz
            dza = (c001 - c000) * mfx * mfy + (c101 - c100) * fx * mfy \
                + (c011 - c010) * mfx * fy + (c111 - c110) * fx * fy
            grad[k, 0] = dxa / res
            grad[k, 1] = dya / res
            grad[k, 2] = dza / res
        return dist, grad

    @njit(cache=True, inline="always")
    def cubeRoot(x):
        return np.cbrt(x)

    @njit(cache=True)
    def kinoCubicRoots(a, b, c, d, roots):
        a2 = b / a
        a1 = c / a
        a0 = d / a
        q = (3.0 * a1 - a2 * a2) / 9.0
        r = (9.0 * a1 * a2 - 27.0 * a0 - 2.0 * a2 * a2 * a2) / 54.0
        disc = q * q * q + r * r
        if disc > 0.0:
            s = cubeRoot(r + math.sqrt(disc))
            t = cubeRoot(r - math.sqrt(disc))
            roots[0] = -a2 / 3.0 + s + t
            return 1
        if disc == 0.0:
            s = cubeRoot(r)
            roots[0] = -a2 / 3.0 + s + s
            roots[1] = -a2 / 3.0 - s
            return 2
        theta = math.acos(r / math.sqrt(-q * q * q))
        roots[0] = 2.0 * math.sqrt(-q) * math.cos(theta / 3.0) - a2 / 3.0
        roots[1] = (2.0 * math.sqrt(-q) * math.cos((theta + 2.0 * math.pi) / 3.0)
                    - a2 / 3.0)
        roots[2] = (2.0 * math.sqrt(-q) * math.cos((theta + 4.0 * math.pi) / 3.0)
                    - a2 / 3.0)
        return 3

    @njit(cache=True)
    def kinoQuarticRoots(a, b, c, d, e, roots):
        a3 = b / a
        a2 = c / a
        a1 = d / a
        a0 = e / a
        ys = np.empty(3, dtype=np.float64)
        nY = kinoCubicRoots(1.0, -a2, a1 * a3 - 4.0 * a0,
                            4.0 * a2 * a0 - a1 * a1 - a3 * a3 * a0, ys)
        if nY == 0:
            return 0
        y1 = ys[0]
        r = a3 * a3 / 4.0 - a2 + y1
        if r < 0.0:
            return 0
        rRoot = math.sqrt(r)
        if rRoot != 0.0:
            discD = 0.75 * a3 * a3 - rRoot * rRoot - 2.0 * a2 \
                + 0.25 * (4.0 * a3 * a2 - 8.0 * a1 - a3 * a3 * a3) / rRoot
            discE = 0.75 * a3 * a3 - rRoot * rRoot - 2.0 * a2 \
                - 0.25 * (4.0 * a3 * a2 - 8.0 * a1 - a3 * a3 * a3) / rRoot
        else:
            valD = y1 * y1 - 4.0 * a0
            sD = math.sqrt(valD) if valD >= 0.0 else float("nan")
            discD = 0.75 * a3 * a3 - 2.0 * a2 + 2.0 * sD
            discE = 0.75 * a3 * a3 - 2.0 * a2 - 2.0 * sD
        dRoot = math.sqrt(discD) if discD >= 0.0 else float("nan")
        eRoot = math.sqrt(discE) if discE >= 0.0 else float("nan")
        count = 0
        if not math.isnan(dRoot):
            roots[count] = -a3 / 4.0 + rRoot / 2.0 + dRoot / 2.0
            roots[count + 1] = -a3 / 4.0 + rRoot / 2.0 - dRoot / 2.0
            count += 2
        if not math.isnan(eRoot):
            roots[count] = -a3 / 4.0 - rRoot / 2.0 + eRoot / 2.0
            roots[count + 1] = -a3 / 4.0 - rRoot / 2.0 - eRoot / 2.0
            count += 2
        return count

    @njit(cache=True)
    def kinoEstimateHeuristic(state, endState, wTime, vMaxHalf, tieBreaker):
        dx = endState[0] - state[0]
        dy = endState[1] - state[1]
        dz = endState[2] - state[2]
        v0x = state[3]
        v0y = state[4]
        v0z = state[5]
        v1x = endState[3]
        v1y = endState[4]
        v1z = endState[5]
        c1 = -36.0 * (dx * dx + dy * dy + dz * dz)
        c2 = 24.0 * ((v0x + v1x) * dx + (v0y + v1y) * dy + (v0z + v1z) * dz)
        c3 = -4.0 * (v0x * v0x + v0y * v0y + v0z * v0z
                     + v0x * v1x + v0y * v1y + v0z * v1z
                     + v1x * v1x + v1y * v1y + v1z * v1z)
        candidates = np.empty(5, dtype=np.float64)
        count = kinoQuarticRoots(wTime, 0.0, c3, c2, c1, candidates)
        ax = dx if dx >= 0.0 else -dx
        ay = dy if dy >= 0.0 else -dy
        az = dz if dz >= 0.0 else -dz
        tBar = max(ax, ay, az) / vMaxHalf
        candidates[count] = tBar
        count += 1
        cost = 1e8
        tD = tBar
        for i in range(count):
            t = candidates[i]
            if t < tBar:
                continue
            c = -c1 / (3.0 * t * t * t) - c2 / (2.0 * t * t) - c3 / t + wTime * t
            if c < cost:
                cost = c
                tD = t
        return (1.0 + tieBreaker) * cost, tD

    @njit(cache=True)
    def kinoHeuristicBatch(states, endState, wTime, vMaxHalf, tieBreaker):
        count = states.shape[0]
        scores = np.empty(count, dtype=np.float64)
        times = np.empty(count, dtype=np.float64)
        for i in range(count):
            score, timeToGoal = kinoEstimateHeuristic(
                states[i], endState, wTime, vMaxHalf, tieBreaker)
            scores[i] = score
            times[i] = timeToGoal
        return scores, times

    @njit(cache=True)
    def astarSearch(blocked, offsets, stepNorms, low, res, startIdx, goalIdx, tie,
                    maxSearchTime, visitedBuffer):
        nx, ny, nz = blocked.shape
        sx = startIdx[0] - low[0]
        sy = startIdx[1] - low[1]
        sz = startIdx[2] - low[2]
        gx = goalIdx[0] - low[0]
        gy = goalIdx[1] - low[1]
        gz = goalIdx[2] - low[2]
        gScore = np.full((nx, ny, nz), np.inf, dtype=np.float32)
        parent = np.full((nx, ny, nz), -1, dtype=np.int64)
        closed = np.zeros((nx, ny, nz), dtype=np.bool_)
        gScore[sx, sy, sz] = 0.0
        heap = [(diagonalHeuristic(sx, sy, sz, gx, gy, gz, tie), 0, sx, sy, sz)]
        counter = 1
        expansions = 0
        visitedCount = 0
        nyz = ny * nz
        capacity = visitedBuffer.shape[0]
        with objmode(tStart="float64"):
            tStart = time.perf_counter()
        while len(heap) > 0:
            entry = heapq.heappop(heap)
            x = entry[2]
            y = entry[3]
            z = entry[4]
            if closed[x, y, z]:
                continue
            closed[x, y, z] = True
            expansions += 1
            if visitedCount < capacity:
                visitedBuffer[visitedCount, 0] = x + low[0]
                visitedBuffer[visitedCount, 1] = y + low[1]
                visitedBuffer[visitedCount, 2] = z + low[2]
                visitedCount += 1
            if x == gx and y == gy and z == gz:
                path = reconstructPath(parent, sx, sy, sz, gx, gy, gz, low, res, nyz, nz)
                return path, expansions, visitedCount
            if expansions % 512 == 0:
                with objmode(now="float64"):
                    now = time.perf_counter()
                if now - tStart > maxSearchTime:
                    empty = np.empty((0, 3), dtype=np.float64)
                    return empty, expansions, visitedCount
            gCurrent = float(gScore[x, y, z])
            for k in range(offsets.shape[0]):
                px = x + offsets[k, 0]
                py = y + offsets[k, 1]
                pz = z + offsets[k, 2]
                if px < 0 or px >= nx or py < 0 or py >= ny or pz < 0 or pz >= nz:
                    continue
                if blocked[px, py, pz] or closed[px, py, pz]:
                    continue
                tentative = gCurrent + res * stepNorms[k]
                if tentative >= gScore[px, py, pz]:
                    continue
                gScore[px, py, pz] = tentative
                parent[px, py, pz] = x * nyz + y * nz + z
                heapq.heappush(heap, (tentative + diagonalHeuristic(px, py, pz, gx, gy, gz, tie),
                                      counter, px, py, pz))
                counter += 1
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, expansions, visitedCount

    @njit(cache=True)
    def smoothnessCostKernel(q, grad):
        cost = 0.0
        for m in range(q.shape[0] - 3):
            for axis in range(3):
                jerk = q[m + 3, axis] - 3.0 * q[m + 2, axis] \
                    + 3.0 * q[m + 1, axis] - q[m, axis]
                cost += jerk * jerk
                temp = 2.0 * jerk
                grad[m, axis] -= temp
                grad[m + 1, axis] += 3.0 * temp
                grad[m + 2, axis] -= 3.0 * temp
                grad[m + 3, axis] += temp
        return cost

    @njit(cache=True)
    def collisionCostKernel(q, base, dirs, valid, clearance):
        cost = 0.0
        grad = np.zeros_like(q)
        for i in range(3, q.shape[0] - 3):
            if not valid[i]:
                continue
            dist = ((q[i, 0] - base[i, 0]) * dirs[i, 0]
                    + (q[i, 1] - base[i, 1]) * dirs[i, 1]
                    + (q[i, 2] - base[i, 2]) * dirs[i, 2])
            err = clearance - dist
            if err <= 0.0:
                continue
            if err < clearance:
                cost += err * err * err
                coef = -3.0 * err * err
            else:
                a = 3.0 * clearance
                b = -3.0 * clearance * clearance
                c = clearance * clearance * clearance
                cost += a * err * err + b * err + c
                coef = -(2.0 * a * err + b)
            grad[i, 0] += coef * dirs[i, 0]
            grad[i, 1] += coef * dirs[i, 1]
            grad[i, 2] += coef * dirs[i, 2]
        return cost, grad

    @njit(cache=True)
    def feasibilityCostKernel(q, ts, maxVel, maxAcc):
        cost = 0.0
        grad = np.zeros_like(q)
        if ts <= 1e-9:
            return cost, grad
        invTs = 1.0 / ts
        for i in range(q.shape[0] - 1):
            for axis in range(3):
                vel = (q[i + 1, axis] - q[i, axis]) * invTs
                excess = vel - maxVel
                if excess > 0.0:
                    cost += excess * excess * invTs * invTs
                    coef = 2.0 * excess * invTs * invTs * invTs
                    grad[i, axis] -= coef
                    grad[i + 1, axis] += coef
                deficit = -vel - maxVel
                if deficit > 0.0:
                    cost += deficit * deficit * invTs * invTs
                    coef = -2.0 * deficit * invTs * invTs * invTs
                    grad[i, axis] -= coef
                    grad[i + 1, axis] += coef
        invTs2 = invTs * invTs
        for i in range(q.shape[0] - 2):
            for axis in range(3):
                acc = (q[i + 2, axis] - 2.0 * q[i + 1, axis] + q[i, axis]) * invTs2
                excess = acc - maxAcc
                if excess > 0.0:
                    cost += excess * excess
                    coef = 2.0 * excess * invTs2
                    grad[i, axis] += coef
                    grad[i + 1, axis] -= 2.0 * coef
                    grad[i + 2, axis] += coef
                deficit = -acc - maxAcc
                if deficit > 0.0:
                    cost += deficit * deficit
                    coef = -2.0 * deficit * invTs2
                    grad[i, axis] += coef
                    grad[i + 1, axis] -= 2.0 * coef
                    grad[i + 2, axis] += coef
        return cost, grad

    @njit(cache=True)
    def terminalCostKernel(q, target):
        grad = np.zeros_like(q)
        cost = 0.0
        for axis in range(3):
            qEnd = (q[-3, axis] + 4.0 * q[-2, axis] + q[-1, axis]) / 6.0
            err = qEnd - target[axis]
            cost += err * err
            grad[-3, axis] += 2.0 * err / 6.0
            grad[-2, axis] += 8.0 * err / 6.0
            grad[-1, axis] += 2.0 * err / 6.0
        return cost, grad

    @njit(cache=True)
    def egoCostKernel(q, ts, target, base, dirs, valid, lambdaSmooth, collisionWeight,
                      lambdaFeasibility, terminalWeight, clearance, maxVel, maxAcc):
        smoothGrad = np.zeros_like(q)
        smoothCost = smoothnessCostKernel(q, smoothGrad)
        collCost, collGrad = collisionCostKernel(q, base, dirs, valid, clearance)
        feasCost, feasGrad = feasibilityCostKernel(q, ts, maxVel, maxAcc)
        termCost, termGrad = terminalCostKernel(q, target)
        cost = (lambdaSmooth * smoothCost + collisionWeight * collCost
                + lambdaFeasibility * feasCost + terminalWeight * termCost)
        grad = (lambdaSmooth * smoothGrad + collisionWeight * collGrad
                + lambdaFeasibility * feasGrad + terminalWeight * termGrad)
        return cost, grad

    @njit(cache=True)
    def smoothFeasCostKernel(q, ts, maxVel, maxAcc, lambdaSmooth, lambdaFeasibility):
        smoothGrad = np.zeros_like(q)
        smoothCost = smoothnessCostKernel(q, smoothGrad)
        feasCost, feasGrad = feasibilityCostKernel(q, ts, maxVel, maxAcc)
        cost = lambdaSmooth * smoothCost + lambdaFeasibility * feasCost
        grad = lambdaSmooth * smoothGrad + lambdaFeasibility * feasGrad
        return cost, grad

    @njit(cache=True, inline="always")
    def reconstructPath(parent, sx, sy, sz, gx, gy, gz, low, res, nyz, nz):
        capacity = 10000
        path = np.empty((capacity, 3), dtype=np.float64)
        x = gx
        y = gy
        z = gz
        count = 0
        while True:
            if count >= capacity:
                return np.empty((0, 3), dtype=np.float64)
            path[count, 0] = (x + low[0]) * res
            path[count, 1] = (y + low[1]) * res
            path[count, 2] = (z + low[2]) * res
            count += 1
            if x == sx and y == sy and z == sz:
                break
            packed = parent[x, y, z]
            if packed < 0:
                return np.empty((0, 3), dtype=np.float64)
            x = int(packed // nyz)
            y = int((packed // nz) % (parent.shape[1]))
            z = int(packed % nz)
        for i in range(count // 2):
            j = count - 1 - i
            for axis in range(3):
                temp = path[i, axis]
                path[i, axis] = path[j, axis]
                path[j, axis] = temp
        return path[:count].copy()
else:
    trilinearDistances = None
    trilinearDistanceAndGradient = None
    kinoEstimateHeuristic = None
    kinoHeuristicBatch = None
    astarSearch = None