"""Frontier tour planning: 3D shortest-path costs, optional LKH ATSP, local DP refine."""

from time import perf_counter

import numpy as np

from amg.core.exploration.pathcost3d import FrontierPathCost3D
from amg.core.exploration.tsp import LkhTspSolver

FrontierPathCost = FrontierPathCost3D


class Tour:
    def __init__(self, nodes, order, length):
        self.nodes = list(nodes)
        self.order = list(order)
        self.length = float(length)

    def ordered(self):
        return [self.nodes[i] for i in self.order]

    def first(self):
        if not self.order:
            return None
        return self.nodes[self.order[0]]


class TourPlanner:
    maxVel = 2.0
    maxYawRate = float(np.deg2rad(60.0))
    wDir = 1.5
    refinedNum = 7
    refinedRadius = 5.0
    maxDecay = 0.8
    minCandidateDist = 0.75
    topViewNum = 15
    localBeam = 16
    maxNodes = 80

    def __init__(self, pathCost=None, tspSolver=None):
        self.pathCost = pathCost
        self.tspSolver = tspSolver if tspSolver is not None else LkhTspSolver()
        self.matrix = None
        self.matrixIndex = None
        self.usePathCost = True
        self.edgeCache = {}
        self.edgeCacheLimit = 20000
        self.lastStats = {}

    @staticmethod
    def pointKey(point, yaw=None):
        point = np.asarray(point, dtype=np.float64).reshape(3)
        key = (int(round(float(point[0]) * 2.5)),
               int(round(float(point[1]) * 2.5)),
               int(round(float(point[2]) * 2.5)))
        if yaw is None:
            return key
        return key + (int(round(float(yaw) * 16.0)),)

    @staticmethod
    def clusterKey(cluster):
        center = np.asarray(cluster.center, dtype=np.float64).reshape(3)
        return (int(round(float(center[0]) * 2.0)),
                int(round(float(center[1]) * 2.0)),
                int(round(float(center[2]) * 2.0)))

    def matrixDistance(self, start, end):
        if self.matrix is None or self.matrixIndex is None:
            return None
        startKey = (int(round(float(start[0]) * 4.0)), int(round(float(start[1]) * 4.0)),
                    int(round(float(start[2]) * 4.0)))
        endKey = (int(round(float(end[0]) * 4.0)), int(round(float(end[1]) * 4.0)),
                  int(round(float(end[2]) * 4.0)))
        startIndex = self.matrixIndex.get(startKey)
        endIndex = self.matrixIndex.get(endKey)
        if startIndex is None or endIndex is None:
            return None
        return float(self.matrix[startIndex, endIndex])

    def edgeCost(self, distance, yaw, targetYaw):
        positionCost = float(distance) / max(float(self.maxVel), 1e-6)
        if yaw is None:
            return positionCost
        delta = (float(targetYaw) - float(yaw) + np.pi) % (2.0 * np.pi) - np.pi
        yawCost = abs(delta) / max(float(self.maxYawRate), 1e-6)
        return max(positionCost, yawCost)

    def directedEdgeCost(self, distance, yaw, targetYaw, velocity, direction):
        positionCost = float(distance) / max(float(self.maxVel), 1e-6)
        if velocity is not None and direction is not None:
            velocity = np.asarray(velocity, dtype=np.float64).reshape(3)
            direction = np.asarray(direction, dtype=np.float64).reshape(3)
            speed = float(np.linalg.norm(velocity))
            length = float(np.linalg.norm(direction))
            if speed > 1e-3 and length > 1e-6:
                cosine = float(np.clip(velocity.dot(direction) / (speed * length),
                                       -1.0, 1.0))
                positionCost += float(self.wDir) * float(np.arccos(cosine))
        if yaw is None:
            return positionCost
        delta = (float(targetYaw) - float(yaw) + np.pi) % (2.0 * np.pi) - np.pi
        yawCost = abs(delta) / max(float(self.maxYawRate), 1e-6)
        return max(positionCost, yawCost)

    def travelCost(self, position, yaw, viewpoint, velocity=None):
        position = np.asarray(position, dtype=np.float64).reshape(3)
        distance = self.matrixDistance(position, viewpoint.position)
        if distance is not None:
            return float(distance)
        if self.pathCost is not None and self.usePathCost:
            distance = float(self.pathCost.cost(position, viewpoint.position))
        else:
            distance = float(np.linalg.norm(viewpoint.position - position))
        return self.directedEdgeCost(
            distance, yaw, viewpoint.yaw, velocity,
            viewpoint.position - position)

    def topViewpoint(self, cluster, startPos):
        # Keep the tour node stable across plans. Selecting a different viewpoint
        # merely because the current start moved invalidates every cached edge.
        if not cluster.viewpoints:
            return None
        return cluster.viewpoints[0]

    def buildCostMatrix(self, startPos, startYaw, nodes, startVel=None):
        startPos = np.asarray(startPos, dtype=np.float64).reshape(3)
        startVelocity = (None if startVel is None else
                         np.asarray(startVel, dtype=np.float64).reshape(3))
        count = len(nodes) + 1
        points = [startPos] + [node.position for node in nodes]
        nodeKeys = [getattr(node, "cacheKey", None) or self.pointKey(
            node.position, node.yaw) for node in nodes]
        matrix = np.zeros((count, count), dtype=np.float64)
        hits = 0
        misses = 0
        for first in range(count):
            position = points[first]
            yaw = startYaw if first == 0 else nodes[first - 1].yaw
            for second in range(1, count):
                if first == second:
                    continue
                target = nodes[second - 1]
                if first == 0:
                    if self.pathCost is not None and self.usePathCost:
                        distance = float(self.pathCost.cost(position, target.position))
                    else:
                        distance = float(np.linalg.norm(target.position - position))
                    matrix[first, second] = self.directedEdgeCost(
                        distance, yaw, target.yaw, startVelocity,
                        target.position - position)
                    continue
                cacheKey = (nodeKeys[first - 1], nodeKeys[second - 1])
                cached = self.edgeCache.get(cacheKey)
                if cached is not None:
                    hits += 1
                    matrix[first, second] = float(cached)
                    continue
                misses += 1
                if self.pathCost is not None and self.usePathCost:
                    distance = float(self.pathCost.cost(position, target.position))
                else:
                    distance = float(np.linalg.norm(target.position - position))
                value = self.edgeCost(distance, yaw, target.yaw)
                if len(self.edgeCache) >= self.edgeCacheLimit:
                    self.edgeCache.clear()
                self.edgeCache[cacheKey] = float(value)
                matrix[first, second] = float(value)
        matrixIndex = {
            (int(round(float(point[0]) * 4.0)), int(round(float(point[1]) * 4.0)),
             int(round(float(point[2]) * 4.0))): index
            for index, point in enumerate(points)
        }
        self.lastStats["cacheHits"] = hits
        self.lastStats["cacheMisses"] = misses
        return matrix, matrixIndex

    def plan(self, startPos, startYaw, clusters, startVel=None):
        clusters = list(clusters)
        if len(clusters) > int(self.maxNodes):
            startPos = np.asarray(startPos, dtype=np.float64).reshape(3)
            clusters.sort(key=lambda cluster: float(np.linalg.norm(
                np.asarray(cluster.center, dtype=np.float64).reshape(3) - startPos)))
            clusters = clusters[:int(self.maxNodes)]
        nodes = []
        for cluster in clusters:
            viewpoint = self.topViewpoint(cluster, startPos)
            if viewpoint is not None:
                viewpoint.cacheKey = self.clusterKey(cluster)
                nodes.append(viewpoint)
        if not nodes:
            self.matrix = None
            self.matrixIndex = None
            return Tour([], [], 0.0)
        self.usePathCost = self.pathCost is not None
        startTime = perf_counter()
        self.matrix, self.matrixIndex = self.buildCostMatrix(
            startPos, startYaw, nodes, startVel=startVel)
        self.lastStats["matrixMs"] = (perf_counter() - startTime) * 1e3
        self.lastStats["nodes"] = len(nodes)
        startTime = perf_counter()
        lkhOrder = self.lkhOrder(nodes)
        self.lastStats["lkhMs"] = (perf_counter() - startTime) * 1e3
        if lkhOrder is not None:
            return Tour(nodes, lkhOrder,
                        self.pathLength(startPos, startYaw, nodes, lkhOrder,
                                        startVel=startVel))

        remaining = list(range(len(nodes)))
        order = []
        position = np.asarray(startPos, dtype=np.float64).reshape(3)
        yaw = startYaw
        length = 0.0
        while remaining:
            best = None
            bestCost = None
            for index in remaining:
                cost = self.travelCost(position, yaw, nodes[index])
                if bestCost is None or cost < bestCost:
                    best = index
                    bestCost = cost
            order.append(best)
            remaining.remove(best)
            length += float(bestCost)
            position = nodes[best].position
            yaw = nodes[best].yaw
        order, length = self.twoOpt(startPos, startYaw, nodes, order, length)
        return Tour(nodes, order, length)

    def lkhOrder(self, nodes):
        if self.tspSolver is None or not self.tspSolver.available() or len(nodes) < 3:
            return None
        if self.matrix is None or self.matrix.shape != (len(nodes) + 1, len(nodes) + 1):
            return None
        order = self.tspSolver.solve(self.matrix, timeout=10.0)
        if order is None or len(order) != len(nodes):
            return None
        if sorted(order) != list(range(len(nodes))):
            return None
        return order

    def twoOpt(self, startPos, startYaw, nodes, order, length):
        # Open-path 2-opt fallback used only when LKH is unavailable.
        if len(order) < 3:
            return order, length
        improved = True
        rounds = 0
        while improved and rounds < 8:
            improved = False
            rounds += 1
            for i in range(0, len(order) - 1):
                for j in range(i + 2, len(order)):
                    candidate = order[:i] + list(reversed(order[i:j])) + order[j:]
                    candidateLength = self.pathLength(startPos, startYaw, nodes, candidate)
                    if candidateLength + 1e-6 < length:
                        order = candidate
                        length = candidateLength
                        improved = True
        return order, length

    def pathLength(self, startPos, startYaw, nodes, order, startVel=None):
        length = 0.0
        position = np.asarray(startPos, dtype=np.float64).reshape(3)
        yaw = startYaw
        velocity = (None if startVel is None else
                    np.asarray(startVel, dtype=np.float64).reshape(3))
        for index in order:
            length += self.travelCost(position, yaw, nodes[index], velocity=velocity)
            position = nodes[index].position
            yaw = nodes[index].yaw
            velocity = None
        return length

    def localViewpoints(self, cluster, startPos):
        candidates = list(cluster.viewpoints)
        if not candidates:
            return []
        firstVisib = int(candidates[0].visibNum)
        threshold = float(firstVisib) * float(self.maxDecay)
        selected = []
        for viewpoint in candidates:
            if viewpoint.visibNum <= threshold:
                break
            if float(np.linalg.norm(viewpoint.position - startPos)) < float(
                    self.minCandidateDist):
                continue
            selected.append(viewpoint)
            if len(selected) >= int(self.topViewNum):
                break
        if not selected:
            for viewpoint in candidates:
                if viewpoint.visibNum <= threshold:
                    break
                selected.append(viewpoint)
                if len(selected) >= int(self.topViewNum):
                    break
        return selected

    def refine(self, startPos, startYaw, clusters, topK=None, startVel=None):
        # FUEL refines only the first few clusters of the global tour. The FSM replans
        # after the current trajectory instead of carrying the rest of the tour as a
        # pending queue.
        planStart = perf_counter()
        tour = self.plan(startPos, startYaw, clusters, startVel=startVel)
        localStart = perf_counter()
        self.lastStats["planMs"] = (localStart - planStart) * 1e3
        if not tour.order:
            self.lastStats["localMs"] = (perf_counter() - localStart) * 1e3
            return tour, []
        byCluster = {cluster.id: cluster for cluster in clusters}
        orderedClusters = [byCluster[tour.nodes[index].clusterId] for index in tour.order]
        refineCount = min(
            len(orderedClusters),
            max(0, int(self.refinedNum if topK is None else topK)))
        startPos = np.asarray(startPos, dtype=np.float64).reshape(3)
        if len(orderedClusters) == 1:
            candidates = self.localViewpoints(orderedClusters[0], startPos)
            if not candidates:
                return tour, []
            best = min(candidates, key=lambda viewpoint: self.travelCost(
                startPos, startYaw, viewpoint, velocity=startVel))
            return tour, [best]
        if refineCount > 2 and float(self.refinedRadius) > 0.0:
            limited = 0
            for cluster in orderedClusters[:refineCount]:
                viewpoint = (cluster.viewpoints[0] if cluster.viewpoints
                             else None)
                position = viewpoint.position if viewpoint is not None else startPos
                limited += 1
                if (limited >= 2 and
                        float(np.linalg.norm(position - startPos)) > float(self.refinedRadius)):
                    break
            refineCount = limited

        states = [(0.0, startPos.copy(), startYaw, [])]
        for idx in range(refineCount):
            candidates = self.localViewpoints(orderedClusters[idx], startPos)
            if idx == refineCount - 1:
                candidates = candidates[:1]
            if not candidates:
                candidates = [None]
            nextStates = []
            for cost, position, yaw, sequence in states:
                for viewpoint in candidates:
                    if viewpoint is None:
                        nextStates.append((cost, position, yaw, sequence))
                        continue
                    velocity = startVel if (not sequence and cost <= 1e-9) else None
                    stepCost = self.travelCost(position, yaw, viewpoint, velocity=velocity)
                    nextStates.append((cost + stepCost, viewpoint.position.copy(),
                                       viewpoint.yaw, sequence + [viewpoint]))
            if not nextStates:
                break
            nextStates.sort(key=lambda item: item[0])
            states = nextStates[:max(1, int(self.localBeam))]

        best = min(states, key=lambda item: item[0])
        self.lastStats["localMs"] = (perf_counter() - localStart) * 1e3
        return tour, list(best[3])

    def pathLengthForViewpoints(self, startPos, startYaw, viewpoints):
        length = 0.0
        position = np.asarray(startPos, dtype=np.float64).reshape(3)
        yaw = startYaw
        for viewpoint in viewpoints:
            length += self.travelCost(position, yaw, viewpoint)
            position = viewpoint.position
            yaw = viewpoint.yaw
        return length