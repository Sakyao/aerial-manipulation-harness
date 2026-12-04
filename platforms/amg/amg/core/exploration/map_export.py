"""Export the frontier/occupancy lattice as a reloadable map and a point cloud."""

import csv
import json
import os

import numpy as np


class WarehouseMapExporter:
    MAX_PLY_POINTS = 500000

    def __init__(self, resultPath):
        self.resultPath = resultPath

    def export(self, frontierMap, trajectory, stopReason, simTime):
        npzPath = self.resultPath("warehouse_map.npz")
        plyPath = self.resultPath("warehouse_occupancy.ply")
        jsonPath = self.resultPath("warehouse_map.json")
        csvPath = self.resultPath("explore_path.csv")
        self.saveNpz(frontierMap, npzPath)
        points = self.savePly(frontierMap, plyPath)
        self.saveTrajectory(trajectory, csvPath)
        stats = frontierMap.stats()
        info = {
            "stopReason": stopReason,
            "simTime": float(simTime),
            "resolution": float(frontierMap.res),
            "boxMin": [float(value) for value in frontierMap.boxMin],
            "boxMax": [float(value) for value in frontierMap.boxMax],
            "shape": [int(value) for value in frontierMap.shape],
            "knownVoxels": int(np.count_nonzero(frontierMap.known)),
            "freeVoxels": int(np.count_nonzero(frontierMap.free)),
            "occupiedVoxels": int(np.count_nonzero(frontierMap.occupied)),
            "frontierVoxels": int(np.count_nonzero(frontierMap.frontierMask)),
            "knownFraction": float(stats["knownFraction"]),
            "freeFraction": float(stats["freeFraction"]),
            "plyPoints": int(points),
            "files": {
                "npz": os.path.basename(npzPath),
                "ply": os.path.basename(plyPath),
                "json": os.path.basename(jsonPath),
                "trajectory": os.path.basename(csvPath),
                "map2dPng": "warehouse_map_2d.png",
                "map3dPng": "warehouse_map_3d.png",
                "map2dVideo": "warehouse_map_2d.mp4",
                "map3dVideo": "warehouse_map_3d.mp4",
            },
        }
        with open(jsonPath, "w", encoding="utf-8") as handle:
            json.dump(info, handle, indent=2)
        return info

    def saveNpz(self, frontierMap, path):
        np.savez_compressed(
            path,
            known=frontierMap.known,
            free=frontierMap.free,
            occupied=frontierMap.occupied,
            frontier=frontierMap.frontierMask,
            boxMin=np.asarray(frontierMap.boxMin, dtype=np.float64),
            boxMax=np.asarray(frontierMap.boxMax, dtype=np.float64),
            gridMin=np.asarray(frontierMap.gridMin, dtype=np.int64),
            resolution=np.asarray([frontierMap.res], dtype=np.float64),
        )

    def savePly(self, frontierMap, path):
        occupied = np.argwhere(frontierMap.occupied)
        frontier = np.argwhere(frontierMap.frontierMask & ~frontierMap.occupied)
        if occupied.shape[0] > self.MAX_PLY_POINTS:
            stride = int(np.ceil(occupied.shape[0] / float(self.MAX_PLY_POINTS)))
            occupied = occupied[::stride]
        if frontier.shape[0] > self.MAX_PLY_POINTS:
            stride = int(np.ceil(frontier.shape[0] / float(self.MAX_PLY_POINTS)))
            frontier = frontier[::stride]

        gridMin = np.asarray(frontierMap.gridMin, dtype=np.float64)
        res = float(frontierMap.res)
        parts = []
        colors = []
        if occupied.shape[0] > 0:
            points = (occupied.astype(np.float64) + gridMin[None, :]) * res
            z = points[:, 2]
            span = max(1.0e-6, float(frontierMap.boxMax[2] - frontierMap.boxMin[2]))
            t = np.clip((z - float(frontierMap.boxMin[2])) / span, 0.0, 1.0)
            rgb = self.heightColors(t)
            parts.append(points.astype(np.float32))
            colors.append(rgb)
        if frontier.shape[0] > 0:
            points = (frontier.astype(np.float64) + gridMin[None, :]) * res
            parts.append(points.astype(np.float32))
            colors.append(np.tile(np.array([[255, 0, 255]], dtype=np.uint8),
                                  (points.shape[0], 1)))
        if not parts:
            return 0

        points = np.vstack(parts)
        colors = np.vstack(colors).astype(np.uint8)
        count = int(points.shape[0])
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            "element vertex {}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).format(count)
        data = np.empty(
            count,
            dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")],
        )
        data["x"] = points[:, 0]
        data["y"] = points[:, 1]
        data["z"] = points[:, 2]
        data["red"] = colors[:, 0]
        data["green"] = colors[:, 1]
        data["blue"] = colors[:, 2]
        with open(path, "wb") as handle:
            handle.write(header.encode("ascii"))
            data.tofile(handle)
        return count

    def heightColors(self, values):
        # Small dependency-free turbo-like ramp: blue -> cyan -> green -> yellow -> red.
        v = np.clip(np.asarray(values, dtype=np.float64).reshape(-1), 0.0, 1.0)
        anchors = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        red = np.interp(v, anchors, [20, 0, 40, 245, 240])
        green = np.interp(v, anchors, [60, 200, 220, 210, 40])
        blue = np.interp(v, anchors, [160, 255, 60, 30, 20])
        return np.stack([red, green, blue], axis=1).astype(np.uint8)

    def saveTrajectory(self, trajectory, path):
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time", "x", "y", "z", "yaw"])
            for row in trajectory:
                writer.writerow(["{:.4f}".format(float(value)) for value in row])