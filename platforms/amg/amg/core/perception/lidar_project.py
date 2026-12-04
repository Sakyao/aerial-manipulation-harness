"""Spherical projection of a LiDAR point cloud into nvblox's depth-image layout.

nvblox integrates LiDAR scans by first converting a point cloud into a *spherical depth
image* (one row per elevation beam, one column per azimuth division), where each pixel holds
the Euclidean range along its ray. The Python bindings only expose the depth-image entry
point, so we perform the projection here, matching nvblox's ``Lidar::project`` exactly
(see ``nvblox/include/nvblox/sensors/internal/impl/lidar_impl.h``).

The projection parameters are chosen so that this module and the nvblox ``Sensor`` created
from the same numbers agree; keep the two in sync via :class:`LidarProjectorConfig`.
"""

import numpy as np


class LidarProjectorConfig:
    # Elevation envelope; beams falling outside it are ignored.
    numAzimuth = 360
    numElevation = 32
    minElevationRad = -0.12
    maxElevationRad = 0.12
    minValidRange = 0.3
    maxRange = 10.0


class LidarProjector:
    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else LidarProjectorConfig()
        self.startPolar = np.pi / 2.0 - (self.cfg.maxElevationRad + 0.5 * self.radsPerPixelElevation())
        self.startAzimuth = -np.pi - 0.5 * self.radsPerPixelAzimuth()

    def radsPerPixelElevation(self):
        span = self.cfg.maxElevationRad - self.cfg.minElevationRad
        return span / float(self.cfg.numElevation - 1)

    def radsPerPixelAzimuth(self):
        return 2.0 * np.pi / float(self.cfg.numAzimuth)

    def elevationPixelsPerRad(self):
        return 1.0 / self.radsPerPixelElevation()

    def azimuthPixelsPerRad(self):
        return 1.0 / self.radsPerPixelAzimuth()

    def project(self, pointsSensor):
        # pointsSensor: Nx3 points in the LiDAR frame (+x forward, +y left, +z up, matching
        # nvblox's LiDAR convention). Returns (rows, cols) integer pixel indices and ranges.
        pts = np.asarray(pointsSensor, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)
        ranges = np.linalg.norm(pts, axis=1)
        valid = np.isfinite(ranges) & (ranges > self.cfg.minValidRange) & (ranges < self.cfg.maxRange)
        pts = pts[valid]
        ranges = ranges[valid]
        if pts.shape[0] == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)

        polar = np.arccos(np.clip(pts[:, 2] / ranges, -1.0, 1.0))
        azimuth = np.arctan2(pts[:, 1], pts[:, 0])

        uFloat = (azimuth - self.startAzimuth) * self.azimuthPixelsPerRad()
        uFloat = np.mod(uFloat, self.cfg.numAzimuth)
        vFloat = (polar - self.startPolar) * self.elevationPixelsPerRad()

        cols = np.floor(uFloat).astype(np.int64)
        rows = np.floor(vFloat).astype(np.int64)
        inView = (rows >= 0) & (rows < self.cfg.numElevation)
        return rows[inView], cols[inView], ranges[inView]

    def toDepthImage(self, pointsSensor):
        # Fills a (numElevation, numAzimuth) range image; nearest hit per pixel wins.
        depth = np.zeros((self.cfg.numElevation, self.cfg.numAzimuth), dtype=np.float32)
        rows, cols, ranges = self.project(pointsSensor)
        if rows.shape[0] == 0:
            return depth
        order = np.argsort(-ranges)
        rows, cols, ranges = rows[order], cols[order], ranges[order]
        depth[rows, cols] = ranges
        return depth