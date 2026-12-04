"""Heading utility for frontier viewpoint sampling.

The camera has a finite horizontal field of view, so pointing at a cluster centroid is
not necessarily the heading that sees the most frontier cells. This module provides the
shared yaw enumeration used by viewpoint sampling.
"""

import numpy as np


class HeadingPlanner:
    @classmethod
    def wrapAngles(cls, angles):
        values = np.asarray(angles, dtype=np.float64)
        return (values + np.pi) % (2.0 * np.pi) - np.pi

    @classmethod
    def wrapAngle(cls, angle):
        return float(cls.wrapAngles(angle))

    @classmethod
    def fovMask(cls, position, yaw, cells, fovDeg, maxRange=None):
        cells = np.asarray(cells, dtype=np.float64).reshape(-1, 3)
        if cells.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        position = np.asarray(position, dtype=np.float64).reshape(3)
        delta = cells[:, :2] - position[None, :2]
        distances = np.linalg.norm(cells - position[None, :], axis=1)
        angles = np.arctan2(delta[:, 1], delta[:, 0])
        difference = np.abs(cls.wrapAngles(angles - float(yaw)))
        mask = difference <= 0.5 * np.deg2rad(float(fovDeg))
        if maxRange is not None:
            mask &= distances <= float(maxRange)
        return mask

    @classmethod
    def bestYaw(cls, position, cells, baseYaw, fovDeg, yawStepDeg=15.0,
                yawRangeDeg=90.0, maxRange=None, deviationWeight=0.0):
        cells = np.asarray(cells, dtype=np.float64).reshape(-1, 3)
        if cells.shape[0] == 0:
            return cls.wrapAngle(baseYaw), 0, np.zeros(0, dtype=bool)
        step = max(1.0, float(yawStepDeg))
        halfRange = max(0.0, float(yawRangeDeg))
        offsets = np.arange(-halfRange, halfRange + 0.5 * step, step)
        bestYaw = cls.wrapAngle(baseYaw)
        bestScore = -np.inf
        bestCount = 0
        bestMask = np.zeros(cells.shape[0], dtype=bool)
        for offset in offsets:
            yaw = cls.wrapAngle(float(baseYaw) + np.deg2rad(float(offset)))
            mask = cls.fovMask(position, yaw, cells, fovDeg, maxRange)
            count = int(np.count_nonzero(mask))
            score = float(count) - float(deviationWeight) * abs(float(offset))
            if score > bestScore:
                bestScore = score
                bestCount = count
                bestYaw = yaw
                bestMask = mask
        return bestYaw, max(0, bestCount), bestMask


