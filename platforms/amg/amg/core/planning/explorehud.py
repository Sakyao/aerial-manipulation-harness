"""Compact exploration status text shared by the slice, 3D and global views."""

import numpy as np


class ExploreHud:
    @classmethod
    def build(cls, manager, targetManager=None, now=None):
        if manager is None:
            return ""
        stats = getattr(manager, "lastStats", None) or {}
        if not stats and getattr(manager, "frontierMap", None) is not None:
            stats = manager.frontierMap.stats()
        coverage = float(stats.get("knownFraction", 0.0))
        timeNow = float(now if now is not None else getattr(manager, "lastUpdateTime", 0.0))
        startTime = getattr(manager, "startTime", None)
        elapsed = 0.0 if startTime is None else max(0.0, timeNow - float(startTime))
        target = getattr(manager, "target", None)
        goalText = "none" if target is None else cls.formatPoint(target.position)
        tour = getattr(manager, "tour", None)
        tourLength = 0.0 if tour is None else float(tour.length)
        confirmed = 0
        candidates = 0
        if targetManager is not None:
            confirmed = len(targetManager.confirmed())
            candidates = len(targetManager.candidates)
        line1 = "EXPLORE {:<11} t={:6.1f}s  coverage={:5.1%}  clusters={:3d}".format(
            str(getattr(manager, "state", "?")), elapsed, coverage,
            len(getattr(manager, "clusters", [])))
        line2 = "plans={:3d} failed={:3d}  targets={}/{}  tour={:5.1f}m  goal={}".format(
            int(getattr(manager, "planCount", 0)), int(getattr(manager, "failedPlans", 0)),
            confirmed, candidates, tourLength, goalText)
        return line1 + "\n" + line2

    @classmethod
    def formatPoint(cls, point):
        values = np.asarray(point, dtype=np.float64).reshape(-1)
        if values.size < 3:
            return "none"
        return "({:.1f},{:.1f},{:.1f})".format(
            float(values[0]), float(values[1]), float(values[2]))