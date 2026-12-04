"""Planner interface shared by the Fast-Planner port and the EGO-Planner port."""

import numpy as np


class PlanOutput:
    def __init__(self, path, spline=None, status="ok", stats=None, speedScale=1.0,
                 waypointsSpeed=None):
        self.path = np.asarray(path, dtype=np.float64).reshape(-1, 3) if path is not None else np.zeros((0, 3))
        self.spline = spline
        self.status = status
        self.stats = stats or {}
        self.speedScale = float(speedScale)
        self.waypointsSpeed = waypointsSpeed


class PlannerBase:
    kind = "base"
    providesVelocity = False
    providesAcceleration = False

    def __init__(self, cfg, esdf):
        self.cfg = cfg
        self.esdf = esdf
        self.gridView = None
        self.gridRes = None
        self.gridMin = None
        self.vizMargin = float(cfg.clearance)
        self.visited = []
        self.path = []
        self.stats = {}

    def replan(self, startPos, startVel, goal, time=0.0, speedScale=1.0, startAcc=None):
        raise NotImplementedError

    def setGoal(self, goal):
        # Optional hook for planners that cache a global guide across replans.
        pass