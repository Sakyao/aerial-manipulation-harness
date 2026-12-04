"""Standalone 3D map-reconstruction view for avoid runs (Fast-Planner RViz style).

Renders the perceived obstacle voxels (from the A* ESDF grid), the flown EE trail, the
current planned path, the goal and the drone into a matplotlib 3D axes following the drone,
and returns RGB frames for a FrameRecorder -> map_3d.mp4. Fully decoupled from the Isaac
scene: nothing here is a USD prim, so the camera-recorded videos stay clean by construction
(and nothing can leak into nvblox integration).
"""

import numpy as np

from amg.core.planning.sliceviz import EsdfSliceViz


class MapViz3D:
    # Near-to-far ESDF distance bins (meters), same palette as the old scene overlay.
    obstacleColors = ["#ff0000", "#ff6600", "#ffaa00", "#e6e600", "#999933"]
    obstacleBins = [0.10, 0.20, 0.30, 0.45]
    maxObstaclePoints = 1500
    # The floor is a legitimate ESDF surface but floods the view with dots at flight height.
    obstacleZMin = 0.55
    windowSize = 7.0
    trailMinStep = 0.05
    trailMaxPoints = 3000
    figWidth = 8.0
    figHeight = 6.0

    def __init__(self):
        self.fig = None
        self.ax = None
        self.trail = []

    def buildFigure(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.fig = plt.figure(figsize=(self.figWidth, self.figHeight), dpi=100)
        self.ax = self.fig.add_subplot(111, projection="3d")

    def render(self, eePos, path=None, goal=None, grid=None, res=None, gridMin=None,
               margin=0.45, replanCount=0, clearance=np.inf,
               frontiers=None, viewpoints=None, hud=None):
        if self.fig is None:
            self.buildFigure()
        eePos = np.asarray(eePos, dtype=np.float64)
        if not self.trail or np.linalg.norm(eePos - self.trail[-1]) > self.trailMinStep:
            self.trail.append(eePos)
            if len(self.trail) > self.trailMaxPoints:
                self.trail = self.trail[-self.trailMaxPoints:]

        ax = self.ax
        ax.clear()
        if grid is not None:
            obstacles = EsdfSliceViz.obstaclePoints(grid, res, gridMin, margin,
                                                    maxPoints=self.maxObstaclePoints,
                                                    zMin=self.obstacleZMin)
            if len(obstacles) > 0:
                bins = np.searchsorted(np.asarray(self.obstacleBins), obstacles[:, 3])
                colors = [self.obstacleColors[min(int(b), len(self.obstacleColors) - 1)]
                          for b in bins]
                ax.scatter(obstacles[:, 0], obstacles[:, 1], obstacles[:, 2],
                           c=colors, s=2, depthshade=False)
        if frontiers is not None and len(frontiers) > 0:
            pts = np.asarray(frontiers, dtype=np.float64).reshape(-1, 3)
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c="magenta", s=4, depthshade=False)
        if viewpoints is not None and len(viewpoints) > 0:
            pts = np.asarray(viewpoints, dtype=np.float64).reshape(-1, 3)
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c="lime", marker="x", s=40, depthshade=False)
        if len(self.trail) > 1:
            trail = np.asarray(self.trail)
            ax.plot(trail[:, 0], trail[:, 1], trail[:, 2], color="#3366ff", linewidth=1.5)
        if path is not None and len(path) > 0:
            pathArr = np.asarray(path, dtype=np.float64).reshape(-1, 3)
            ax.plot(pathArr[:, 0], pathArr[:, 1], pathArr[:, 2], color="#19ff4d",
                    linewidth=2.5)
        if goal is not None:
            goalArr = np.asarray(goal, dtype=np.float64)
            ax.scatter(*goalArr, c="#ff2222", s=120, marker="*", depthshade=False)
        ax.scatter(*eePos, c="#2255ff", s=60, depthshade=False)

        half = self.windowSize / 2.0
        ax.set_xlim(eePos[0] - half, eePos[0] + half)
        ax.set_ylim(eePos[1] - half, eePos[1] + half)
        ax.set_zlim(0.0, self.windowSize * 0.6)
        ax.view_init(elev=25, azim=-60)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.set_title("map  replans={}  clearance={:.2f} m".format(replanCount, clearance),
                     fontsize=10)
        if hud:
            ax.text2D(
                0.015, 0.985, hud, transform=ax.transAxes, va="top", ha="left",
                fontsize=8.0, color="white", family="monospace", linespacing=1.3,
                zorder=20,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="black",
                          edgecolor="none", alpha=0.65),
            )
        self.fig.canvas.draw()
        rgba = np.asarray(self.fig.canvas.buffer_rgba())
        return rgba[:, :, :3].copy()


class WarehouseMapViz3D:
    # Full-warehouse map view used for the exploration-map video. It deliberately uses the
    # frontier lattice rather than the local planner grid so the frame stays global while the
    # drone moves through the warehouse.
    MAX_OCCUPIED_POINTS = 22000
    MAX_FREE_POINTS = 7000
    MAX_FRONTIER_POINTS = 6000
    MAX_TRAIL_POINTS = 6000
    FIG_WIDTH = 8.0
    FIG_HEIGHT = 6.0
    DPI = 100
    FREE_Z_MIN = 0.8
    FREE_Z_MAX = 2.8

    def __init__(self):
        self.fig = None
        self.ax = None
        self.trail = []

    def buildFigure(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.fig = plt.figure(figsize=(self.FIG_WIDTH, self.FIG_HEIGHT), dpi=self.DPI)
        self.ax = self.fig.add_subplot(111, projection="3d")

    def decimate(self, points, limit):
        if points.shape[0] <= limit:
            return points
        stride = int(np.ceil(points.shape[0] / float(limit)))
        return points[::stride]

    def render(self, frontierMap, eePos, manager=None, exploreManager=None,
               trail=None, hud=None):
        if self.fig is None:
            self.buildFigure()
        import matplotlib.pyplot as plt

        boxMin = np.asarray(frontierMap.boxMin, dtype=np.float64)
        boxMax = np.asarray(frontierMap.boxMax, dtype=np.float64)
        res = float(frontierMap.res)
        gridMin = np.asarray(frontierMap.gridMin, dtype=np.float64)
        ax = self.ax
        ax.clear()

        occupied = self.decimate(np.argwhere(frontierMap.occupied),
                                 self.MAX_OCCUPIED_POINTS)
        if occupied.shape[0] > 0:
            points = (occupied.astype(np.float64) + gridMin[None, :]) * res
            span = max(1.0e-6, float(boxMax[2] - boxMin[2]))
            t = np.clip((points[:, 2] - boxMin[2]) / span, 0.0, 1.0)
            ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                       c=t, cmap="viridis", s=1.0, depthshade=False, alpha=0.85)

        free = np.argwhere(frontierMap.free)
        if free.shape[0] > 0:
            z = (free[:, 2] + gridMin[2]) * res
            keep = (z >= self.FREE_Z_MIN) & (z <= self.FREE_Z_MAX)
            free = free[keep]
            free = self.decimate(free, self.MAX_FREE_POINTS)
            if free.shape[0] > 0:
                points = (free.astype(np.float64) + gridMin[None, :]) * res
                ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                           c="#d0d0d0", s=0.35, depthshade=False, alpha=0.10)

        frontier = self.decimate(np.argwhere(frontierMap.frontierMask),
                                 self.MAX_FRONTIER_POINTS)
        if frontier.shape[0] > 0:
            points = (frontier.astype(np.float64) + gridMin[None, :]) * res
            ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                       c="magenta", s=2.0, depthshade=False, alpha=0.9)

        if trail is not None and len(trail) > 1:
            arr = np.asarray(trail, dtype=np.float64)
            if arr.shape[0] > self.MAX_TRAIL_POINTS:
                arr = arr[-self.MAX_TRAIL_POINTS:]
            ax.plot(arr[:, 1], arr[:, 2], arr[:, 3], color="#3366ff",
                    linewidth=1.4, alpha=0.95)
        if manager is not None:
            path = getattr(manager, "path", None)
            if path is not None and len(path) > 1:
                pathArr = np.asarray(path, dtype=np.float64).reshape(-1, 3)
                ax.plot(pathArr[:, 0], pathArr[:, 1], pathArr[:, 2],
                        color="#19ff4d", linewidth=2.0)
            goal = getattr(manager, "goal", None)
            if goal is not None:
                ax.scatter(float(goal[0]), float(goal[1]), float(goal[2]),
                           c="#ff2222", s=80, marker="*", depthshade=False)
        if exploreManager is not None:
            tour = getattr(exploreManager, "tour", None)
            if tour is not None:
                points = np.asarray([view.position for view in tour.ordered()],
                                    dtype=np.float64)
                if points.shape[0] > 1:
                    ax.plot(points[:, 0], points[:, 1], points[:, 2],
                            color="#00ffff", linewidth=1.4)
            for cluster in getattr(exploreManager, "clusters", []):
                for view in getattr(cluster, "viewpoints", []):
                    ax.scatter(view.position[0], view.position[1], view.position[2],
                               c="#00ff88", marker="x", s=18, depthshade=False)
            target = getattr(exploreManager, "target", None)
            if target is not None:
                ax.scatter(target.position[0], target.position[1], target.position[2],
                           c="#ffe600", marker="*", s=140, depthshade=False)
        eePos = np.asarray(eePos, dtype=np.float64).reshape(3)
        ax.scatter(eePos[0], eePos[1], eePos[2], c="#ffffff", s=40,
                   edgecolors="#2255ff", linewidths=1.0, depthshade=False)

        ax.set_xlim(float(boxMin[0]), float(boxMax[0]))
        ax.set_ylim(float(boxMin[1]), float(boxMax[1]))
        ax.set_zlim(float(boxMin[2]), float(boxMax[2]))
        ax.view_init(elev=28, azim=-55)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.set_title("Warehouse map", fontsize=11)
        if hud:
            ax.text2D(0.012, 0.985, hud, transform=ax.transAxes, va="top", ha="left",
                      fontsize=8.0, color="white", family="monospace",
                      linespacing=1.3, zorder=20,
                      bbox=dict(boxstyle="round,pad=0.3", facecolor="black",
                                edgecolor="none", alpha=0.65))
        self.fig.tight_layout()
        self.fig.canvas.draw()
        rgba = np.asarray(self.fig.canvas.buffer_rgba())
        return rgba[:, :, :3].copy()

    def save(self, path):
        if self.fig is None:
            return False
        self.fig.savefig(path, dpi=self.DPI, bbox_inches="tight")
        return True
