"""ESDF slice dashboard: a matplotlib heatmap of the local A* grid for debugging.

Sim-agnostic (numpy in, RGB frame out); matplotlib is imported lazily with the Agg
backend so this also works headless. The engine writes the frames with
``FrameRecorder`` into ``esdf_slice.mp4``, the same pattern as the LiDAR mp4.
"""

import numpy as np


class EsdfSliceViz:
    # Renders one horizontal slice of the dense A* ESDF grid (the z-layer nearest the EE)
    # with the search state overlaid: visited nodes, the current path, goal and EE.
    climMax = 2.5
    figSize = (6.4, 4.8)
    dpi = 100
    maxVisitedPoints = 2000

    def __init__(self):
        self.fig = None
        self.ax = None

    def buildFigure(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.fig, self.ax = plt.subplots(figsize=self.figSize, dpi=self.dpi)
        self.fig.tight_layout()

    @staticmethod
    def obstaclePoints(grid, res, gridMin, margin, maxPoints=3000, zMin=None):
        # World-frame centers of the voxels A* treats as blocked (distance < margin), with
        # their ESDF distance in column 3. Stride-sampled to stay within maxPoints. zMin
        # drops floor-level voxels: the floor is a legitimate ESDF surface but floods the
        # overlay/markers with dots that are irrelevant at flight height.
        idx = np.argwhere(grid < margin)
        if idx.shape[0] == 0:
            return np.zeros((0, 4), dtype=np.float64)
        if zMin is not None:
            idx = idx[(idx[:, 2] + gridMin[2]) * res >= zMin]
            if idx.shape[0] == 0:
                return np.zeros((0, 4), dtype=np.float64)
        dist = grid[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float64)
        stride = max(1, idx.shape[0] // maxPoints)
        idx = idx[::stride]
        dist = dist[::stride]
        pos = (idx + np.asarray(gridMin, dtype=np.float64)) * res
        return np.concatenate([pos, dist[:, None]], axis=1)

    def render(self, grid, res, gridMin, eePos, path=None, visited=None, goal=None,
               replanCount=0, lastClearance=np.inf, margin=0.45,
               frontiers=None, viewpoints=None, hud=None):
        if grid is None:
            return None
        if self.fig is None:
            self.buildFigure()
        gridMin = np.asarray(gridMin, dtype=np.float64)
        nx, ny, nz = grid.shape
        iz = int(np.clip(round(float(eePos[2]) / res - gridMin[2]), 0, nz - 1))
        extent = [gridMin[0] * res, (gridMin[0] + nx) * res, gridMin[1] * res, (gridMin[1] + ny) * res]

        ax = self.ax
        ax.clear()
        ax.imshow(
            grid[:, :, iz].T,
            origin="lower",
            extent=extent,
            cmap="viridis",
            vmin=0.0,
            vmax=self.climMax,
            interpolation="nearest",
        )
        if visited is not None and len(visited) > 0:
            pts = np.asarray(visited, dtype=np.float64).reshape(-1, 3)
            stride = max(1, pts.shape[0] // self.maxVisitedPoints)
            pts = pts[::stride]
            ax.scatter(pts[:, 0], pts[:, 1], s=1, c="0.6", linewidths=0)
        if frontiers is not None and len(frontiers) > 0:
            pts = np.asarray(frontiers, dtype=np.float64).reshape(-1, 3)
            ax.scatter(pts[:, 0], pts[:, 1], s=4, c="magenta", linewidths=0, alpha=0.7)
        if viewpoints is not None and len(viewpoints) > 0:
            pts = np.asarray(viewpoints, dtype=np.float64).reshape(-1, 3)
            ax.scatter(pts[:, 0], pts[:, 1], marker="x", s=45, c="lime", linewidths=1.2)
        if path is not None and len(path) > 0:
            pts = np.asarray(path, dtype=np.float64).reshape(-1, 3)
            ax.plot(pts[:, 0], pts[:, 1], color="cyan", linewidth=2.0)
        if goal is not None:
            ax.scatter([goal[0]], [goal[1]], marker="*", s=120, c="red", edgecolors="white", linewidths=0.5)
        ax.scatter([eePos[0]], [eePos[1]], s=40, c="dodgerblue", edgecolors="white", linewidths=0.5)
        clearanceText = "inf" if not np.isfinite(lastClearance) else "{:.2f}".format(lastClearance)
        ax.set_title(
            "z={:.2f} res={:.2f} replans={} clearance={} margin={:.2f}".format(
                (gridMin[2] + iz) * res, res, replanCount, clearanceText, margin
            ),
            fontsize=8,
        )
        if hud:
            ax.text(
                0.012, 0.982, hud, transform=ax.transAxes, va="top", ha="left",
                fontsize=7.0, color="white", family="monospace", linespacing=1.25,
                zorder=20,
                bbox=dict(boxstyle="round,pad=0.28", facecolor="black",
                          edgecolor="none", alpha=0.65),
            )
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)

        self.fig.canvas.draw()
        buf = np.asarray(self.fig.canvas.buffer_rgba())
        return np.ascontiguousarray(buf[:, :, :3])
