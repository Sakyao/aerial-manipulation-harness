"""Global top-down exploration view: fixed world frame, coverage, tour and targets.

This is the report-friendly counterpart of the local ESDF slice and 3D map views: it keeps
the whole exploration box in frame, paints known-free space, frontier cells and occupied
voxels, and overlays the tour, the active goal and confirmed detections.
"""

import numpy as np


class ExploreGlobalViz2D:
    figWidth = 8.0
    figHeight = 9.0
    dpi = 100
    trailMinStep = 0.05
    trailMaxPoints = 5000
    clusterLabelLimit = 24
    unknownColor = (0.07, 0.08, 0.10)
    knownColor = (0.32, 0.35, 0.39)
    freeColor = (0.78, 0.81, 0.84)
    occupiedColor = (0.18, 0.22, 0.28)
    frontierColor = (1.0, 0.05, 0.75)
    clusterColors = [
        "#ffd166", "#06d6a0", "#4cc9f0", "#f72585",
        "#b5179e", "#4895ef", "#f8961e", "#90be6d",
    ]

    def __init__(self):
        self.fig = None
        self.ax = None
        self.trail = []
        self.legendHandles = None

    def buildFigure(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        self.fig, self.ax = plt.subplots(figsize=(self.figWidth, self.figHeight), dpi=self.dpi)
        self.fig.patch.set_facecolor(self.unknownColor)
        self.fig.tight_layout()
        self.legendHandles = [
            Line2D([0], [0], color="#2f7bff", linewidth=2.0, label="flown"),
            Line2D([0], [0], color="#00d0ff", linewidth=1.5, label="tour"),
            Line2D([0], [0], marker="x", color="none", markeredgecolor="#00ff88",
                   markersize=7, label="viewpoint"),
            Line2D([0], [0], marker="*", color="none", markeredgecolor="#ffe600",
                   markersize=10, label="goal"),
            Line2D([0], [0], marker="s", color="none", markeredgecolor="#ff2222",
                   markersize=7, label="target"),
        ]

    def coverageImage(self, frontierMap):
        # A top-down projection must not collapse the 3D frontier mask: free voxels are often
        # adjacent to unknown voxels above/below, which would paint the whole explored volume
        # magenta. Project free/occupied columns and mark only the horizontal free/unknown
        # boundary as frontier, matching what the global map is meant to show.
        known = frontierMap.known.any(axis=2)
        free = frontierMap.free.any(axis=2)
        occupied = frontierMap.occupied.any(axis=2) & ~free
        unknown = ~known
        boundary = self.neighborUnknownMask(unknown)
        frontier = free & boundary
        image = np.empty((known.shape[0], known.shape[1], 3), dtype=np.float32)
        image[...] = np.asarray(self.unknownColor, dtype=np.float32)
        image[known] = np.asarray(self.knownColor, dtype=np.float32)
        image[occupied] = np.asarray(self.occupiedColor, dtype=np.float32)
        image[free] = np.asarray(self.freeColor, dtype=np.float32)
        image[frontier] = np.asarray(self.frontierColor, dtype=np.float32)
        return image.transpose(1, 0, 2)

    def neighborUnknownMask(self, unknown):
        result = np.zeros_like(unknown, dtype=bool)
        result[1:, :] |= unknown[:-1, :]
        result[:-1, :] |= unknown[1:, :]
        result[:, 1:] |= unknown[:, :-1]
        result[:, :-1] |= unknown[:, 1:]
        return result

    def gridExtent(self, frontierMap):
        res = float(frontierMap.res)
        gridMin = np.asarray(frontierMap.gridMin, dtype=np.float64)
        shape = np.asarray(frontierMap.shape, dtype=np.float64)
        return [
            (gridMin[0] - 0.5) * res,
            (gridMin[0] + shape[0] - 0.5) * res,
            (gridMin[1] - 0.5) * res,
            (gridMin[1] + shape[1] - 0.5) * res,
        ]

    def render(self, manager, exploreManager, targetManager, eePos, hud=None):
        if self.fig is None:
            self.buildFigure()
        eePos = np.asarray(eePos, dtype=np.float64).reshape(3)
        if not self.trail or np.linalg.norm(eePos - self.trail[-1]) > self.trailMinStep:
            self.trail.append(eePos.copy())
            if len(self.trail) > self.trailMaxPoints:
                self.trail = self.trail[-self.trailMaxPoints:]

        frontierMap = getattr(exploreManager, "frontierMap", None)
        if frontierMap is None:
            return None
        extent = self.gridExtent(frontierMap)
        image = self.coverageImage(frontierMap)

        ax = self.ax
        ax.clear()
        ax.set_facecolor(self.unknownColor)
        ax.imshow(image, origin="lower", extent=extent, interpolation="nearest",
                  vmin=0.0, vmax=1.0, zorder=1)
        ax.plot(
            [extent[0], extent[1], extent[1], extent[0], extent[0]],
            [extent[2], extent[2], extent[3], extent[3], extent[2]],
            color="#00e5ff", linewidth=1.0, linestyle="--", zorder=2,
        )

        path = getattr(manager, "path", None)
        if path is not None and len(path) > 1:
            points = np.asarray(path, dtype=np.float64).reshape(-1, 3)
            ax.plot(points[:, 0], points[:, 1], color="#19ff4d", linewidth=1.4,
                    alpha=0.85, zorder=4)

        tour = getattr(exploreManager, "tour", None)
        if tour is not None:
            ordered = tour.ordered()
            if len(ordered) >= 2:
                positions = np.asarray([viewpoint.position for viewpoint in ordered])
                ax.plot(positions[:, 0], positions[:, 1], color="#00d0ff",
                        linewidth=1.5, alpha=0.9, zorder=4)

        target = getattr(exploreManager, "target", None)
        activeClusterId = target.clusterId if target is not None else None
        clusters = list(getattr(exploreManager, "clusters", []))
        viewpointPoints = []
        for index, cluster in enumerate(clusters):
            color = self.clusterColors[index % len(self.clusterColors)]
            center = np.asarray(cluster.center, dtype=np.float64)
            active = cluster.id == activeClusterId
            ax.scatter([center[0]], [center[1]], s=22 if not active else 80,
                       c=[color], edgecolors="black", linewidths=0.4, zorder=6)
            if active:
                ax.scatter([center[0]], [center[1]], s=170, facecolors="none",
                           edgecolors="#ffe600", linewidths=1.6, zorder=7)
            if len(clusters) <= self.clusterLabelLimit or active:
                ax.annotate(str(cluster.id), (center[0], center[1]),
                            xytext=(4, 4), textcoords="offset points",
                            fontsize=6.5, color=color, zorder=8)
            for viewpoint in cluster.viewpoints:
                viewpointPoints.append(viewpoint.position)

        if viewpointPoints:
            points = np.asarray(viewpointPoints, dtype=np.float64).reshape(-1, 3)
            ax.scatter(points[:, 0], points[:, 1], marker="x", s=24,
                       c="#00ff88", linewidths=1.0, alpha=0.8, zorder=6)
        if target is not None:
            ax.scatter([target.position[0]], [target.position[1]], marker="*",
                       s=240, c="#ffe600", edgecolors="black", linewidths=0.6,
                       zorder=9)

        if len(self.trail) > 1:
            trail = np.asarray(self.trail, dtype=np.float64)
            ax.plot(trail[:, 0], trail[:, 1], color="#2f7bff", linewidth=1.8,
                    alpha=0.95, zorder=3)
        ax.scatter([eePos[0]], [eePos[1]], s=70, c="#ffffff",
                   edgecolors="#2255ff", linewidths=1.5, zorder=10)

        if targetManager is not None:
            for candidate in targetManager.confirmed():
                ax.scatter([candidate.position[0]], [candidate.position[1]], marker="s",
                           s=110, c="#ff2222", edgecolors="white", linewidths=0.8,
                           zorder=11)
                ax.annotate("T{} {:.2f}".format(candidate.id, candidate.confidence),
                            (candidate.position[0], candidate.position[1]),
                            xytext=(5, -11), textcoords="offset points",
                            fontsize=7.0, color="#ff5555", zorder=12)
            for candidate in targetManager.candidates:
                if not candidate.confirmed:
                    ax.scatter([candidate.position[0]], [candidate.position[1]],
                               s=14, c="#ffd166", alpha=0.7, zorder=10)

        if hud:
            ax.text(
                0.012, 0.985, hud, transform=ax.transAxes, va="top", ha="left",
                fontsize=8.5, color="white", family="monospace", linespacing=1.35,
                zorder=20,
                bbox=dict(boxstyle="round,pad=0.32", facecolor="black",
                          edgecolor="none", alpha=0.7),
            )
        ax.set_title("Global exploration map", fontsize=11, color="white")
        ax.set_xlabel("x [m]", color="white")
        ax.set_ylabel("y [m]", color="white")
        ax.set_xlim(extent[0] - 0.4, extent[1] + 0.4)
        ax.set_ylim(extent[2] - 0.4, extent[3] + 0.4)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, color="white", alpha=0.12, linewidth=0.5)
        ax.tick_params(axis="both", colors="white", labelsize=7)
        if self.legendHandles:
            ax.legend(handles=self.legendHandles, loc="upper right", fontsize=7,
                      framealpha=0.75, borderpad=0.4, facecolor="#111111",
                      edgecolor="#444444", labelcolor="white")
        self.fig.canvas.draw()
        rgba = np.asarray(self.fig.canvas.buffer_rgba())
        return np.ascontiguousarray(rgba[:, :, :3])

    def save(self, path):
        if self.fig is None:
            return False
        self.fig.savefig(path, dpi=self.dpi, bbox_inches="tight",
                         facecolor=self.unknownColor)
        return True