"""Local target models and depth registration for the approach comparisons."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from amg.active_grasp.vision import outside_robot


APPROACH_METHODS = ("baseline", "rgbd_icp", "active_view", "multiview")


@dataclass(frozen=True)
class TargetModel:
    points: np.ndarray
    scale: float
    spacing: float
    views: int = 1
    parallax_deg: float | None = None


def target_model(confirmed, previous=None):
    """Use the verified view, optionally fusing consistent overlapping RGB-D surfaces."""
    if confirmed.foreground is None or len(confirmed.foreground) < 8:
        return None
    points = np.unique(confirmed.foreground, axis=0)
    scale = min(confirmed.width, confirmed.height)
    if len(points) < 8 or scale <= 0:
        return None
    tree = cKDTree(points)
    spacing = float(np.median(tree.query(points, k=2)[0][:, 1]))
    model = TargetModel(points, scale, max(spacing, 0.0005))
    if previous is None or previous.foreground is None:
        return model

    a, b = confirmed.origin - confirmed.center, previous.origin - confirmed.center
    length = np.linalg.norm(a) * np.linalg.norm(b)
    if length <= 1e-8:
        return model
    parallax = float(np.rad2deg(np.arccos(np.clip(a @ b / length, -1, 1))))
    center_gap = np.linalg.norm(previous.center - confirmed.center)
    if parallax < 12 or center_gap > 0.35 * scale:
        return replace(model, parallax_deg=parallax)

    extent = np.array([0.80 * confirmed.width, 0.80 * confirmed.width, 0.65 * confirmed.height])
    old = previous.foreground[np.all(np.abs(previous.foreground - confirmed.center) <= extent, axis=1)]
    overlap_radius = np.clip(3 * model.spacing, 0.12 * scale, 0.35 * scale)
    if len(old) < 8:
        return replace(model, parallax_deg=parallax)
    old_overlap = np.count_nonzero(tree.query(old)[0] <= overlap_radius)
    new_overlap = np.count_nonzero(cKDTree(old).query(points)[0] <= overlap_radius)
    if old_overlap < max(8, 0.20 * len(old)) or new_overlap < max(8, 0.20 * len(points)):
        return replace(model, parallax_deg=parallax)
    # Keep original measured points for collision checks. The occupied voxels
    # only avoid oversampling the older view in overlaps.
    merged = np.vstack((points, old))
    _, unique = np.unique(np.floor(merged / model.spacing), axis=0, return_index=True)
    return replace(model, points=merged[unique], views=2, parallax_deg=parallax)


@dataclass(frozen=True)
class DepthFit:
    in_frame: float = 0.0
    projected: int = 0
    robot_blocked: int = 0
    other_blocked: int = 0
    free: int = 0
    matches: int = 0
    rank: int = 0
    rms: float | None = None
    translation: np.ndarray | None = None
    surface: np.ndarray | None = None

    @property
    def target_absent(self):
        return self.in_frame >= 0.65 and self.projected >= 12 and self.free >= 0.65 * self.projected

    @property
    def self_occluded(self):
        return (self.in_frame >= 0.70 and self.projected >= 8
                and self.robot_blocked >= 0.55 * self.projected
                and self.other_blocked + self.free <= 0.20 * self.projected)

    def diagnostics(self):
        return {"in_frame": round(self.in_frame, 3), "projected": self.projected,
                "robot_blocked": self.robot_blocked, "other_blocked": self.other_blocked,
                "free": self.free, "matches": self.matches, "rank": self.rank,
                "rms_mm": None if self.rms is None else round(self.rms * 1000, 2)}


def depth_correspondences(frame, points, model, spheres):
    pixels, z = frame.project(points)
    height, width = frame.depth.shape
    in_view = (np.isfinite(pixels).all(axis=1) & (z > 0.07) & (z < 5.0)
               & (pixels[:, 0] >= 0) & (pixels[:, 0] <= width - 1)
               & (pixels[:, 1] >= 0) & (pixels[:, 1] <= height - 1))
    if not in_view.any():
        return DepthFit(), None

    # Z-buffer the template so an old sample at the back of the object cannot
    # be treated as a missing surface when the front is visible.
    indexes = np.flatnonzero(in_view)
    near_first = indexes[np.argsort(z[indexes], kind="stable")]
    rounded = np.rint(pixels[near_first]).astype(int)
    keys = rounded[:, 1] * width + rounded[:, 0]
    _, first = np.unique(keys, return_index=True)
    cols, rows = rounded[first].T
    anchors = near_first[first]
    depth = frame.depth[rows, cols]
    valid = np.isfinite(depth) & (depth > 0.07) & (depth < 5.0)
    evidence = DepthFit(float(in_view.mean()), len(anchors))
    if not valid.any():
        return evidence, None

    rows, cols, anchors, depth = rows[valid], cols[valid], anchors[valid], depth[valid]
    hits = frame.backproject(rows, cols, depth)
    scene = outside_robot(hits, spheres)
    pixel = np.median(z[anchors]) / min(frame.intrinsics[0, 0], frame.intrinsics[1, 1])
    gate = float(min(0.50 * model.scale, max(0.22 * model.scale, 3 * model.spacing, 3 * pixel)))
    delta = depth - z[anchors]
    closer = delta < -1.5 * gate
    evidence = replace(evidence, robot_blocked=int((~scene & closer).sum()),
                       other_blocked=int((scene & closer).sum()), free=int((scene & (delta > 1.5 * gate)).sum()))
    inside = (rows > 0) & (rows < height - 1) & (cols > 0) & (cols < width - 1)
    close = scene & inside & (np.linalg.norm(hits - points[anchors], axis=1) <= gate)
    rows, cols, anchors, hits, depth = rows[close], cols[close], anchors[close], hits[close], depth[close]
    if len(hits) < 8:
        return evidence, None

    # Take normal differences only across continuous parts of the live surface.
    adjacent = ((rows, cols - 1), (rows, cols + 1), (rows - 1, cols), (rows + 1, cols))
    neighbour_depths = [frame.depth[r, c] for r, c in adjacent]
    smooth = np.all(np.abs(np.asarray(neighbour_depths) - depth) < gate, axis=0)
    left, right, up, down = (frame.backproject(r, c, d) for (r, c), d in zip(adjacent, neighbour_depths))
    normals = np.cross(right - left, down - up)
    lengths = np.linalg.norm(normals, axis=1)
    keep = smooth & (lengths > 1e-9)
    return evidence, (rows[keep], cols[keep], points[anchors[keep]], hits[keep],
                      normals[keep] / lengths[keep, None], gate, pixel)


def register_depth(frame, model, spheres):
    """Trimmed projective point-to-plane ICP for a small translation.

    The grasp planner keeps the original pose orientation. Least squares only
    moves along directions supported by the observed surface normals.
    """
    if frame is None or model is None:
        return DepthFit()
    translation = np.zeros(3)
    initial = None
    for _ in range(6):
        evidence, pairs = depth_correspondences(frame, model.points + translation, model, spheres)
        if initial is None:
            initial = evidence
        if pairs is None or initial.target_absent:
            return initial
        rows, cols, anchors, hits, normals, gate, pixel = pairs
        if (len(hits) < max(8, 0.20 * evidence.projected) or min(np.ptp(rows), np.ptp(cols)) < 2
                or evidence.free + evidence.other_blocked > 0.35 * evidence.projected):
            return initial
        residuals = np.einsum("ij,ij->i", normals, hits - anchors)
        count = max(8, int(np.ceil(0.8 * len(hits))))
        order = np.argsort(np.abs(residuals))[:count]
        jacobian, error = normals[order], residuals[order]
        step, _, rank, _ = np.linalg.lstsq(jacobian, error, rcond=0.20)
        translation = translation + step
        if np.linalg.norm(translation) > 0.35 * model.scale:
            return initial
        rms = float(np.sqrt(np.mean((error - jacobian @ step) ** 2)))
        if rank > 0 and rms <= 0.45 * gate and np.linalg.norm(step) <= max(0.20 * pixel, 0.00025):
            return replace(evidence, matches=len(hits), rank=int(rank), rms=rms,
                           translation=translation, surface=hits[order])
    return initial


def unobstructed_rays(origin, points, spheres):
    """Check camera rays against the robot, ignoring the camera's mounting envelope."""
    rays = points - origin
    length_sq = np.einsum("ij,ij->i", rays, rays)
    clear = length_sq > 1e-8
    for sphere in spheres:
        offset = sphere[:3] - origin
        radius = sphere[3]
        if offset @ offset <= radius ** 2:
            continue
        t = np.clip((rays @ offset) / np.maximum(length_sq, 1e-8), 0.0, 1.0)
        distance_sq = np.sum((t[:, None] * rays - offset) ** 2, axis=1)
        clear &= distance_sq >= radius ** 2
    return clear
