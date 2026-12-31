"""Generate parallel-jaw candidates from masked depth, independent of object identity."""

from functools import partial

import numpy as np
from scipy import ndimage

from . import DEFAULT_GEOMETRY_PROFILE, geometry_profile
from .depth_grasp import candidate
from .geometry_search import CLEARANCE_M, SEARCH_STEP_M, plan_geometry
from .grasp import register_grasp_backend


def _rim_candidate(view, pixels, mask, centre):
    """Fit a near-facing planar rim. Never add points to the collision cloud."""
    x, y = np.rint(centre).astype(int)
    if mask[y, x] or not np.isfinite(view.depth[y, x]):
        return None
    holes = ndimage.binary_fill_holes(mask) & ~mask
    if not holes[y, x]:
        return None
    components, _ = ndimage.label(holes)
    hole = components == components[y, x]
    if hole.sum() < 9:
        return None
    # A separate object visible through a gap must not extend the rim.
    parts, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    neighbours = np.unique(parts[ndimage.binary_dilation(hole) & mask])
    if len(neighbours) != 1:
        return None
    pixels = pixels[parts[pixels[:, 1], pixels[:, 0]] == neighbours[0]]
    if len(pixels) < 12:
        return None
    focal = view.intrinsic[[0, 1], [0, 1]]
    principal = view.intrinsic[:2, 2]
    rays = np.column_stack(((pixels - principal) / focal, np.ones(len(pixels))))
    depth = view.depth[pixels[:, 1], pixels[:, 0]]
    points = rays * depth[:, None]
    # Start on the near half to exclude inner sidewalls, then refit on all
    # measured pixels within the original search's measurement margin.
    face = points[depth <= np.median(depth)]
    for _ in range(2):
        origin = face.mean(axis=0)
        _, widths, basis = np.linalg.svd(face - origin, full_matrices=False)
        normal = basis[-1]
        if widths[1] < CLEARANCE_M or abs(normal[2]) < .95:
            return None
        face = points[np.abs((points - origin) @ normal) <= CLEARANCE_M]
        if len(face) * 2 <= len(points):
            return None
    axes = basis[:2].T
    lo, hi = np.quantile((face - origin) @ axes, [.005, .995], axis=0)
    if np.min(hi - lo) <= 2 * SEARCH_STEP_M:
        return None
    point = origin + axes @ ((lo + hi) / 2)
    u, v = np.rint(point[:2] * focal / point[2] + principal).astype(int)
    if not (0 <= v < hole.shape[0] and 0 <= u < hole.shape[1] and hole[v, u]
            and np.isfinite(view.depth[v, u]) and view.depth[v, u] > point[2] + SEARCH_STEP_M):
        return None
    approach = normal if normal[2] > 0 else -normal
    closing = axes[:, 1]
    frame = np.column_stack((approach, closing, np.cross(approach, closing)))
    return np.r_[point, frame.ravel(), 1., hi[1] - lo[1]]


def geometry_candidates(view, foreground, _valid, *, mask=None, diagnostics=None):
    """Historical single anchor for reproducing the V5 pilot."""
    rows, cols = np.nonzero(foreground)
    if len(rows) < 3:
        return []
    pixels = np.c_[cols, rows]
    centre = np.median(pixels, axis=0)
    if mask is not None:
        rim = _rim_candidate(view, pixels, mask, centre)
        if diagnostics is not None:
            diagnostics["geometry_anchor"] = "planar_rim" if rim is not None else "target_pixel"
        if rim is not None:
            return [rim]
    index = np.argmin(np.sum((pixels - centre) ** 2, axis=1))
    col, row = pixels[index]
    z = view.depth[row, col]
    fx, fy = view.intrinsic[0, 0], view.intrinsic[1, 1]
    plane = pixels / [fx, fy] * z
    _, _, directions = np.linalg.svd(plane - plane.mean(axis=0), full_matrices=False)
    closing = directions[-1]
    extent = np.percentile(plane @ closing, [2, 98])
    angle = np.arctan2(-closing[1] * fy, closing[0] * fx)
    return [candidate(view, row, col, angle, extent[1] - extent[0], 1.)]


def observed_candidates(view, foreground, _valid, *, mask, diagnostics):
    """Propose grasp lines on metric cross sections of the visible target.

    The optical axis fixes approach in this planar backend. Cross sections
    along both principal directions let a grasp move off the global centroid.
    No manufactured depth points enter the collision or support evidence.
    """
    rows, cols = np.nonzero(foreground)
    if len(rows) < 6:
        return []
    pixels = np.column_stack((cols, rows))
    depth = view.depth[rows, cols]
    xy = (pixels - view.intrinsic[:2, 2]) / view.intrinsic[[0, 1], [0, 1]] * depth[:, None]
    _, widths, basis = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)
    if widths[-1] <= CLEARANCE_M:
        return []
    anchors, kinds = [], []
    rim = _rim_candidate(view, pixels, mask, np.median(pixels, axis=0))
    if rim is not None:
        anchors.append(rim)
        kinds.append("planar_rim")
    for closing, tangent in (basis[::-1], basis):
        cross, along = xy @ closing, xy @ tangent
        # Three spatial sections, independent of pixel density along a surface.
        lo, hi = np.quantile(along, [.02, .98])
        for fraction in (.5, .25, .75):
            at = lo + fraction * (hi - lo)
            strip = np.abs(along - at) <= SEARCH_STEP_M
            if strip.sum() < 6:
                continue
            left, right = np.quantile(cross[strip], [.02, .98])
            if right - left <= 2 * CLEARANCE_M:
                continue
            centre = closing * ((left + right) / 2) + tangent * at
            # A narrow central support patch supplies depth. Large gaps only
            # get the independently verified planar-rim candidate above.
            near = np.linalg.norm(xy - centre, axis=1) <= SEARCH_STEP_M
            if not near.any():
                continue
            point = np.r_[centre, np.median(depth[near])]
            axis = np.r_[closing, 0.]
            approach = np.array([0., 0., 1.])
            frame = np.column_stack((approach, axis, np.cross(approach, axis)))
            if any(np.linalg.norm(row[:3]-point) <= CLEARANCE_M
                   and abs(row[3:12].reshape(3, 3)[:, 1] @ axis) > .999 for row in anchors):
                continue
            anchors.append(np.r_[point, frame.ravel(), 1., right - left])
            kinds.append("visible_section")
    diagnostics["anchor_sources"] = kinds
    return anchors


def register(registry, name, options, device, seed):
    profile = geometry_profile(options)
    generate = observed_candidates if profile == DEFAULT_GEOMETRY_PROFILE else geometry_candidates
    register_grasp_backend(registry, name, "Point-cloud and calibrated-gripper insertion search.",
                           partial(plan_geometry, generate=generate, profile=profile))
