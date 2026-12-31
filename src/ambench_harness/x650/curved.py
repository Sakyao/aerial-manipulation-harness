"""Estimate a down-grasp frame from the visible cap of a convex target."""

import numpy as np

from ..tools.backends.geometry_search import CLEARANCE_M, MIN_SIDE_PIXELS, SEARCH_STEP_M


def curved_frame(points, current_tcp):
    """Return a surface anchor, world grasp axes and measured cap inlier count.

    A local quadratic describes the upper surface only. Its stationary point and
    principal curvatures locate the crown and narrow direction under oblique
    viewing. Contact, collision and visibility still use the original depth map.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("geometry_search_invalid_curved_points")
    if len(points) < 48:
        raise ValueError("geometry_search_insufficient_curved_samples")
    tcp = np.asarray(current_tcp, dtype=float)
    if tcp.shape != (4, 4) or not np.isfinite(tcp).all() or np.linalg.norm(tcp[:2, 1]) < 1e-6:
        raise ValueError("geometry_search_invalid_tcp_heading")

    # Remove isolated mask/depth outliers before selecting the upper cap. Its
    # lower fringe has nearly vertical tangents that bias a height-field fit.
    lo, hi = np.quantile(points, [.25, .75], axis=0)
    margin = 1.5 * (hi - lo)
    points = points[np.all((lo - margin <= points) & (points <= hi + margin), axis=1)]
    if len(points) < 48:
        raise ValueError("geometry_search_insufficient_curved_samples")
    cap = points[points[:, 2] >= np.quantile(points[:, 2], .4)]
    origin = cap.mean(axis=0)
    xy = cap[:, :2] - origin[:2]
    scale = np.linalg.norm(xy, axis=1).mean()
    if scale < SEARCH_STEP_M or np.std(cap[:, 2]) < CLEARANCE_M:
        raise ValueError("geometry_search_degenerate_curved_cap")
    x, y = (xy / scale).T
    design = np.column_stack((x**2, 2 * x * y, y**2, x, y, np.ones_like(x)))
    height = cap[:, 2] - origin[2]
    # Refit once without depth spikes. Centre and scale first so that rank and
    # conditioning are independent of where the workcell sits in the world.
    keep = np.ones(len(cap), dtype=bool)
    for step in range(2):
        coeff, _, rank, singular = np.linalg.lstsq(design[keep], height[keep], rcond=None)
        if rank < 6 or singular[-1] < .001 * singular[0]:
            raise ValueError("geometry_search_degenerate_curved_cap")
        residual = height - design @ coeff
        if step == 0:
            error = np.abs(residual - np.median(residual))
            keep = error <= max(CLEARANCE_M, 4 * np.median(error))

    a, b, c, d, e, _ = coeff
    curvature = -np.array([[a, b], [b, c]])
    values, vectors = np.linalg.eigh(curvature)
    if values[0] <= 0:
        raise ValueError("geometry_search_degenerate_curved_cap")
    crown = scale * np.linalg.solve(curvature, [d, e]) / 2
    # In principal coordinates a fixed predicted drop traces a circle. Require
    # actual samples near its centre and around the outer slopes on all sides.
    projected = (xy[keep] - crown) @ vectors * np.sqrt(values) / scale
    drop = np.sum(projected**2, axis=1)
    span = np.quantile(drop, .9)
    core = drop <= .04 * span
    slopes = projected[drop >= .5 * span]
    sectors, _ = np.histogram(np.arctan2(slopes[:, 1], slopes[:, 0]), 8, (-np.pi, np.pi))
    if core.sum() < MIN_SIDE_PIXELS or sectors.min() < MIN_SIDE_PIXELS:
        raise ValueError("geometry_search_occluded_curved_cap")
    if (scale * np.sqrt(span / values[1]) < SEARCH_STEP_M or span < 2 * CLEARANCE_M
            or np.mean(keep) < .75 or np.median(np.abs(residual[keep])) > .15 * span):
        raise ValueError("geometry_search_unstable_curved_fit")

    surface = np.r_[origin[:2] + crown, np.median(cap[keep, 2][core])]
    approach = np.array([0., 0., -1.])
    # A nearly round cap has no reliable preferred yaw. Keep the current one.
    heading = tcp[:2, 1]
    direction = vectors[:, 1] if values[1] > 1.12 * values[0] else heading
    closing = np.r_[direction / np.linalg.norm(direction), 0.]
    if closing[:2] @ heading < 0:
        closing *= -1
    return surface, np.column_stack((approach, closing, np.cross(approach, closing))), int(keep.sum())
