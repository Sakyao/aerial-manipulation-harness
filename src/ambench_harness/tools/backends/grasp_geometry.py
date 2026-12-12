"""Generate a planar grasp from target depth and the narrower object axis."""

from functools import partial

import numpy as np

from .depth_grasp import candidate, register_depth_backend
from .geometry_search import insertion_ranking, plan_geometry
from .grasp import register_grasp_backend


def geometry_candidates(view, foreground, _valid):
    rows, cols = np.nonzero(foreground)
    if len(rows) < 3:
        return []
    pixels = np.c_[cols, rows]
    centre = np.median(pixels, axis=0)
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


def register(registry, name, options, device, seed):
    # Both geometry modes share the centre and closing axis. Only the depth
    # difference ablation uses depth_image_tip through register_depth_backend.
    if name == "geometry":
        ranking = insertion_ranking(options)
        register_grasp_backend(registry, name, "Point-cloud and calibrated-gripper insertion search.",
                               partial(plan_geometry, generate=geometry_candidates, ranking=ranking))
    else:
        register_depth_backend(registry, name, "Geometry with the previous depth-difference insertion.",
                               geometry_candidates, estimate_insertion=True)
