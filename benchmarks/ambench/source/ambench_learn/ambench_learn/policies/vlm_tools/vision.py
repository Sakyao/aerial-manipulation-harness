# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Geometry measured from the original AM-Bench cameras."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class View:
    """RGB-D frame and optical camera-to-environment transform."""

    rgb: np.ndarray
    depth: np.ndarray
    intrinsic: np.ndarray
    origin: np.ndarray
    optical_to_local: np.ndarray


@dataclass(frozen=True)
class Landmark:
    """Low-order geometry fitted to a VLM box in one camera."""

    point: np.ndarray
    normal: np.ndarray
    axis: np.ndarray
    ends: np.ndarray
    image_right: np.ndarray
    image_down: np.ndarray
    camera: str
    box: tuple[int, int, int, int]


def measure(view: View, bounds: list, camera: str) -> Landmark | None:
    """Back-project the coherent part of a proposed box and fit its surface."""
    box = np.asarray(bounds, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        return None
    x0, y0, x1, y1 = np.rint(box).astype(int).tolist()
    height, width = view.depth.shape
    if min(x0, y0) <= 2 or x1 >= width - 3 or y1 >= height - 3:
        return None
    if min(x1 - x0, y1 - y0) < 6:
        return None

    u, v = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    depth = view.depth[v, u]
    valid = np.isfinite(depth) & (depth > 0.06) & (depth < 10.0)
    middle = (np.abs(u - (x0 + x1) / 2) <= 0.26 * (x1 - x0)) & (np.abs(v - (y0 + y1) / 2) <= 0.26 * (y1 - y0)) & valid
    if np.count_nonzero(middle) < 9:
        return None
    anchor = np.percentile(depth[middle], 40)
    selected = valid & (np.abs(depth - anchor) <= max(0.040, 0.06 * anchor))
    local = _back_project(view, u[selected], v[selected], depth[selected])
    center = local[middle[selected]]
    if len(center) < 9:
        return None
    point = np.median(center, axis=0)
    _, spread, basis = np.linalg.svd(local - local.mean(axis=0), full_matrices=False)
    ray = view.origin - point
    ray /= np.linalg.norm(ray)
    normal = basis[-1] if spread[1] >= 1.6 * spread[-1] else ray
    normal = normal if normal @ ray >= 0.0 else -normal
    if normal @ ray < 0.38:
        normal = ray
    axis = basis[0] - (basis[0] @ normal) * normal
    if np.linalg.norm(axis) < 1e-6:
        return None
    axis /= np.linalg.norm(axis)
    endpoints = np.percentile((local - point) @ axis, [3, 97])
    return Landmark(
        point,
        normal,
        axis,
        point + endpoints[:, None] * axis,
        view.optical_to_local[:, 0],
        view.optical_to_local[:, 1],
        camera,
        (x0, y0, x1, y1),
    )


def _back_project(view: View, u: np.ndarray, v: np.ndarray, z: np.ndarray) -> np.ndarray:
    intrinsic = view.intrinsic
    optical = np.column_stack(
        ((u - intrinsic[0, 2]) * z / intrinsic[0, 0], (v - intrinsic[1, 2]) * z / intrinsic[1, 1], z)
    )
    return optical @ view.optical_to_local.T + view.origin
