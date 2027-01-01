"""Resolve a public RGB point into a single measured depth region.

Inputs are the camera, including measured gravity orientation, a point and
the open gripper span. No absolute position, instance, type, stage history
or grasp feasibility is used for region selection. Distances are in metres.
"""
from hashlib import sha256

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from . import point_object, point_region

PROTOCOL = "point_depth_consensus_and_support"
CAMERA = frozenset(("rgb", "depth", "K", "camera_to_world"))


def _component(z, valid, x, y, jump):
    """Connected pixels with pairwise depth differences below a scale.

    Odd lattice sites are edges. Closing an edge leaves both endpoint
    pixels available, including samples at the object's outer silhouette.
    """
    if not valid[y, x]:
        return np.zeros_like(valid)
    h, w = z.shape
    graph = np.zeros((2*h-1, 2*w-1), bool)
    graph[::2, ::2] = valid
    graph[::2, 1::2] = valid[:, :-1] & valid[:, 1:] & (abs(np.diff(z, axis=1)) < jump)
    graph[1::2, ::2] = valid[:-1] & valid[1:] & (abs(np.diff(z, axis=0)) < jump)
    ids = label(graph)[0][::2, ::2]
    return ids == ids[y, x]


def _support_filter(z, valid, K, vertical, x, y, span, step):
    """Remove a locally measured horizontal support below the clicked point.

    Use only the direction of gravity. The camera translation cancels.
    Look for locally flat samples before estimating a dominant elevation.
    """
    rows, cols = np.arange(z.shape[0])[:, None], np.arange(z.shape[1])
    up = z*((cols-K[0, 2])/K[0, 0]*vertical[0] +
            (rows-K[1, 2])/K[1, 1]*vertical[1]+vertical[2])
    flat = np.zeros_like(valid)
    neighbours = (up[1:-1, :-2], up[1:-1, 2:], up[2:, 1:-1], up[:-2, 1:-1])
    flat[1:-1, 1:-1] = np.maximum.reduce([abs(v-up[1:-1, 1:-1]) for v in neighbours]) < .00025
    nearby = valid & ((rows-y)**2+(cols-x)**2 < (2.5*span/step)**2)
    delta = up[y, x]-up
    evidence = up[nearby & flat & (delta > .005) & (delta < 2.5*span)]
    if len(evidence) <= 160:
        return valid
    centres, counts = np.unique(np.round(evidence/.001).astype(int), return_counts=True)
    if counts.max() < 120:
        return valid
    peak = centres[np.argmax(counts)]*.001
    support = np.median(evidence[abs(evidence-peak) < .0008])
    return valid & (up > support+.0006)


def _body(z, wide, region, x, y, radius, limit):
    """Separate a component across narrow bridges, retaining its measured rim."""
    core = distance_transform_edt(region) > radius
    if not core.any():
        return None
    ids = label(core)[0]
    yi, xi = y, x
    if not core[y, x]:
        dist, nearest = distance_transform_edt(~core, return_indices=True)
        if dist[y, x] > radius+1:
            return None
        yi, xi = nearest[:, y, x]
    # Expand to the observed silhouette. No invented depth, hole filling,
    # axis-aligned crop or deletion of background points in the depth image.
    near = distance_transform_edt(ids != ids[yi, xi]) <= radius+2.
    return _component(z, wide & near, x, y, limit)


def _compact(mask, z, x, y, step, span):
    if mask is None or not mask[y, x]:
        return False
    j, i = np.nonzero(mask)
    if len(i) < 24:
        return False
    width, height = np.ptp(i)+1, np.ptp(j)+1
    return (max(width, height)*step < 2.5*span and np.ptp(z[mask]) <= 2.2*span
            and len(j) > width*height*.20)


def _separated(z, valid, x, y, step, span, radius):
    """Preserve an isolated object even when one of its own flats looks like a support.

    Two depth-edge scales must agree on the same compact component. A narrow
    bridge into a second body or an image boundary does not provide this evidence.
    """
    region = _component(z, valid, x, y, 12.*step)
    if (not _compact(region, z, x, y, step, span)
            or region[[0, -1]].any() or region[:, [0, -1]].any()):
        return None
    wide = _component(z, valid, x, y, 16.*step)
    if np.count_nonzero(wide & ~region) > .01*region.sum():
        return None
    body = _body(z, wide, region, x, y, radius, 16.*step)
    if body is None or np.count_nonzero(region & ~body) >= .06*region.sum():
        return None
    return region


def segment(sensor, xy, *, opening):
    if set(sensor) != CAMERA or not np.isfinite(opening) or not 0. < opening < 1.:
        raise ValueError("Expected camera arrays and the calibrated open span")
    rgb, z, k, pose = (np.asarray(sensor[key]) for key in ("rgb", "depth", "K", "camera_to_world"))
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0., 0., 0., 1.])
            or not np.allclose(pose[:3, :3].T@pose[:3, :3], np.eye(3), atol=1.e-5)
            or np.linalg.det(pose[:3, :3]) <= 0.):
        raise ValueError("Invalid camera pose")
    # This step also validates intrinsics, array dimensions, RGB and pixel.
    plane = point_region.segment(rgb, z, k, xy)
    empty = np.zeros(z.shape, bool)
    x, y = map(int, xy)
    if not (0 <= x < z.shape[1] and 0 <= y < z.shape[0] and .10 < z[y, x] < 3.):
        return empty
    step = float(z[y, x])/min(k[0, 0], k[1, 1])
    if _compact(plane, z, x, y, step, opening):
        return plane
    valid = np.isfinite(z) & (z > 0.)
    z = np.where(valid, z, 0.).astype(float)
    radius = max(2., .10*opening/step)
    separated = _separated(z, valid, x, y, step, opening, radius)
    if separated is not None:
        return separated
    keep = _support_filter(z, valid, k, pose[2, :3], x, y, opening, step)
    limit = 24.*step
    wide = _component(z, keep, x, y, limit)
    # A broad outline can include contacts and thin appendages. Keep
    # an intact compact object when the narrow-bridge test barely alters it.
    for ratio in (24., 16.):
        raw = wide if ratio == 24. else _component(z, keep, x, y, ratio*step)
        if not _compact(raw, z, x, y, step, opening):
            continue
        body = _body(z, wide, raw, x, y, radius, limit)
        if body is None or np.count_nonzero(raw & ~body) < .06*raw.sum():
            return raw
    # A stronger depth edge separates a smooth core from a touching surface.
    for ratio in (2., 4., 24.):
        raw = wide if ratio == 24. else _component(z, keep, x, y, ratio*step)
        body = _body(z, wide, raw, x, y, radius, limit)
        if _compact(body, z, x, y, step, opening):
            return body
    return empty


def predict(sensor, raw, opening):
    """One frozen answer produces at most one region, even when grasping fails."""
    if set(sensor) != CAMERA or not isinstance(raw, str):
        raise ValueError("Unexpected pointing inputs")
    z = sensor["depth"]
    status, xy = point_object.parse(raw, *z.shape[::-1])
    mask = np.zeros(z.shape, bool) if xy is None else segment(sensor, xy, opening=opening)
    return dict(sensor, mask=mask), dict(
        status=status, pixel=xy, raw=raw, method=PROTOCOL, pixels=int(mask.sum()),
        region_sha256=sha256(np.ascontiguousarray(mask).tobytes()).hexdigest())
