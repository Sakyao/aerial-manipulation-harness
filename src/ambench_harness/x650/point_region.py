"""Point-prompted depth segmentation for small, isolated objects on a plane.

The RGB image defines the coordinate system of the click. Appearance is not a
classifier here. The only cue is relief relative to a locally visible support.
Touching objects can merge, and a click on a different object can select it.
The result is a proposed visible region, never a grasp or a collision verdict.
"""

import numpy as np
from scipy.ndimage import binary_erosion, label


# Distances in metres. The annulus is projected at the clicked optical depth.
_INNER_RADIUS = 0.055
_OUTER_RADIUS = 0.140
_PLANE_TOL = 0.002
_MIN_SAMPLES = 40


def _support(depth, u, v, samples):
    """Fit 1/Z = a*u + b*v + c to the dominant plane in normalized image rays."""
    y, x = np.nonzero(samples)
    if len(y) < _MIN_SAMPLES:
        return None
    # Evenly subsample in raster order to keep the small least-squares fits cheap.
    index = np.linspace(0, len(y)-1, min(len(y), 1024), dtype=int)
    y, x = y[index], x[index]
    rays = np.column_stack((u[x], v[y], np.ones(len(x))))
    z = depth[y, x]
    inv = 1. / z
    normal = np.array([0., 0., np.median(inv)])
    # Trim the largest residuals, then require a majority within metric tolerance.
    for _ in range(4):
        residual = np.abs(rays @ normal - inv)
        keep = residual <= np.quantile(residual, .60)
        normal, _, rank, _ = np.linalg.lstsq(rays[keep], inv[keep], rcond=None)
        if rank != 3:
            return None
    inside = np.abs(1. - z * (rays @ normal)) <= _PLANE_TOL * np.linalg.norm(normal)
    if inside.mean() < .60:
        return None
    normal, _, rank, _ = np.linalg.lstsq(rays[inside], inv[inside], rcond=None)
    if rank != 3 or not np.isfinite(normal).all() or np.linalg.norm(normal) == 0.:
        return None
    return normal


def segment(rgb, depth, K, pixel_xy):
    """Return a boolean H×W region containing an integer (x, y) wrist pixel.

    Supply raw uint8 RGB, registered floating-point axial depth in metres and
    3×3 pinhole intrinsics. Malformed inputs raise ValueError. An off-image
    click, missing range or insufficient geometric evidence returns no pixels.
    Invalid rays stay empty, even inside the silhouette.
    """
    rgb, depth, K = np.asarray(rgb), np.asarray(depth), np.asarray(K)
    if depth.ndim != 2 or not depth.size or depth.dtype.kind != "f":
        raise ValueError("depth must be a nonempty H×W floating-point image in metres")
    if rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a registered H×W×3 uint8 image")
    if (K.shape != (3, 3) or K.dtype.kind not in "fiu" or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], (0., 0., 1.))
            or not np.allclose(K[[0, 1], [1, 0]], 0.)):
        raise ValueError("K must contain finite pinhole intrinsics without skew")
    if (not isinstance(pixel_xy, (tuple, list, np.ndarray)) or np.shape(pixel_xy) != (2,)
            or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                   for i in pixel_xy)):
        raise ValueError("pixel_xy must be two integer coordinates (x, y)")
    x, y = map(int, pixel_xy)
    h, w = depth.shape
    empty = np.zeros((h, w), dtype=bool)
    valid = np.isfinite(depth) & (depth > 0.)
    if not (0 <= x < w and 0 <= y < h and valid[y, x]):
        return empty

    z = np.where(valid, depth, 0.).astype(float, copy=False)
    u = (np.arange(w, dtype=float) - K[0, 2]) / K[0, 0]
    v = (np.arange(h, dtype=float) - K[1, 2]) / K[1, 1]
    radius2 = ((u - u[x])**2 + (v[:, None] - v[y])**2) * z[y, x]**2
    window = radius2 <= _OUTER_RADIUS**2
    ring = window & (radius2 >= _INNER_RADIUS**2)
    # In a narrow field of view the ring itself may have too few pixels.
    if ring.sum() < _MIN_SAMPLES:
        ring = window
    samples = ring & valid
    if samples.sum() < .5 * ring.sum():
        return empty
    plane = _support(z, u, v, samples)
    if plane is None:
        return empty

    # Use signed point-to-plane distance. A steep visible side can have large
    # axial jumps between pixels, yet remain connected above the same support.
    a, b, c = plane
    projected = a*u + b*v[:, None] + c
    height = (1. - z*projected) / np.linalg.norm(plane)
    raised = valid & (projected > 0.) & (height > _PLANE_TOL)
    if not raised[y, x]:
        return empty
    components, _ = label(raised)  # four neighbours, no bridging gaps or diagonals
    region = components == components[y, x]
    # Reject an oversized component instead of cutting a plausible-looking
    # patch out of it. Keep real image-edge truncation visible to the planner.
    if (region.sum() < 12 or np.any(region & ~window) or np.any(height[region] > _OUTER_RADIUS)
            or not binary_erosion(region).any()):
        return empty
    return region
