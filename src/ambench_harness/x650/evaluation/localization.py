"""Post-flight RGB-D measurement. No actor poses, policy calls or simulator access.

A centroid here means the unweighted mean of observed pixel samples in
the optical frame. It is not a fit of the whole object or its mass center.
"""
from hashlib import sha256

import numpy as np


def surface_error(depth, intrinsics, selected, reference):
    """Return a continuous error in millimetres or an explicit unavailable estimate."""
    z, k = np.asarray(depth), np.asarray(intrinsics, dtype=float)
    masks = tuple(np.asarray(m) for m in (selected, reference))
    if (z.ndim != 2 or k.shape != (3,3) or not np.isfinite(k).all()
            or min(k[0,0], k[1,1]) <= 0 or not np.allclose(k[2], [0.,0.,1.])
            or any(m.shape != z.shape or m.dtype != np.bool_ for m in masks)):
        raise ValueError("Malformed calibrated depth or mask")
    valid = np.isfinite(z) & (z > 0.)
    inverse = np.linalg.inv(k)

    def mean_position(mask):
        v, u = np.nonzero(valid & mask)
        if not len(v):
            return None, 0
        rays = np.column_stack((u, v, np.ones_like(u))) @ inverse.T
        center = (rays*z[v,u,None]).mean(axis=0)
        if not np.isfinite(center).all():
            raise ValueError("Nonfinite visible surface")
        return center, len(v)

    proposal, count = mean_position(masks[0])
    target, judge_count = mean_position(masks[1])
    if target is None:
        raise ValueError("No valid depth on admitted reference mask")
    return dict(region_sha256=sha256(masks[0].tobytes()).hexdigest(), points=count,
                reference_points=judge_count, estimate_m=None if proposal is None else proposal.tolist(),
                reference_m=target.tolist(),
                error_mm=None if proposal is None else float(np.linalg.norm(target-proposal)*1000))
