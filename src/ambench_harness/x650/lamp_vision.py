"""Front-view localization of the known lamp type, using masked wrist depth alone."""
import numpy as np
from scipy.optimize import least_squares

from .model import GRIPPER_JOINTS

# Public module dimensions in metres, in the horizontal +X installation frame.
LENS_RADIUS = .019
LENS_TO_GRIP = .024
HALF_BODY = np.array([.021, .022, .021])


def _cloud(frame):
    try:
        depth = np.asarray(frame["depth"], float)
        mask = np.asarray(frame["mask"], bool)
        k = np.asarray(frame["K"], float)
        pose = np.asarray(frame["camera_to_world"], float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("lamp_invalid_observation") from exc
    if (depth.ndim != 2 or depth.shape != mask.shape or not mask.any()
            or k.shape != (3, 3) or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[[0, 1], [1, 0]], 0.)
            or not np.allclose(k[2], [0., 0., 1.]) or pose.shape != (4, 4)
            or not np.isfinite(pose).all() or not np.allclose(pose[3], [0., 0., 0., 1.])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1.e-5)
            or np.linalg.det(pose[:3, :3]) <= 0):
        raise ValueError("lamp_invalid_observation")
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        raise ValueError("lamp_truncated_mask")
    rows, cols = np.nonzero(mask & np.isfinite(depth) & (depth > 0.))
    if len(rows) < max(80, .8*mask.sum()):
        raise ValueError("lamp_insufficient_depth")
    rays = np.column_stack([cols, rows, np.ones(len(rows))]) @ np.linalg.inv(k).T
    # Fit close to the optical origin for translation-invariant tolerances.
    return (rays*depth[rows, cols, None]) @ pose[:3, :3].T, pose[:3, 3]


def evaluate(model, frame):
    """Return the pad midpoint. Requires a known, forward-facing 44 mm spare type.

    No fixture pose, prior grasp, RGB, task ID or backend state is used. This
    estimates one point, not a collision-free path or the identity of the part.
    """
    points, origin = _cloud(frame)
    # The diffuser projects ahead of both the grip and the bezel. Stay inside
    # its front cap, including any small raised LED lenses.
    front = np.quantile(points[:, 0], .05)
    cap = points[(points[:, 0] > front-.004) & (points[:, 0] < front+.010)]
    if len(cap) < max(48, len(points)*.18):
        raise ValueError("lamp_insufficient_lens")
    guess = np.r_[front+LENS_RADIUS, np.median(cap[:, 1:], axis=0)]

    def residual(center):
        return np.linalg.norm(cap-center, axis=1)-LENS_RADIUS

    fit = least_squares(residual, guess, loss="soft_l1", f_scale=.0004, max_nfev=30)
    error = np.abs(fit.fun)
    keep = error <= .0015
    if (not fit.success or not np.isfinite(fit.x).all() or keep.mean() < .80
            or np.median(error) > .0008):
        raise ValueError("lamp_inconsistent_lens")
    dx, y, z = (cap[keep]-fit.x).T
    radius = np.hypot(y, z)
    arc = radius >= .011
    sectors, _ = np.histogram(np.arctan2(z[arc], y[arc]), 8, (-np.pi, np.pi))
    if (np.count_nonzero(radius < .005) < 4 or sectors.min() < 3
            or np.quantile(dx, .95)-np.quantile(dx, .05) < .005):
        raise ValueError("lamp_occluded_lens")

    center = fit.x + [LENS_TO_GRIP, 0., 0.]
    if center[0] < .90*np.linalg.norm(center):
        raise ValueError("lamp_requires_front_view")
    # A round fruit or a clipped lens alone does not locate both grip faces.
    x, y, z = (points-center).T
    corners = ((np.abs(x+HALF_BODY[0]) <= .002) & (np.abs(y) <= HALF_BODY[1]+.0015)
               & (np.abs(z) <= HALF_BODY[2]+.0015) & (np.hypot(y, z) >= .022))
    counts = [int(np.sum(corners & (y*side > HALF_BODY[1]-.004))) for side in (-1, 1)]
    if min(counts) < 4 or np.sum(corners) < .02*len(points):
        raise ValueError("lamp_missing_housing")
    width = float(HALF_BODY[1]*2)
    aperture = model.opening(model.limits[GRIPPER_JOINTS[0]].upper)
    if aperture < width+.002:
        raise ValueError("lamp_insufficient_aperture")
    diagnostics = dict(method="known_lamp_front_cap", target_points=len(points),
                       lens_inliers=int(keep.sum()), lens_sector_min=int(sectors.min()),
                       lens_median_error_m=float(np.median(error)), shoulder_samples=counts,
                       nominal_pad_margin_m=(aperture-width)/2, approach_checked=False)
    return dict(center=origin+center, yaw=0., width=width, diagnostics=diagnostics)
