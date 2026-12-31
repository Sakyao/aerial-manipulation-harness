"""Single-view, transverse alignment for a rigid part with a round grip section.

This estimates a section axis, not the location of a hidden plug. The skill
requires a coaxial assembly and a public insertion direction. No fixture pose,
class name, mesh, object state, controller state or outcome enters the fit.
"""
import numpy as np
from scipy.optimize import least_squares

from .grasp_safety import CLEARANCE, capture_region

METHOD = "observed_round_section_transverse"
MIN_SAMPLES = 48


def fit_section(points, center, approach, closing, width, half_pad):
    """Fit the visible arc within the measured jaw footprint. All values are SI."""
    cloud = np.asarray(points, float)
    center = np.asarray(center, float)
    basis = np.asarray([approach, closing], float)
    if (cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all()
            or center.shape != (3,) or not np.isfinite(center).all()
            or basis.shape != (2, 3) or not np.allclose(basis @ basis.T, np.eye(2), atol=1.e-6)
            or not 0. < width < np.inf or not 0. < half_pad < np.inf):
        raise ValueError("Invalid measured cross-section")
    axis = np.cross(*basis)
    delta = cloud-center
    along = delta @ axis
    patch = np.abs(along) <= half_pad
    sample = delta[patch] @ basis.T
    if (len(sample) < MIN_SAMPLES or np.ptp(along[patch]) < half_pad
            or np.ptp(sample[:, 1]) < width*.75):
        return None

    def residual(x):
        return np.linalg.norm(sample-x[:2], axis=1)-x[2]

    fit = least_squares(residual, (0., 0., width/2), loss="soft_l1",
                        f_scale=CLEARANCE/4, max_nfev=50)
    x, y, radius = fit.x
    error = np.abs(fit.fun)
    inliers = error <= CLEARANCE
    if (not fit.success or not np.isfinite(fit.x).all() or radius <= 0.
            or abs(2*radius-width) > 2*CLEARANCE or np.mean(inliers) < .85
            or np.median(error) > CLEARANCE/2 or np.hypot(x, y) > radius/2
            or abs(y) > 2*CLEARANCE):
        return None
    q = sample[inliers]
    if (q[:, 1].min() > y-.5*radius or q[:, 1].max() < y+.5*radius
            or np.ptp(q[:, 0]) < .2*radius):
        return None
    return dict(axis=axis.tolist(), center_from_tcp_m=(fit.x[:2] @ basis).tolist(),
                radius_m=float(radius), median_error_m=float(np.median(error)),
                samples=len(sample), inlier_fraction=float(np.mean(inliers)))


def estimate(scene, decision):
    info = decision["diagnostics"]
    gap = capture_region(scene.hand)
    return fit_section(scene.target, decision["center"], info["approach_world"], info["closing_world"],
                       decision["width"], min(-gap[0, 2], gap[1, 2]))


def correction(section, insertion_axis):
    """Translate the tool perpendicular to the mating axis, keeping nominal depth."""
    axis = np.asarray(insertion_axis, float)
    if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1.):
        raise ValueError("Expected a unit insertion direction")
    if section is None or abs(np.dot(section["axis"], axis)) < np.cos(np.deg2rad(5.)):
        return None
    offset = np.asarray(section["center_from_tcp_m"], float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Invalid section translation")
    return np.dot(axis, offset)*axis - offset


def observed_correction(robot, image, decision, direction):
    """An optional, single-exposure tool correction for a public coaxial insertion operation.

    The measurement is made before motion. There is no receiver position, target
    name, scene state or post-contact signal in this tool's interface.
    """
    from . import cloud_grasp
    scene = cloud_grasp.measure(robot, cloud_grasp.Observation.capture(image))
    section = estimate(scene, decision)
    shift = correction(section, direction)
    return shift, dict(method=METHOD, fit=section,
                       tool_offset_m=None if shift is None else shift.tolist())
