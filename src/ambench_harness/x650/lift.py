"""Scripted X650 contact diagnostic with an I1-sized free block, no task score."""
import numpy as np

from .targets import base_for_pad_center

ARM = np.array([-.4363, .4363, -np.pi/2])
CENTER = np.array([.546, 0., .85])  # settled block centre, before loading
SIZE = (.072, .045, .048)
MASS = .08
SECONDS = 10.
_HOME = np.array([0., 0., 1.2])
_OFFSET = np.array([0., 0., .005])


def _blend(t, start, end):
    """Quintic interpolation, stationary at either endpoint."""
    u = min(1., max(0., (t - start) / (end - start)))
    return u**3 * (10. + u * (6.*u - 15.))


def reference(t, model):
    """Nominal base XYZ and travel per finger. No simulated object feedback."""
    pickup = base_for_pad_center(model, CENTER + _OFFSET, yaw=0., arm=ARM)
    base = _HOME + _blend(t, 1., 3.) * (pickup - _HOME)
    grip = .031 - .019 * _blend(t, 4.4, 4.9)
    base[2] += .18 * _blend(t, 5.3, 7.5)
    return base, grip


def score(trace):
    """Evaluate simultaneous height, bilateral opening and TCP proximity over 0.5 s.

    Input columns are time, stock XYZ, measured TCP XYZ and both finger travels.
    The gap and relative position are geometric evidence, not force measurements.
    """
    a = np.asarray(trace, dtype=float)
    if a.ndim != 2 or a.shape[1] != 9 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Expected a finite N x 9 lift trace")
    t = a[:, 0]
    if abs(t[0]) > 1.e-6 or t[-1] < SECONDS - .01 or not np.allclose(np.diff(t), 1./120., atol=1.e-6):
        raise ValueError("Expected a complete, uninterrupted 120 Hz simulation trace")
    # Include the boundary sample, giving 60 full time intervals at 120 Hz.
    tail = a[-61:]
    settled = np.linalg.norm(a[(t >= .5) & (t < 1.), 1:4] - CENTER, axis=1)
    height = tail[:, 3] - CENTER[2]
    rel = tail[:, 4:7] - tail[:, 1:4]
    tcp_error = np.linalg.norm(rel - _OFFSET, axis=1)
    spread = np.linalg.norm(np.ptp(rel, axis=0))
    # The two pad faces remain 1.4 mm apart at zero travel in both supplied URDFs.
    gap = .0014 + tail[:, 7] + tail[:, 8]
    asymmetry = np.abs(tail[:, 7] - tail[:, 8])
    checks = dict(
        stock_initially_settled=bool(settled.max() <= .005),
        lift_held=bool(height.min() > .060 + 1.e-9),
        grip_matches_stock=bool(np.max(np.abs(gap - SIZE[1])) <= .004 and asymmetry.max() <= .004),
        tcp_near_stock=bool(tcp_error.max() <= .020 and np.max(np.abs(rel[:, 1])) <= .005),
        tcp_stock_stable=bool(spread <= .005),
    )
    return dict(lift_passed=all(checks.values()), **checks,
                lift_min_mm=float(height.min()*1000), lift_peak_mm=float((a[:, 3].max()-CENTER[2])*1000),
                lift_gap_min_mm=float(gap.min()*1000), lift_gap_max_mm=float(gap.max()*1000),
                lift_asymmetry_max_mm=float(asymmetry.max()*1000),
                lift_tcp_error_max_mm=float(tcp_error.max()*1000),
                lift_relative_spread_mm=float(spread*1000))
