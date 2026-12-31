"""Single-view side grasp for a level X650 wrist, +X approach and ±Y closure.

The fitted centre guides pad placement. Contact support comes from visible
points for cans and fruit, or from the public CAD width of a recognized lamp
housing. The collision checks use the untrimmed points in all three cases.
"""

import numpy as np

from ..tools.backends import geometry_search as geometry
from .evidence import DepthEvidence, _in_camera
from .wrist_geometry import _reading, _wrist_shell, calibrated_hand
from .side_plan import CAN_RAISE


CLEARANCE = geometry.CLEARANCE_M
STEP = geometry.SEARCH_STEP_M
PREGRASP = .14


def _require(ok, reason):
    if not ok:
        raise ValueError("side_vision_"+reason)


def _cylinder(points):
    """Algebraic circle on the sidewall, excluding the end rims from the fit."""
    low, high = np.quantile(points[:, 2], [.005, .995])
    wall = points[(points[:, 2] > low+.2*(high-low)) & (points[:, 2] < high-.2*(high-low)), :2]
    _require(len(wall) >= 48, "insufficient_sidewall")
    origin = wall.mean(axis=0)
    xy = wall-origin
    design = np.column_stack((2*xy, np.ones(len(xy))))
    solution, _, rank, _ = np.linalg.lstsq(design, np.sum(xy**2, axis=1), rcond=None)
    _require(rank == 3, "degenerate_sidewall")
    center = origin+solution[:2]
    radius = np.sqrt(max(0., solution[2]+solution[:2] @ solution[:2]))
    residual = np.abs(np.linalg.norm(wall-center, axis=1)-radius)
    _require(radius > STEP and np.median(residual) <= CLEARANCE
             and np.quantile(residual, .95) <= 2*CLEARANCE, "unstable_sidewall")
    _require(center[1]-wall[:, 1].min() > radius-STEP and wall[:, 1].max()-center[1] > radius-STEP,
             "incomplete_sidewall")
    return np.r_[center, (low+high)/2], dict(fit="cylinder", radius_m=float(radius),
            height_m=float(high-low), median_residual_m=float(np.median(residual)))


def _fruit(points):
    """Estimate a convex fruit's centre from a measured, possibly rotated cap."""
    origin = np.median(points, axis=0)
    scale = np.median(np.linalg.norm(points-origin, axis=1))
    _require(scale > STEP, "insufficient_fruit_span")
    p = (points-origin)/scale
    x, y, z = p.T
    design = np.column_stack((x*x, y*y, z*z, 2*x*y, 2*x*z, 2*y*z, 2*p))
    coeff, _, rank, singular = np.linalg.lstsq(design, np.ones(len(points)), rcond=None)
    _require(rank == 9 and singular[-1] > 1.e-4*singular[0], "degenerate_fruit")
    a, b, c, d, e, f = coeff[:6]
    q = np.array([[a, d, e], [d, b, f], [e, f, c]])
    eig = np.linalg.eigvalsh(q)
    _require(eig[0] > 0 and eig[-1] < 6.25*eig[0], "nonconvex_fruit_fit")
    shift = -np.linalg.solve(q, coeff[6:])
    center = origin + scale*shift
    shape = q / (1.+shift @ q @ shift)
    relative = p-shift
    normalized = np.sqrt(np.sum((relative @ shape)*relative, axis=1))
    _require(normalized.min() > 0., "unstable_fruit_fit")
    residual = np.abs(1.-1./normalized) * np.linalg.norm(relative, axis=1)*scale
    extent = np.sqrt(np.diag(np.linalg.inv(shape))) * scale
    _require(np.median(residual) <= CLEARANCE and np.quantile(residual, .95) <= STEP,
             "unstable_fruit_fit")
    # Do not extrapolate a centre from one lobe or a sliver at the image edge.
    low, high = np.quantile(points, [.005, .995], axis=0)
    _require(np.all(center[1:]-low[1:] >= .7*extent[1:])
             and np.all(high[1:]-center[1:] >= .7*extent[1:])
             and center[0]-low[0] >= .7*extent[0], "incomplete_fruit")
    return center, dict(fit="ellipsoid", half_extents_m=extent.tolist(),
                        median_residual_m=float(np.median(residual)))


def _check(reading, hand, center, *, known_lamp_width=None, pregrasp=PREGRASP,
           extraction=((-.14, 0., 0.),)):
    """Check measured obstacles during alignment, insertion, closure and backout."""
    camera = reading.view
    points = reading.scene[reading.keep] @ camera.optical_to_local.T + camera.origin-center
    target = reading.target[reading.keep]
    # All calibrated boxes are tip-relative. The side TCP is at the pad midpoint.
    boxes = np.concatenate((hand.fingers_open, hand.palm[None], hand.wrist[None])) + hand.tip_offset
    start = reading.tcp[:3, 3]-center
    pre = np.array([-pregrasp, 0., 0.])
    _require(start[0] < -pregrasp, "insufficient_standoff")
    # Conservative enclosing boxes span the initial alignment and level entry.
    # Include the measured discrepancy from the nominal level orientation.
    angular = np.linalg.norm(reading.tcp[:3, :3]-np.eye(3), ord=2)
    pad = np.linalg.norm(boxes, axis=2).max(axis=1)[:, None]*angular
    align = boxes.copy()
    align[:, 0] += np.minimum(start, pre)-pad
    align[:, 1] += np.maximum(start, pre)+pad
    entry = boxes.copy()
    entry[:, 0] += pre
    _require(not geometry._hits(points, align), "alignment_collision")
    _require(not geometry._hits(points, entry), "entry_collision")
    fingers = boxes[:2]
    gap = np.array([fingers[0, 0], fingers[1, 1]])
    gap[:, 1] = [fingers[0, 1, 1], fingers[1, 0, 1]]
    if known_lamp_width is None:
        contacts = points[target & geometry._inside(points, gap)]
        support = geometry._bilateral_support(contacts, gap)
        _require(support is not None, "insufficient_bilateral_support")
        width, pairs = support
        source = "measured_bilateral"
    else:
        # A frontal view reveals both shoulders, but the actual pad contact
        # faces are hidden behind them. CAD supplies their span only.
        width, pairs = known_lamp_width, None
        source = "known_lamp_cad"
    _require(hand.aperture(-1.)+2*CLEARANCE < width < hand.aperture(1.)-2*CLEARANCE,
             "unsupported_width")
    # The servo commands full closure. Sweep to both mechanical stops against
    # non-target points, without assuming that contact will stop the fingers.
    closed = hand.fingers_closed + hand.tip_offset
    sweep = np.stack((np.minimum(fingers[:, 0], closed[:, 0]),
                      np.maximum(fingers[:, 1], closed[:, 1])), axis=1)
    _require(not geometry._hits(points[~target], sweep), "closing_collision")
    # Treat offsets as waypoints relative to the pickup. Check each segment
    # separately so that a short unseating lift precedes horizontal extraction.
    previous = np.zeros(3)
    carried = np.concatenate((sweep, boxes[2:]))
    for offset in extraction:
        swept = carried.copy()
        swept[:, 0] += np.minimum(previous, offset)
        swept[:, 1] += np.maximum(previous, offset)
        _require(not geometry._hits(points[~target], swept), "withdrawal_collision")
        previous = offset
    # Require every grid ray through both final open fingers to be clear. A
    # point cloud alone cannot distinguish unobserved space from free space.
    front = np.array([fingers[:, 0, 0].min(), 0., 0.])
    grid = np.vstack(list(geometry._distal_samples(center+front, np.eye(3), fingers-front)))
    visible = DepthEvidence(reading, None, "flat", np.eye(3))(_in_camera(reading, grid))
    _require(visible["state"] == "observed_clear", f"unknown_finger_volume: {visible}")
    return dict(contact_span_m=width, support_source=source, bilateral_pairs=pairs,
                finger_evidence=visible,
                clearance_m=CLEARANCE, sample_step_m=STEP, pregrasp_m=pregrasp,
                observed_sweeps=["align", "open_entry", "closing", "finger_withdrawal"],
                unverified=["hidden_surfaces", "proximal_free_space", "carried_object_sweep",
                            "arm_and_airframe", "physical_contact"])


def evaluate(model, frame, *, shape, lamp_motion=None, can_fit=None, can_offset=(0., 0., CAN_RAISE)):
    """Return the proposed pad midpoint in world metres, or refuse before closure."""
    _require(shape in ("can", "fruit", "lamp"), "unsupported_shape")
    _require(lamp_motion is None or (shape == "lamp" and lamp_motion in ("lift", "unseat")),
             "unsupported_lamp_motion")
    hand = calibrated_hand(model)
    try:
        reading = _reading(model, hand, frame["depth"], frame["mask"], frame["K"],
                           frame["camera_to_world"], evidence=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"side_vision_invalid_frame: {exc}") from exc
    _require(not reading.clipped, "truncated_target")
    points = reading.points
    _require(len(points) >= max(48, .8*reading.mask.sum()), "insufficient_samples")
    known_lamp_width = None
    if shape == "lamp":
        from . import lamp_vision
        estimate = lamp_vision.evaluate(model, frame)
        fitted, known_lamp_width = estimate["center"], estimate["width"]
        details = dict(fit="known_lamp_cad", localization=estimate["diagnostics"])
    else:
        fitted, details = (can_fit or _cylinder)(points) if shape == "can" else _fruit(points)
    center = fitted.copy()
    if shape == "can":
        center += can_offset
    wrist_removed = _wrist_shell(model, reading)
    motion = {}
    if shape == "can":
        motion = dict(extraction=((0., 0., .14),))
    elif lamp_motion == "lift":
        motion = dict(pregrasp=.12, extraction=((0., 0., .14),))
    elif lamp_motion == "unseat":
        motion = dict(pregrasp=.12, extraction=((0., 0., .003), (-.16, 0., .003)))
    checked = _check(reading, hand, center, known_lamp_width=known_lamp_width, **motion)
    if motion:
        checked.update(extraction_offsets_m=[list(p) for p in motion["extraction"]])
    if lamp_motion:
        checked.update(lamp_motion=lamp_motion)
    diagnostics = dict(**details, **checked, surface_samples=len(points), fitted_center_m=fitted.tolist(),
                       vertical_offset_m=float(center[2]-fitted[2]),
                       self_gripper_points_removed=int((~reading.keep).sum()), wrist_shell_removed=wrist_removed)
    return dict(center=center, yaw=0., width=checked["contact_span_m"], diagnostics=diagnostics)
