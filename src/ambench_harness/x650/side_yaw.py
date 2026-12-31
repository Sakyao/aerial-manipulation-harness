"""Optional yaw search for a single stationary fruit before closing the hand.

Only a measured, calibrated wrist frame can support a command. A fitted shape
can rule out a pose or request a second view, never certify free space.
"""

from collections import Counter
from copy import copy
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError, cKDTree

from ..tools.backends import geometry_search as geometry
from . import side_vision as side
from .evidence import _in_camera, _rays

MAX_YAW_DEG = 40
PREFERRED_DEG = 25
VIEW_DISTANCE = .33
VIEW_RISE = .055
C = side.CLEARANCE
STEP = side.STEP


def _require(condition, reason):
    if not condition:
        raise ValueError("side_yaw_" + reason)


def _rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _shape(points):
    """Fit a support matrix S so the depth along unit u is sqrt(u.T @ S @ u)."""
    origin = np.mean(points, axis=0)
    scale = np.median(np.linalg.norm(points-origin, axis=1))
    _require(scale > STEP, "insufficient_span")
    p = (points-origin)/scale
    x, y, z = p.T
    matrix = np.column_stack((x*x, y*y, z*z, 2*x*y, 2*x*z, 2*y*z, 2*p))
    fit, _, rank, _ = np.linalg.lstsq(matrix, np.ones(len(points)), rcond=None)
    _require(rank == 9, "unstable_axis")
    a, b, c, d, e, f = fit[:6]
    q = np.array([[a, d, e], [d, b, f], [e, f, c]])
    _require(np.linalg.eigvalsh(q).min() > 0., "unstable_axis")
    shift = -np.linalg.solve(q, fit[6:])
    return origin+scale*shift, scale**2*(1.+shift @ q @ shift)*np.linalg.inv(q)


def _axis(S):
    eig, vec = np.linalg.eigh(S[:2, :2])
    angle = np.arctan2(vec[1, 1], vec[0, 1])
    return (angle+np.pi/2) % np.pi-np.pi/2, np.sqrt(eig[1]/eig[0])


def _contour(sample, initial, matrix):
    """Refine only systematic silhouette errors, keeping all raw points.

    A near-frontal cap alone weakly constrains its hidden longitudinal extent.
    Each silhouette line lifts to a tangent plane through the optical origin.
    """
    view = sample.view
    rows, cols = np.nonzero(sample.mask)
    pixels = np.column_stack((cols, rows))-view.intrinsic[:2, 2]
    try:
        hull = ConvexHull(pixels)
    except QhullError as exc:
        raise ValueError("side_yaw_degenerate_outline") from exc
    # Pixel centres form a smaller hull than the continuous silhouette.
    # Solve A_hull + perimeter*r + pi*r^2 = segmented pixel area.
    extra = len(pixels)-hull.volume
    _require(extra >= 0., "occluded_outline")
    gutter = 2*extra/(hull.area+np.sqrt(hull.area**2+4*np.pi*extra))
    _require(gutter <= np.sqrt(.5), "fragmented_outline")
    angles = np.arange(64)*(2*np.pi/64)
    axes = np.column_stack((np.cos(angles), np.sin(angles)))
    edge = np.max(pixels @ axes.T, axis=0)+gutter
    normal = np.column_stack((axes * view.intrinsic.diagonal()[:2], -edge))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    normal = normal @ view.optical_to_local.T

    def silhouette(center, S):
        return normal @ (center-view.origin)+np.sqrt(np.sum((normal @ S)*normal, axis=1))

    signed = silhouette(initial, matrix)
    bias = float(np.median(signed))
    detail = dict(corrected=False, edge_offset_px=float(gutter), median_signed_error_m=bias)
    if abs(bias) <= C/2 or np.mean(signed*np.sign(bias) > 0.) < .90:
        return initial, matrix, detail
    # Equal RMS weight for the surface and tangent constraints. A triangular
    # factor keeps the support matrix positive definite during optimization.
    tri = np.tril_indices(3)
    initial_params = np.r_[np.zeros(3), np.linalg.cholesky(matrix)[tri]]/C
    weight = np.sqrt(len(sample.points)/len(normal))

    def decode(params):
        L = np.zeros((3, 3))
        L[tri] = params[3:]*C
        return initial+params[:3]*C, L @ L.T

    def residual(params):
        center, S = decode(params)
        relative = sample.points-center
        dual = relative @ np.linalg.inv(S)
        scale = np.sqrt(np.sum(relative*dual, axis=1))
        distance = (scale-1.)*scale/np.maximum(np.linalg.norm(dual, axis=1), 1.e-12)
        return np.r_[distance, weight*silhouette(center, S)]/C

    fit = least_squares(residual, initial_params, loss="soft_l1", f_scale=1., max_nfev=24)
    center, S = decode(fit.x)
    shift = float(np.linalg.norm(center-initial))
    refined = float(np.median(np.abs(silhouette(center, S))))
    radial = sample.points-center
    scale = np.sqrt(np.sum((radial @ np.linalg.inv(S))*radial, axis=1))
    error = np.linalg.norm(radial, axis=1)*np.abs(1.-1./scale)
    _require(fit.success and shift <= STEP and refined < min(C, abs(bias))
             and np.median(error) <= C and np.quantile(error, .95) <= STEP
             and np.linalg.cond(S) < 6.25, "inconsistent_outline")
    detail.update(corrected=True, center_delta_m=(center-initial).tolist(),
                  median_error_m=refined, radial_median_m=float(np.median(error)))
    return center, S, detail


def _overlap(source, other):
    """Compare real surfaces in common rays, excluding occluded back faces."""
    points = source.sample.points
    optical = _in_camera(other.sample, points)
    _, valid, target, _, _, depth = _rays(other.sample, optical)
    common = valid & target & (depth >= optical[:, 2]-2*C)
    count = int(common.sum())
    _require(count >= max(12, .25*min(len(points), len(other.sample.points))), "insufficient_overlap")
    distance = cKDTree(other.sample.points).query(points[common])[0]
    _require(np.median(distance) <= C and np.quantile(distance, .95) <= STEP, "surface_motion")
    return dict(common=count, median_m=float(np.median(distance)), p95_m=float(np.quantile(distance, .95)))


def _observe(model, hand, frame):
    try:
        sample = side._reading(model, hand, frame["depth"], frame["mask"], frame["K"],
                               frame["camera_to_world"], evidence=True)
        yaw = float(np.arctan2(sample.tcp[1, 0], sample.tcp[0, 0]))
        _require(not sample.clipped, "truncated_target")
        _require(len(sample.points) >= max(48, .8*sample.mask.sum()), "insufficient_samples")
        # Apply the existing coverage test relative to the actual camera heading.
        rotation = _rotation(yaw)
        local = (sample.points-sample.tcp[:3, 3]) @ rotation
        center, details = side._fruit(local)
        center = sample.tcp[:3, 3]+rotation @ center
        removed = side._wrist_shell(model, sample)
        _, raw = _shape(sample.points)
        initial = center
        center, S, contour = _contour(sample, initial, raw)
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        if str(exc).startswith("side_yaw_"):
            raise
        raise ValueError("side_yaw_observation: "+str(exc)) from exc
    angle, aspect = _axis(S)
    world = sample.scene[sample.keep] @ sample.view.optical_to_local.T+sample.view.origin
    details.update(observed_yaw_rad=yaw, long_axis_deg=float(np.rad2deg(angle)), contour=contour,
                   aspect=float(aspect), surface_samples=len(sample.points), wrist_shell_removed=removed)
    return SimpleNamespace(sample=sample, center=center, S=S, raw=raw, initial=initial,
                           yaw=yaw, angle=angle, aspect=aspect,
                           world=world, target=sample.target[sample.keep], details=details)


def _stability(obs):
    """Delete one azimuthal sector at a time. This measures sensitivity, not accuracy."""
    local = (obs.sample.points-obs.initial) @ _rotation(obs.yaw)
    sectors = np.floor(np.arctan2(local[:, 2], local[:, 1])*4/np.pi).astype(int) % 8
    changes, shifts = [], []
    for i in range(8):
        _require((sectors == i).sum() >= 3, "incomplete_cap")
        try:
            center, matrix = _shape(obs.sample.points[sectors != i])
        except np.linalg.LinAlgError as exc:
            raise ValueError("side_yaw_unstable_axis") from exc
        delta = abs((_axis(matrix)[0] - _axis(obs.raw)[0] + np.pi/2) % np.pi-np.pi/2)
        changes.append(float(np.rad2deg(delta)))
        shifts.append(float(np.linalg.norm(obs.initial-center)))
    obs.details.update(axis_sensitivity_deg=max(changes), center_sensitivity_m=max(shifts))
    _require(obs.aspect >= 1.10 and max(changes) <= 5. and max(shifts) <= STEP, "unstable_axis")
    _require(abs(np.rad2deg(obs.angle)) < 75., "transverse_axis")


def _boxes(hand):
    return np.concatenate((hand.fingers_open, hand.palm[None], hand.wrist[None])) + hand.tip_offset


def _turn_clear(obs, hand, destination, clouds):
    """Enclose all open-hand orientations along a straight TCP segment."""
    start = obs.sample.tcp[:3, 3]
    delta = destination-start
    radius = np.linalg.norm(np.max(np.abs(_boxes(hand)), axis=1), axis=1).max() + C
    for points in clouds:
        near = points[np.all((points >= np.minimum(start, destination)-radius) &
                             (points <= np.maximum(start, destination)+radius), axis=1)]-start
        if not len(near):
            continue
        progress = (near @ delta / max(delta @ delta, 1.e-15)).clip(0., 1.)
        _require(np.linalg.norm(near-progress[:, None]*delta, axis=1).min() > radius,
                 "turn_collision")


def _aperture(hand, obs, R):
    # Visible points alone can underestimate the span of an oblique fruit.
    widths = [float(2*np.sqrt(R[:, 1] @ S @ R[:, 1])) for S in (obs.raw, obs.S)]
    return all(hand.aperture(-1.) + 2*C < width < hand.aperture(1.) - 2*C for width in widths), max(widths)


def _aligned(obs, previous, hand, R):
    """Express the check in candidate hand axes without rotating the depth image."""
    sample = copy(obs.sample)
    sample.view = copy(sample.view)
    sample.view.optical_to_local = R.T @ sample.view.optical_to_local
    sample.view.origin = R.T @ (sample.view.origin-obs.center)
    sample.tcp = sample.tcp.copy()
    sample.tcp[:3, 3] = R.T @ (sample.tcp[:3, 3]-obs.center)
    # Rotation is a separate movement at the current TCP. Retain the observed
    # roll and pitch error when bounding alignment in the new yaw frame.
    sample.tcp[:3, :3] = _rotation(-obs.yaw) @ sample.tcp[:3, :3]
    if previous is not None:
        # The old non-target scene can veto but cannot provide new visibility
        # or contacts. Project it into the current optical frame for _check.
        old = previous.world[~previous.target]
        extra = (old-obs.sample.view.origin) @ obs.sample.view.optical_to_local
        sample.scene = np.concatenate((sample.scene, extra))
        sample.keep = np.r_[sample.keep, np.ones(len(old), bool)]
        sample.target = np.r_[sample.target, np.zeros(len(old), bool)]
        # Check the earlier fruit itself separately, never as support.
        boxes = _boxes(hand)
        boxes[:, 0, 0] -= side.PREGRASP
        side._require(not geometry._hits((previous.sample.points-obs.center) @ R, boxes),
                      "previous_target_collision")
    return sample


def _candidate(obs, previous, hand, yaw):
    R = _rotation(yaw)
    fits, span = _aperture(hand, obs, R)
    side._require(fits, "projected_width")
    if previous is not None:
        side._require(_aperture(hand, previous, R)[0], "previous_width")
    # Fast rejection, using exactly the same measured contact test as _check.
    fingers = hand.fingers_open+hand.tip_offset
    gap = np.stack((fingers[0, 0], fingers[1, 1]))
    gap[:, 1] = [fingers[0, 1, 1], fingers[1, 0, 1]]
    points = (obs.sample.points-obs.center) @ R
    support = geometry._bilateral_support(points[geometry._inside(points, gap)], gap)
    side._require(support is not None, "insufficient_bilateral_support")
    # Withdrawal is world -X even when insertion is along local +X.
    extraction = R.T @ np.array([-.14, 0., 0.])
    aligned = _aligned(obs, previous, hand, R)
    checked = side._check(aligned, hand, np.zeros(3), extraction=(extraction,))
    checked.update(projected_width_m=span, approach_world=R[:, 0].tolist(),
                   extraction_world_m=[-.14, 0., 0.])
    return checked


def _search(obs, previous, hand):
    reasons = Counter()
    sign = 1 if obs.angle >= 0 else -1
    if previous is not None:
        _stability(previous)
        _stability(obs)
        difference = abs((obs.angle-previous.angle+np.pi/2) % np.pi - np.pi/2)
        _require(difference <= np.deg2rad(10.), "inconsistent_axes")
        obs.details.update(previous_axis_delta_deg=float(np.rad2deg(difference)))
        _turn_clear(obs, hand, obs.sample.tcp[:3, 3], [obs.world, previous.world])
    for degree in range(MAX_YAW_DEG+1):
        if degree == 1 and previous is None:
            _stability(obs)
            _turn_clear(obs, hand, obs.sample.tcp[:3, 3], [obs.world])
        # Only turn towards the long axis. Foreshortening can otherwise make
        # a turn that increases the true required span look advantageous.
        if degree > abs(np.rad2deg(obs.angle)) + .5 and degree:
            break
        yaw = float(np.deg2rad(sign*degree)) if degree else 0.
        try:
            checked = _candidate(obs, previous, hand, yaw)
        except ValueError as exc:
            if not str(exc).startswith("side_vision_"):
                raise
            reasons[str(exc).split(":")[0].removeprefix("side_vision_")] += 1
            continue
        details = dict(**obs.details, **checked, sources=["current"] if previous is None
                       else ["current", "previous_veto_only"], rejected=dict(reasons), yaw_step_deg=1)
        return dict(center=obs.center, yaw=yaw, width=checked["contact_span_m"], diagnostics=details)
    if previous is not None:
        raise ValueError(f"side_yaw_no_candidate: {dict(reasons)}")
    _require(any(k in reasons for k in ("insufficient_bilateral_support", "unknown_finger_volume")),
             f"no_candidate: {dict(reasons)}")
    raise ValueError(f"side_yaw_needs_view: {dict(reasons)}")


def evaluate(model, frame, *, previous=None):
    """Pick the smallest viable world yaw in 1 degree steps or request one more view."""
    hand = side.calibrated_hand(model)
    obs = _observe(model, hand, frame)
    old = None
    if previous is not None:
        old = _observe(model, hand, previous)
        delta = float(np.linalg.norm(obs.center-old.center))
        _require(delta <= STEP, "inconsistent_centers")
        obs.details.update(previous_center_delta_m=delta, old_to_new=_overlap(old, obs),
                           new_to_old=_overlap(obs, old))
    return _search(obs, old, hand)


def plan_view(model, frame):
    """Propose an observation only after all direct candidates have been refused."""
    hand = side.calibrated_hand(model)
    obs = _observe(model, hand, frame)
    try:
        _search(obs, None, hand)
    except ValueError as exc:
        if not str(exc).startswith("side_yaw_needs_view:"):
            raise
    else:
        raise ValueError("side_yaw_view_not_needed")
    # View heuristic only. Limit axial skew across a minor radius to two
    # sampling steps. Leave one sector-deletion sensitivity margin, preferring
    # the smaller turn whenever it fits in the preferred observation sector.
    radius = np.sqrt(np.linalg.eigvalsh(obs.S[:2, :2])[0])
    allowance = np.rad2deg(np.arctan2(2*STEP, radius))
    angle = float(abs(np.rad2deg(obs.angle)))
    _require(angle > obs.details["axis_sensitivity_deg"], "unstable_axis")
    lower = max(1., angle-allowance)
    limit = PREFERRED_DEG if lower <= PREFERRED_DEG else MAX_YAW_DEG
    minimum = min(angle, lower+obs.details["axis_sensitivity_deg"])
    degree = min(limit, int(np.ceil(minimum-1.e-7)))
    yaw = np.copysign(np.deg2rad(degree), obs.angle)
    _require(_aperture(hand, obs, _rotation(yaw))[0], "no_usable_view")
    tcp = obs.center - VIEW_DISTANCE*_rotation(yaw)[:, 0]+[0., 0., VIEW_RISE]
    _turn_clear(obs, hand, tcp, [obs.world])
    return dict(tcp=tcp, yaw=float(yaw), diagnostics=dict(**obs.details, view_deg=int(np.sign(yaw)*degree),
                target_axis_residual_deg=angle-degree, view_distance_m=VIEW_DISTANCE,
                unverified=["hidden_surfaces", "arm_and_airframe", "target_after_motion"]))
