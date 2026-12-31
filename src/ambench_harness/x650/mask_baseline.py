"""Single mask-based grasp candidate under the existing X650 safety checks.

Only calibrated observations, the robot model and the public approach family
enter proposal generation. The existing view planner may move before closure.
No fallback to a different insertion, shifted centre or alternative grasp yaw.
"""
from copy import copy

import numpy as np

from ..tools.backends import geometry_search as geom
from ..tools.contracts import ToolUnavailable
from . import evidence, lamp_vision, observation, observation_v4, search, side_vision, side_yaw
from .model import GRIPPER_JOINTS


POLICY = "mask_midpoint_v1"
# 18 mm beyond the pad midpoint plus one 5 mm step, rounded up to the grid.
INSERTION_M = .025


def _top_candidate(sample):
    """Project the entire visible masked cloud to XY. No cap/plane or contour fitting."""
    xy = sample.points[:, :2]
    mean = xy.mean(axis=0)
    values, vectors = np.linalg.eigh((xy-mean).T @ (xy-mean))
    if values[0] <= 0 or np.ptp((xy-mean) @ vectors, axis=0).min() < 2*geom.SEARCH_STEP_M:
        raise ValueError("geometry_search_unknown: degenerate projected mask")
    # A circular footprint has no preferred heading. Preserve the nominal jaw direction.
    closing = np.r_[vectors[:, 0], 0.] if values[1] > 1.01*values[0] else np.array([0., 1., 0.])
    if closing @ sample.tcp[:3, 1] < 0.:
        closing *= -1.
    down = np.array([0., 0., -1.])
    anchor = _box(sample.points)[2]
    anchor[2] = np.quantile(sample.points[:, 2], .95)
    return anchor, np.column_stack((down, closing, np.cross(down, closing)))


def _reading(model, hand, frame):
    return search._reading(model, hand, frame["depth"], frame["mask"], frame["K"],
                           frame["camera_to_world"], evidence=True)


def _visibility(model, hand, sample, axes, profile, previous):
    prior = _reading(model, hand, previous) if previous is not None else None
    try:
        return evidence.DepthEvidence(sample, prior, profile, axes)
    except ValueError as exc:
        # Same V4 exception for curved registration: prior points may veto
        # but never certify free space. The fit cannot replace the proposal.
        if profile != "curved" or prior is None or str(exc) != observation_v4._REGISTRATION:
            raise
        old_profile, _, refusal = top(model, previous)
        if (old_profile != profile or not refusal
                or not refusal.startswith("geometry_search_unknown: insufficient insertion evidence")):
            raise
        _, _, registration = observation_v4._register(sample, prior, hand)
        visible = evidence.DepthEvidence(sample, None, profile, axes)
        world = prior.scene[prior.keep] @ prior.view.optical_to_local.T + prior.view.origin
        visible.previous_cloud = evidence._in_camera(sample, world), prior.target[prior.keep]
        visible.info.update(previous_free_rays=False, registration_v4=registration)
        return visible


def _certify_top(model, frame, profile, previous):
    hand = search.calibrated_hand(model)
    obs = _reading(model, hand, frame)
    anchor, axes = _top_candidate(obs)
    visible = _visibility(model, hand, obs, axes, profile, previous)
    visible.info["edge_support"] = evidence.validate_outline(obs, profile, anchor, axes, hand)
    tip = (obs.tcp[:3, 3] + obs.tcp[:3, :3] @ hand.tip_offset-anchor) @ axes
    diagnostic = {}
    # This common validator emits all hand-depth rows. Ignore the best-depth
    # return and inspect only the one precommitted row, even if others passed.
    try:
        geom.search_insertion(obs.scene[obs.keep], obs.target[obs.keep], obs.view,
                              evidence._in_camera(obs, anchor), obs.view.optical_to_local.T @ axes,
                              hand, tip, diagnostic, include_wrist=True, visibility=visible,
                              previous_cloud=visible.previous_cloud)
    except ToolUnavailable:
        pass
    rows = diagnostic["geometry_search"]["candidates"]
    fixed = next((r for r in rows if abs(r["depth_m"]-INSERTION_M) < 1.e-10), None)
    if fixed is None or INSERTION_M <= hand.tip_offset[0]:
        raise ValueError("geometry_search_unsupported_fixed_insertion")
    if "rejected" in fixed:
        if fixed["evidence"]["state"] == "confirmed_collision":
            raise ValueError("geometry_search_confirmed_collision: "+fixed["rejected"])
        raise ValueError("geometry_search_unknown: insufficient insertion evidence, "+fixed["rejected"])
    center = anchor + INSERTION_M * axes[:, 0] - axes @ hand.tip_offset
    return dict(center=center, yaw=float(np.arctan2(-axes[0, 1], axes[1, 1])),
                width=fixed["contact_span_m"], diagnostics=dict(method=POLICY, surface_world_m=anchor.tolist(),
                insertion_m=INSERTION_M, closing_world=axes[:, 1].tolist(), accepted_row=fixed,
                evidence=visible.info, target_samples=len(obs.points)))


def top(model, frame, *, previous=None):
    """L1 policy contract. The automatic profile is used for evidence and framing only."""
    profile = observation.surface_profile(frame)
    try:
        return profile, _certify_top(model, frame, profile, previous), None
    except ValueError as exc:
        if not str(exc).startswith("geometry_search_") or str(exc).startswith("geometry_search_invalid_"):
            raise
        return profile, None, str(exc)


def _box(points):
    lo, hi = np.quantile(points, [.005, .995], axis=0)
    return lo, hi, (lo+hi)/2


def can(points):
    """Front depth plus half the observed transverse span, with a cylindrical support veto."""
    lo, hi, center = _box(points)
    radius = (hi[1]-lo[1])/2
    center[0] = lo[0] + radius
    band = .2*(hi[2]-lo[2])
    wall = points[(points[:, 2] > lo[2]+band) & (points[:, 2] < hi[2]-band), :2]
    side_vision._require(len(wall) >= 48 and radius > side_vision.STEP, "insufficient_sidewall")
    residual = np.abs(np.linalg.norm(wall-center[:2], axis=1)-radius)
    side_vision._require(np.median(residual) <= side_vision.CLEARANCE
                         and np.quantile(residual, .95) <= 2*side_vision.CLEARANCE, "unstable_sidewall")
    side_vision._require(min(center[1]-wall[:, 1].min(), wall[:, 1].max()-center[1]) > radius-side_vision.STEP,
                         "incomplete_sidewall")
    return center, dict(fit=POLICY, radius_m=float(radius), height_m=float(hi[2]-lo[2]))


def lamp(model, frame):
    """Mask extents and known housing dimensions. Preserve lens and shoulder coverage checks."""
    points, origin = lamp_vision._cloud(frame)
    lo, _, center = _box(points)
    center[0] = lo[0] + lamp_vision.LENS_RADIUS + lamp_vision.LENS_TO_GRIP
    front = np.quantile(points[:, 0], .05)
    cap = points[(points[:, 0] > front-.004) & (points[:, 0] < front+.010)]
    if len(cap) < max(48, len(points)*.18):
        raise ValueError("lamp_insufficient_lens")
    relative = cap-center+[lamp_vision.LENS_TO_GRIP, 0., 0.]
    error = np.abs(np.linalg.norm(relative, axis=1)-lamp_vision.LENS_RADIUS)
    inliers = error <= .0015
    if np.mean(inliers) < .8 or np.median(error) > .0008:
        raise ValueError("lamp_inconsistent_lens")
    x, y, z = relative[inliers].T
    r = np.hypot(y, z)
    arc = r >= .011
    sectors, _ = np.histogram(np.arctan2(z[arc], y[arc]), 8, (-np.pi, np.pi))
    if (np.count_nonzero(r < .005) < 4 or sectors.min() < 3
            or np.quantile(x, .95)-np.quantile(x, .05) < .005):
        raise ValueError("lamp_occluded_lens")
    if center[0] < .9*np.linalg.norm(center):
        raise ValueError("lamp_requires_front_view")
    dx, dy, dz = lamp_vision.HALF_BODY
    x, y, z = (points-center).T
    corners = ((np.abs(x+dx) <= .002) & (np.abs(y) <= dy+.0015)
               & (np.abs(z) <= dz+.0015) & (np.hypot(y, z) >= .022))
    counts = [int(np.sum(corners & (y*sign > dy-.004))) for sign in (-1, 1)]
    if min(counts) < 4 or corners.sum() < .02*len(points):
        raise ValueError("lamp_missing_housing")
    width = float(2*dy)
    if model.opening(model.limits[GRIPPER_JOINTS[0]].upper) < width+.002:
        raise ValueError("lamp_insufficient_aperture")
    return dict(center=origin+center, yaw=0., width=width, diagnostics=dict(method=POLICY,
                lens_inliers=int(inliers.sum()), shoulder_samples=counts, lens_median_error_m=float(np.median(error))))


def fruit_center(points, yaw):
    """In heading coordinates, take the visible rear extremum as the contour plane.

    For a shallow observed cap, require at least half the visible transverse
    diameter between the estimated centre and the fruit's front pole.
    """
    rotation = side_yaw._rotation(yaw)
    lo, hi, center = _box(points @ rotation)
    center[0] = max(hi[0], lo[0] + (hi[1]-lo[1])/2)
    return rotation @ center


def fruit_candidate(obs, previous, hand):
    """One insertion along the observation heading, without an angle sweep.

    Installed at the common side_yaw._search boundary so the original
    projection, width, two-view consistency, view planner and safety vetoes
    remain in force. Fitted centres cannot replace the mask command.
    """
    current = copy(obs)
    degree = 0 if previous is None else int(np.rint(np.rad2deg(obs.yaw)))
    yaw = float(np.deg2rad(degree))
    current.center = fruit_center(obs.sample.points, yaw)
    if previous is not None:
        side_yaw._stability(previous)
        side_yaw._stability(obs)
        difference = abs((obs.angle-previous.angle+np.pi/2) % np.pi - np.pi/2)
        side_yaw._require(difference <= np.deg2rad(10.), "inconsistent_axes")
        angle = np.rad2deg(obs.angle)
        side_yaw._require(abs(degree) <= min(side_yaw.MAX_YAW_DEG, abs(angle)+.5)
                          and degree*angle >= 0., "unsupported_heading")
        side_yaw._turn_clear(obs, hand, obs.sample.tcp[:3, 3], [obs.world, previous.world])
    try:
        checked = side_yaw._candidate(current, previous, hand, yaw)
    except ValueError as exc:
        reason = str(exc).split(":", 1)[0]
        if previous is not None or reason not in ("side_vision_insufficient_bilateral_support",
                                                  "side_vision_unknown_finger_volume"):
            raise
        side_yaw._stability(obs)
        side_yaw._turn_clear(obs, hand, obs.sample.tcp[:3, 3], [obs.world])
        raise ValueError("side_yaw_needs_view: "+reason) from exc
    return dict(center=current.center, yaw=yaw, width=checked["contact_span_m"],
                diagnostics=dict(checked, method=POLICY, heading_deg=degree, previous_veto=previous is not None))
