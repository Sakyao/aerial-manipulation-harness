"""X650 top-down Geometry Search for a visible target.

The wrist camera is oblique. Estimate the narrow axis on the measured horizontal
face, then use benchmark's insertion, swept collision and visibility checks in the
original optical image. Inputs are a single calibrated view with the hand open.
"""
import numpy as np

from ..tools.backends.geometry_search import CLEARANCE_M, SEARCH_STEP_M, search_insertion
from ..tools.contracts import ToolUnavailable
from .wrist_geometry import _reading, calibrated_hand


def _top_frame(points, current_tcp, *, lid=False):
    """Find the centre and principal axes in world XY, excluding visible sides."""
    top = np.quantile(points[:, 2], .95)
    face = points[np.abs(points[:, 2] - top) <= CLEARANCE_M]
    if lid:
        # A rolled rim or pull tab can occupy the highest few percent of a
        # recessed lid. Require a dominant horizontal layer within one axial
        # search step, then use the entire upper outline to estimate its yaw.
        cap = points[np.abs(points[:, 2] - top) <= SEARCH_STEP_M]
        if len(cap) < 12 or np.sum(np.abs(cap[:, 2] - np.median(cap[:, 2])) <= CLEARANCE_M)*2 < len(points):
            raise ValueError("geometry_search_no_horizontal_face")
        face = cap
    if len(face) < 12 or len(face) * 2 < len(points):
        raise ValueError("geometry_search_no_horizontal_face")
    xy = face[:, :2]
    _, _, axes = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)
    lo, hi = np.quantile(xy @ axes.T, [.005, .995], axis=0)
    if min(hi - lo) < 2 * SEARCH_STEP_M:
        raise ValueError("geometry_search_insufficient_face_extent")
    surface = np.r_[((lo + hi) / 2) @ axes, np.median(face[:, 2])]
    approach = np.array([0., 0., -1.])
    closing = np.r_[axes[np.argmin(hi - lo)], 0.]
    if closing @ current_tcp[:3, 1] < 0:
        closing *= -1  # choose the nearer of the two symmetric headings
    return surface, np.column_stack((approach, closing, np.cross(approach, closing))), len(face)


def search(model, depth, mask, K, camera_to_world, *, profile="flat", previous=None, evidence=False):
    """Return world pad midpoint, base yaw, predicted gap and diagnostics.

    Depth is optical Z in metres. The input transform maps camera right/down/
    forward coordinates to world XYZ. Evidence mode optionally accepts one
    earlier open-hand snapshot of the same stationary target. The default
    preserves the original single-frame search for replay.
    """
    hand = calibrated_hand(model)
    current = _reading(model, hand, depth, mask, K, camera_to_world, evidence=evidence)
    view, tcp, points, keep = current.view, current.tcp, current.points, current.keep
    origin, rotation = view.origin, view.optical_to_local
    extra = {}
    if evidence:
        from .evidence import DepthEvidence, validate_outline
        prior = None
        if previous is not None:
            try:
                values = [previous[key] for key in ("depth", "mask", "K", "camera_to_world")]
            except (KeyError, TypeError) as error:
                raise ValueError("geometry_search_invalid_previous_frame") from error
            prior = _reading(model, hand, *values, evidence=True)
    if profile == "curved":
        from .curved import curved_frame
        anchor, axes, count = curved_frame(points, tcp)
    elif profile in ("flat", "lid"):
        anchor, axes, count = _top_frame(points, tcp, lid=profile == "lid")
    else:
        raise ValueError("geometry_search_invalid_surface_profile")
    if evidence:
        visibility = DepthEvidence(current, prior, profile, axes)
        extra = dict(previous_cloud=visibility.previous_cloud, visibility=visibility)
        visibility.info["edge_support"] = validate_outline(current, profile, anchor, axes, hand)
    shifts = [0.]
    if profile == "lid":
        # Rank several centres in the same observation before any execution.
        # The entire measured outline must still fit between both open pads.
        extent = np.max(np.abs((points - anchor) @ axes[:, 1]))
        room = hand.aperture(1.) / 2 - extent - CLEARANCE_M
        for distance in np.arange(CLEARANCE_M, min(room, SEARCH_STEP_M) + 1.e-9, CLEARANCE_M):
            shifts.extend((float(distance), -float(distance)))
    visible, labels = current.scene[keep], current.target[keep]
    best, checks = None, []
    deep = []
    for shift in shifts:
        surface = anchor + axes[:, 1] * shift
        initial_tip = (tcp[:3, 3] + tcp[:3, :3] @ hand.tip_offset - surface) @ axes
        detail = dict(top_samples=count, surface_world_m=surface.tolist(),
                      self_gripper_points_removed=int((~keep).sum()))
        try:
            insertion = search_insertion(visible, labels, view, (surface - origin) @ rotation,
                                         rotation.T @ axes, hand, initial_tip, detail, include_wrist=True, **extra)
        except ToolUnavailable:
            insertion = None
        if evidence:
            deep.extend(row["evidence"] for row in detail["geometry_search"]["candidates"]
                        if row["depth_m"] > hand.tip_offset[0])
        checks.append(dict(shift_m=shift, depth_m=insertion, rejected=detail["candidate_rejections"]))
        if insertion is not None and (best is None or insertion > best[0]):
            best = insertion, surface, detail, shift
    if evidence and (best is None or best[0] <= hand.tip_offset[0]):
        # Exhaust all viable depths and lateral shifts before declaring a
        # collision. A single unknown candidate can justify another view.
        if deep and all(item["state"] == "confirmed_collision" for item in deep):
            sources = sorted({item["source"] for item in deep})
            raise ValueError(f"geometry_search_confirmed_collision: {sources}, {checks}")
        raise ValueError(f"geometry_search_unknown: insufficient insertion evidence, {checks}")
    if best is None:
        raise ValueError(f"geometry_search_no_grasp: {checks}")
    insertion, surface, detail, shift = best
    if profile == "lid":
        detail.update(lateral_search=checks, lateral_shift_m=shift)
    # A depth of zero can pass the surface contact check but leaves the TCP above the face.
    if insertion <= hand.tip_offset[0]:
        raise ValueError(f"geometry_search_shallow_insertion: {insertion:g} m, {detail['candidate_rejections']}")
    chosen = next(row for row in detail["geometry_search"]["candidates"] if row["depth_m"] == insertion)
    if evidence:
        detail["evidence"] = dict(visibility.info, selected=chosen["evidence"])
    center = surface + axes[:, 0] * insertion - axes @ hand.tip_offset
    yaw = float(np.arctan2(-axes[0, 1], axes[1, 1]))
    detail.update(insertion_m=insertion, approach_world=axes[:, 0].tolist(),
                  closing_world=axes[:, 1].tolist())
    return dict(center=center, yaw=yaw, width=chosen["contact_span_m"], diagnostics=detail)
