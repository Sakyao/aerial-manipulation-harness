"""Wrist registration diagnostic for feedback and controller studies.

Only an ambiguous two-view registration can enter the additional check. The
latest depth map must support the entire grasp on its own. The previous cloud
may veto that exact candidate, but no earlier ray can fill missing free space.
"""

from types import SimpleNamespace

import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes

from ..tools.backends.geometry_search import CLEARANCE_M, search_insertion
from ..tools.contracts import ToolUnavailable
from . import evidence, observation
from .curved import curved_frame
from .observation import alignment_error, view_allowed
from .search import _reading, calibrated_hand


POLICY = "feedback_depth"
_REGISTRATION = "geometry_search_unknown: inconsistent target registration"
__all__ = ["POLICY", "evaluate", "alignment_error", "view_allowed"]


def _interior(source, other, axes):
    # A silhouette ray can round to background in the other image. Exclude
    # exactly one exterior pixel ring from registration only. Interior holes
    # cannot mask additional surface contradictions by creating new borders.
    interior = binary_erosion(binary_fill_holes(source.mask), structure=np.ones((3, 3)))
    points = source.points[interior[source.pixels]]
    if len(points) < 12:
        raise ValueError("geometry_search_unknown: insufficient interior support")
    stats, _ = evidence._agreement(SimpleNamespace(points=points), other, "curved", axes)
    # Retain the original overlap requirement against the untrimmed point counts.
    if stats["overlap"] < max(12, .25*min(len(source.points), len(other.points))):
        raise ValueError("geometry_search_unknown: insufficient target overlap")
    return dict(stats, interior_samples=len(points), full_samples=len(source.points))


def _register(current, prior, hand):
    if current.clipped or prior.clipped:
        raise ValueError("geometry_search_unknown: clipped curved target")
    surface, axes, _ = curved_frame(current.points, current.tcp)
    old_surface, old_axes, _ = curved_frame(prior.points, prior.tcp)
    # Two independent fits must agree on the crown and on the locations of
    # both open pad faces, accounting for the gripper's 180-degree symmetry.
    old_direction = old_axes[:, 1]
    if old_direction @ axes[:, 1] < 0.:
        old_direction = -old_direction
    delta = surface-old_surface
    shift = hand.aperture(1.)/2 * (axes[:, 1]-old_direction)
    pad_error = max(np.linalg.norm(delta-shift), np.linalg.norm(delta+shift))
    if pad_error > CLEARANCE_M:
        raise ValueError("geometry_search_unknown: inconsistent curved grasp frames")
    check = dict(crown_error_m=float(np.linalg.norm(delta)), pad_error_m=float(pad_error),
                 current_to_previous=_interior(current, prior, axes),
                 previous_to_current=_interior(prior, current, axes))
    return surface, axes, check


def _certify(model, frame, previous, grasp):
    hand = calibrated_hand(model)

    def reading(image):
        return _reading(model, hand, image["depth"], image["mask"], image["K"],
                        image["camera_to_world"], evidence=True)

    current, prior = reading(frame), reading(previous)
    surface, axes, registration = _register(current, prior, hand)
    # Reuse the original untrimmed readings and the original self filter.
    old_world = prior.scene[prior.keep] @ prior.view.optical_to_local.T + prior.view.origin
    previous_cloud = (evidence._in_camera(current, old_world), prior.target[prior.keep])
    tcp = current.tcp
    tip = (tcp[:3, 3] + tcp[:3, :3] @ hand.tip_offset - surface) @ axes
    detail = {}
    visibility = evidence.DepthEvidence(current, None, "curved", axes)
    try:
        insertion = search_insertion(
            current.scene[current.keep], current.target[current.keep], current.view,
            evidence._in_camera(current, surface), current.view.optical_to_local.T @ axes,
            hand, tip, detail, include_wrist=True, previous_cloud=previous_cloud, visibility=visibility)
    except ToolUnavailable:
        insertion = None
    diag = grasp["diagnostics"]
    # A rejected candidate cannot be replaced by a shallower one under this rule.
    row = next(r for r in detail["geometry_search"]["candidates"] if r["depth_m"] == diag["insertion_m"])
    proof = row["evidence"]
    if proof["state"] == "confirmed_collision":
        raise ValueError(f"geometry_search_confirmed_collision: {proof['source']} during feedback verification")
    if (insertion != diag["insertion_m"] or proof["state"] != "observed_clear"
            or proof["current"] != proof["samples"] or proof["previous_only"] or proof["unknown"]):
        raise ValueError("geometry_search_unknown: incomplete current-view evidence")
    diag.update(detail)
    diag["evidence"].update(selected=proof, registration=registration,
                            collision_sources=["current", "previous"], previous_free_rays=False)
    return grasp


def evaluate(model, frame, *, previous=None):
    """Surface-policy compatible (profile, proposal, failure). No task ID, scene pose or score inputs."""
    original = observation.evaluate(model, frame, previous=previous)
    profile, _, failure = original
    if previous is None or profile != "curved" or failure != _REGISTRATION:
        return original
    first_profile, _, initial_failure = observation.evaluate(model, previous)
    if (first_profile != profile or initial_failure is None or
            not initial_failure.startswith("geometry_search_unknown: insufficient insertion evidence")):
        return original
    _, candidate, refusal = observation.evaluate(model, frame)
    if candidate is None:
        return profile, None, refusal
    try:
        return profile, _certify(model, frame, previous, candidate), None
    except ValueError as error:
        if not str(error).startswith(("geometry_search_unknown", "geometry_search_confirmed_collision")):
            raise
        return profile, None, str(error)
