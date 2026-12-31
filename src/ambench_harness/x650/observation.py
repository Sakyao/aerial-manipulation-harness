"""L1 perception policy. Only calibrated wrist measurements enter surface selection."""
import numpy as np

from ..tools.backends.geometry_search import CLEARANCE_M, SEARCH_STEP_M

POLICY = "depth_evidence_v3"


def surface_profile(frame):
    """Select a fitting technique from the height distribution, without a task ID.

    A plane at the upper face uses the flat fit. A dominant recessed layer
    within one search step of a raised rim uses the lid fit. Other objects
    must pass the independent curved-cap fit before any grasp is possible.
    """
    try:
        mask = np.asarray(frame["mask"], dtype=bool)
        depth = np.asarray(frame["depth"], dtype=float)
        k = np.asarray(frame["K"], dtype=float)
        pose = np.asarray(frame["camera_to_world"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("geometry_search_invalid_frame") from exc
    if depth.ndim != 2 or depth.shape != mask.shape:
        raise ValueError("geometry_search_invalid_frame")
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[[0, 1], [1, 0]], 0.) or not np.allclose(k[2], [0., 0., 1.])):
        raise ValueError("geometry_search_invalid_intrinsics")
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0., 0., 0., 1.])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1.e-5)
            or np.linalg.det(pose[:3, :3]) <= 0):
        raise ValueError("geometry_search_invalid_camera_pose")
    row, col = np.where(mask & np.isfinite(depth) & (depth > 0.))
    if len(row) < 12:
        return "unknown"
    rays = np.column_stack((col, row, np.ones_like(col))) @ np.linalg.inv(k).T
    # Only relative Z is needed. Keep measurements in metres.
    height = (rays @ pose[2, :3]) * depth[row, col]
    top = np.quantile(height, .95)
    if np.sum(np.abs(height-top) <= CLEARANCE_M)*2 >= len(height):
        return "flat"
    cap = height[np.abs(height-top) <= SEARCH_STEP_M]
    if len(cap) and np.sum(np.abs(cap-np.median(cap)) <= CLEARANCE_M)*2 >= len(height):
        return "lid"
    return "curved"


def evaluate(model, frame, *, previous=None, legacy_profile=None):
    """Return the method actually used and either a proposal or a refusal."""
    from .search import search

    profile = legacy_profile or surface_profile(frame)
    if profile == "unknown":
        reason = "no_target_depth" if np.any(frame["mask"]) else "requires_target_mask"
        return profile, None, "geometry_search_" + reason
    try:
        grasp = search(model, frame["depth"], frame["mask"], frame["K"], frame["camera_to_world"],
                       profile=profile, previous=previous, evidence=legacy_profile is None)
    except ValueError as exc:
        if not str(exc).startswith("geometry_search_") or str(exc).startswith("geometry_search_invalid_"):
            raise
        return profile, None, str(exc)
    return profile, grasp, None


def view_allowed(failure):
    """A second view may resolve uncertainty. Never override a positive collision."""
    return failure is not None and not failure.startswith("geometry_search_confirmed_collision")


def alignment_error(model, view, grasp):
    """Check combined TCP speed and symmetric yaw correction after a new view."""
    from .delivery import ARM, VIEW_TICK, HZ
    from scipy.spatial.transform import Rotation

    # Match delivery.trajectory: lateral alignment overlaps the descent. Bound
    # each quintic's speed over each physics interval, including between ticks.
    times = np.arange(VIEW_TICK, round(11.1 * HZ) + 1) / HZ

    def max_rate(begin, end):
        u = np.clip((times - begin) / (end - begin), 0., 1.)
        peak = np.clip(.5, u[:-1], u[1:])  # derivative peaks at the midpoint
        return 30 * (peak * (1 - peak))**2 / (end - begin)

    horizontal = max_rate(VIEW_TICK / HZ, 7.25)
    vertical = max_rate(5.5, 11.1)
    delta = (grasp["yaw"] - view["yaw"] + np.pi/2) % np.pi - np.pi/2
    pos = view["position"] + Rotation.from_euler("z", view["yaw"]).apply(
        model.fk(ARM)["gripper_tcp_link"][:3, 3])
    shift = np.asarray(grasp["center"]) - pos
    speed = np.hypot(np.linalg.norm(shift[:2]) * horizontal, shift[2] * vertical)
    if not (abs(delta) * horizontal.max() <= .60 and speed.max() <= .15):
        return "geometry_search_unreachable_view_correction"
    return None
