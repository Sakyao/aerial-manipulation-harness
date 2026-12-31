"""Plan a single wrist reobservation of a visible target before grasp execution."""
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from .curved import curved_frame
from .search import SEARCH_STEP_M, _top_frame, calibrated_hand


def _bounds(points, camera, k):
    optical = (points - camera[:3, 3]) @ camera[:3, :3]
    if np.any(optical[:, 2] <= 0):
        raise ValueError("geometry_search_viewpoint_behind_camera")
    pixels = (optical @ k[:2].T) / optical[:, 2, None]
    return pixels.min(axis=0), pixels.max(axis=0)


def _view_frame(points, tcp, profile):
    """A partial curved silhouette may guide observation, never grasp execution."""
    if profile not in ("lid", "flat", "curved"):
        raise ValueError("geometry_search_viewpoint_invalid_profile")
    try:
        if profile == "curved":
            return curved_frame(points, tcp)
        return _top_frame(points, tcp, lid=profile == "lid")
    except ValueError as exc:
        if str(exc) != "geometry_search_occluded_curved_cap":
            raise ValueError(f"geometry_search_viewpoint_no_visible_{profile}") from exc
    # Cropping can reverse apparent long and short dimensions. Use only the
    # curvature direction on the visible upper patch. Aim at its median, not
    # an extrapolated crown on the missing side.
    cap = points[points[:, 2] >= np.quantile(points[:, 2], .4)]
    anchor = np.median(cap, axis=0)
    x, y = ((cap[:, :2] - anchor[:2]) / SEARCH_STEP_M).T
    design = np.column_stack((x**2, 2 * x * y, y**2, x, y, np.ones_like(x)))
    fit, _, rank, singular = np.linalg.lstsq(design, cap[:, 2] - anchor[2], rcond=None)
    a, b, c = -fit[:3]
    values, vectors = np.linalg.eigh([[a, b], [b, c]])
    if rank < 6 or singular[-1] < .001 * singular[0] or values[0] <= 0:
        raise ValueError("geometry_search_viewpoint_no_visible_curved")
    closing = np.r_[vectors[:, 1], 0.] if values[1] > 1.12 * values[0] else tcp[:3, 1].copy()
    if closing @ tcp[:3, 1] < 0:
        closing *= -1
    down = np.array([0., 0., -1.])
    return anchor, np.column_stack((down, closing, np.cross(down, closing))), len(cap)


def plan_view(model, frame, home, arm, failure, *, profile="lid"):
    """Align the wrist baseline with the visible long axis at the same altitude.

    Project the measured silhouette and prospective open-pad volumes into the
    new image. This only predicts framing. Fresh depth and a complete grasp
    search are still required after the move, including for a clipped first view.
    """
    depth, mask, k, pose = (np.asarray(frame[key]) for key in ("depth", "mask", "K", "camera_to_world"))
    home = np.asarray(home, dtype=float)
    if (depth.ndim != 2 or mask.shape != depth.shape or k.shape != (3, 3) or pose.shape != (4, 4)
            or home.shape != (3,) or not all(np.isfinite(v).all() for v in (k, pose, home))
            or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])
            or not np.allclose(k[[0, 1], [1, 0]], 0.) or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) <= 0):
        raise ValueError("geometry_search_viewpoint_invalid_frame")
    row, col = np.where(mask.astype(bool) & np.isfinite(depth) & (depth > 0.))
    if len(row) < 12:
        raise ValueError("geometry_search_viewpoint_no_target_depth")
    rays = np.column_stack((col, row, np.ones_like(col))) @ np.linalg.inv(k.astype(float)).T
    points = (rays * depth[row, col, None]) @ pose[:3, :3].T + pose[:3, 3]
    # A partial top may guide a new observation, never a grasp. The initial
    # level base has zero yaw, so choose the nearer of the two symmetric turns.
    fk = model.fk(arm=arm)
    tcp, optical = fk["gripper_tcp_link"], fk["wrist_camera_optical_link"]
    anchor, axes, count = _view_frame(points, tcp, profile)
    hand = calibrated_hand(model)
    # Ignore isolated pixels. Require a visible span along the target at least
    # as long as one pad is wide and two search steps across it.
    lo, hi = np.quantile((points - anchor) @ axes[:, 1:], [.01, .99], axis=0)
    if hi[1] - lo[1] < np.ptp(hand.fingers_open[:, :, 2]) or hi[0] - lo[0] < 2 * SEARCH_STEP_M:
        raise ValueError("geometry_search_viewpoint_insufficient_visible_span")
    forward = axes[:, 2]
    yaw = float(np.arctan2(forward[1], forward[0]))
    rotation = Rotation.from_euler("z", yaw).as_matrix()
    position = anchor - rotation @ tcp[:3, 3]
    position[2] = home[2]
    camera = np.eye(4)
    camera[:3] = rotation @ optical[:3]

    corners = np.array([list(product(*zip(lo, hi))) for lo, hi in hand.fingers_open])
    # The same open fingers are close to the camera while observing. Keep
    # their images clear of both the target and the future insertion volume.
    pads = (corners + hand.tip_offset) @ tcp[:3, :3].T + tcp[:3, 3]
    blocked = [_bounds(pad, optical, k) for pad in pads]
    insertion = SEARCH_STEP_M * np.floor(np.ptp(hand.band) / SEARCH_STEP_M)
    prospective = anchor + (corners.reshape(-1, 3) + [insertion, 0., 0.]) @ axes.T
    region = np.vstack((points, prospective))
    # The offset between camera and TCP puts the target inside the oblique field
    # of view. Increase it only if an image edge is still too close.
    length = np.ptp((points - anchor) @ forward)
    reserve = 16 if np.any(mask[[0, -1]]) or np.any(mask[:, [0, -1]]) else 8
    for extra in np.arange(0., length / 2 + SEARCH_STEP_M, SEARCH_STEP_M):
        goal = position + extra * forward
        camera[:3, 3] = goal + rotation @ optical[:3, 3]
        lo, hi = _bounds(region, camera, k)
        margin = min(lo.min(), (np.array(depth.shape[::-1]) - 1 - hi).min())
        if margin < reserve or any(np.maximum(a - hi, lo - b).max() < reserve for a, b in blocked):
            continue
        return dict(position=goal, yaw=yaw, reason=str(failure).split(":", 1)[0],
                    surface_world_m=anchor.tolist(), top_samples=count, image_margin_px=float(margin),
                    longitudinal_offset_m=float((camera[:3, 3] - anchor) @ forward),
                    projected_insertion_m=float(insertion))
    raise ValueError("geometry_search_viewpoint_no_clear_framing")
