"""Kinematic X650 targets in one environment-local frame (metres, radians).

Assume a level base. The three arm axes are parallel to -Y. The tool's +X
approach and +Y jaw axes therefore follow Rz(yaw) Ry(-sum(arm)). The wrist
has no independent yaw or roll. These conversions do not check collisions,
flight bounds, or dynamic tracking.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .model import ARM_JOINTS, GRIPPER_JOINTS, WORK_ARM, _vector


def finger_travel(model, opening_m):
    """Convert the physical inner-face gap to a single mirrored joint position."""
    limit = model.limits[GRIPPER_JOINTS[0]]
    lo, hi = model.opening(limit.lower), model.opening(limit.upper)
    # Allow floating-point roundoff at the nominal 1.4 and 63.4 mm stops.
    if not np.isscalar(opening_m) or not lo - 1e-12 <= opening_m <= hi + 1e-12:
        raise ValueError(f"X650 opening must be between {lo:g} and {hi:g} m")
    return float(np.clip(limit.lower + (opening_m - lo) / 2, limit.lower, limit.upper))


def _level_tcp(model, yaw, arm):
    if not np.isscalar(yaw) or not np.isfinite(yaw):
        raise ValueError("Expected a finite yaw angle")
    arm = _vector(arm, 3, "arm")
    for name, angle in zip(ARM_JOINTS, arm):
        limit = model.limits[name]
        if not limit.lower <= angle <= limit.upper:
            raise ValueError(f"{name} target outside X650 limits")
    # On both URDFs this frame is centred between the pad collision faces,
    # 18 mm behind the leading edges, independent of symmetric jaw travel.
    tcp = model.fk(arm=arm)["gripper_tcp_link"]
    return Rotation.from_euler("z", yaw).as_matrix() @ tcp[:3]


def base_for_pad_center(model, center_m, *, yaw, arm=WORK_ARM):
    """Return base_link XYZ for a desired midpoint of the two inner pad faces."""
    return _vector(center_m, 3, "center_m") - _level_tcp(model, yaw, arm)[:, 3]


def base_for_tool_goal(model, goal, *, source_offset_m, yaw, arm=WORK_ARM):
    """Return base_link XYZ and per-finger travel for [XYZ, wxyz, jaw] goals.

    source_offset_m is the chosen operation point in the source tool frame.
    Use hand.tip_offset for benchmark transport, [hand.center, 0, 0] to preserve a
    calibrated contact centre, or zeros for an X650 TCP goal. The normalized
    jaw (-1 closed, +1 open) maps to X650 travel. To match a physical aperture
    across hands use finger_travel instead.
    """
    goal = _vector(goal, 8, "goal")
    if abs(np.linalg.norm(goal[3:7]) - 1.) > 1e-6:
        raise ValueError("Expected a unit tool quaternion in wxyz order")
    if not -1. <= goal[7] <= 1.:
        raise ValueError("Expected a normalized jaw command in [-1, 1]")
    target = Rotation.from_quat(np.roll(goal[3:7], -1)).as_matrix()
    tcp = _level_tcp(model, yaw, arm)
    if not np.allclose(target, tcp[:, :3], atol=1e-6, rtol=0):
        raise ValueError("Tool orientation incompatible with specified X650 yaw and arm")
    center = goal[:3] + target @ _vector(source_offset_m, 3, "source_offset_m")
    limit = model.limits[GRIPPER_JOINTS[0]]
    grip = limit.lower + (goal[7] + 1.) / 2 * (limit.upper - limit.lower)
    return center - tcp[:, 3], float(grip)
