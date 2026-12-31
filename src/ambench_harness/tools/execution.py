"""Robot-side grasp execution, with opt-in reproduction of archived trials."""
import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import ToolUnavailable

MODES = {
    "planar_reference": ("reference_surface", "contact_center"),
    "closure_check": ("legacy", "measured_contact_region", "position_or_contact"),
    "orientation": ("legacy", "symmetric_feasible"),
    "self_filter": ("auto", "raw", "robot_geometry", "legacy"),
    "approach": ("position", "force_guarded"),
}


def settings(data):
    if not isinstance(data, dict) or data.keys() - MODES.keys() - {"historical"}:
        raise ValueError("Unknown grasp_execution option")
    historical = data.get("historical", False)
    if not isinstance(historical, bool):
        raise ValueError("historical must be a boolean")
    result = {"historical": True} if historical else {}
    for key, choices in MODES.items():
        value = data.get(key, "legacy" if key == "self_filter" and historical else choices[0])
        if value not in choices:
            raise ValueError(f"Invalid {key}: {value!r}")
        result[key] = value
    if result["closure_check"] == "position_or_contact" and result["approach"] != "force_guarded":
        raise ValueError("position_or_contact requires force_guarded")
    return result


def execution_target(backend, original, frame, hand, options):
    if backend not in ("ggcnn", "grconvnet_v2") or options.get("planar_reference") != "contact_center":
        return original
    if getattr(hand, "band", None) is None:
        raise ToolUnavailable("uncalibrated_contact_region")
    return original + frame[:, 0] * (hand.tip_offset[0] - hand.center)


def record_reference(record, backend, hand, view, frame, point, diagnostics):
    if getattr(hand, "band", None) is None:
        return
    record.update(contact_band_tcp_m=list(hand.band), front_tcp_m=hand.front, center_tcp_m=hand.center)
    if backend in ("ggcnn", "grconvnet_v2"):
        patch = diagnostics.get("planar_grasp", {})
        if "surface_depth_m" in patch:
            # Undo any Baxter projection offset on all three coordinates.
            point = point * (patch["surface_depth_m"] / point[2])
    elif backend != "geometry":
        # 6D detectors do not supply a corresponding visible surface pixel.
        return
    surface = view.origin + view.optical_to_local @ point
    forward = view.optical_to_local @ frame[:, 0]
    goal = np.asarray(record["ee_goal_local"][:3])
    record.update(surface_local_m=surface.tolist(),
                  planned_tip_insertion_m=float((goal - surface) @ forward + hand.front),
                  planned_pad_insertion_m=float((goal - surface) @ forward + hand.center))


def measured_geometry(hand, pose, joints, selected):
    """Transform both inside finger edges at their measured, independent joint positions."""
    rotation = Rotation.from_quat(np.roll(pose[3:7], -1)).as_matrix()
    goal = np.asarray(selected["ee_goal_local"])
    desired = Rotation.from_quat(np.roll(goal[3:7], -1)).as_matrix()
    axis = desired[:, 0]
    boxes = hand.measured_fingers(joints)
    edges = np.array([boxes[0, 1, 1], boxes[1, 0, 1]])
    tips = pose[:3] + np.c_[boxes[:, 1, 0] + hand.tip_offset[0], edges, [0., 0.]] @ rotation.T
    pads = pose[:3] + np.c_[[hand.center]*2, edges, [0., 0.]] @ rotation.T
    error = (pads.mean(axis=0) - goal[:3]) @ desired - [hand.center, 0., 0.]
    info = dict(tcp_local=pose[:7].tolist(), finger_joints_m=np.asarray(joints).tolist(),
                tips_local_m=tips.tolist(), pads_local_m=pads.tolist(),
                aperture_m=float(edges[1]-edges[0]), axial_error_m=float(error[0]),
                lateral_error_m=float(np.linalg.norm(error[1:])),
                angle_error_rad=float(Rotation.from_matrix(desired.T @ rotation).magnitude()))
    if "initial_quat_wxyz" in selected:
        start = Rotation.from_quat(np.roll(selected["initial_quat_wxyz"], -1))
        info["rotation_from_start_rad"] = float((start.inv() * Rotation.from_matrix(rotation)).magnitude())
    if "surface_local_m" in selected:
        surface = np.asarray(selected["surface_local_m"])
        info.update(actual_tip_insertion_m=float(np.min((tips - surface) @ axis)),
                    actual_pad_insertion_m=float(np.min((pads - surface) @ axis)))
    return info


def closure_limits(hand):
    """Lengths in metres, angular error in radians, speed in m/s."""
    length = hand.band[1] - hand.band[0]
    thickness = float(np.min(hand.fingers_open[:, 1, 2] - hand.fingers_open[:, 0, 2]))
    # 5 mm precision-envelope cap; reserve at least 3/4 of each pad dimension.
    axial = min(.005, length / 4)
    lateral = min(.005, thickness / 4)
    return dict(axial_m=axial, lateral_m=lateral,
                angle_rad=min(.08, float(np.arctan2(lateral, hand.front))),
                speed_m_s=min(.025, axial / .15))


class ClosureGate:
    """Measure both pad centres every control tick, including the first close tick."""
    def __init__(self):
        self.previous = None

    def check(self, t, hand, pose, joints, selected, log, *, guard=None):
        if getattr(hand, "band", None) is None or joints is None:
            return "missing_measured_hand"
        if (np.shape(pose) not in ((7,), (8,)) or np.shape(joints) != (2,)
                or not np.all(np.isfinite(pose)) or not np.all(np.isfinite(joints))
                or abs(np.linalg.norm(pose[3:7])-1.) > 1.e-4):
            return "invalid_measured_hand"
        state = measured_geometry(hand, pose, joints, selected)
        points = np.array(state["pads_local_m"])
        speed = None
        if self.previous is not None:
            time, prev = self.previous
            if t > time:
                speed = float(np.max(np.linalg.norm(points-prev, axis=1)) / (t-time))
        self.previous = t, points
        limits = closure_limits(hand)
        state.update(speed_m_s=speed, time_s=float(t))
        reason = None
        if guard is not None and guard.planar:
            # Pad geometry is diagnostic here. The executor checks normal arrival.
            log.update(last_gate=state, closure_block=None)
            return None
        if abs(state["axial_error_m"]) > limits["axial_m"]:
            reason = "axial_error"
        elif state["lateral_error_m"] > limits["lateral_m"]:
            reason = "lateral_error"
        elif state["angle_error_rad"] > limits["angle_rad"]:
            reason = "attitude_error"
        elif "surface_local_m" in selected and (
                state["actual_tip_insertion_m"] <= 0 or
                state["actual_tip_insertion_m"] < selected["planned_tip_insertion_m"] - limits["axial_m"]):
            reason = "insufficient_insertion"
        elif abs(state["aperture_m"] - selected["pregrasp_aperture_target_m"]) > .002:
            reason = "aperture_error"
        elif speed is None or speed > limits["speed_m_s"]:
            reason = "moving"
        log.update(closure_limits=limits, last_gate=state, closure_block=reason)
        return reason
