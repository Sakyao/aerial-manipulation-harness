"""Expert setup and input checks for independent X650 grasp stages.

The station planner runs before the first render. Only the expert and the
auditor see the target envelope, actor landmark and unfiltered instance mask.
Neither planner nor auditor invokes a grasp generator or a task judge.
"""
from itertools import product

import numpy as np
from scipy.ndimage import label

from ..unified.missions import STATION_JITTER_M
from . import delivery, rgbd
from .targets import base_for_pad_center


RULE = "x650-expert-view-1"
PLAN_INSET = 24
MIN_BORDER = 8
MIN_AREA = 64
MIN_CONNECTED = .98
MAX_STATION_ERROR_M = .015
STATE = ("base_position", "base_rotation", "velocity", "angular_velocity", "arm", "fingers", "tilt")
SENSOR = ("rgb", "depth", "mask", "K", "camera_to_world")
SHAPE = (rgbd.WRIST_SIZE, rgbd.WRIST_SIZE)
CORNERS = np.array(list(product((-1, 1), repeat=3)))


def station_correction(model, size, height):
    """Minimum shift keeping the jitter-expanded world box inside the image.

    At zero heading the horizontal part of the optical axis gives the
    direction to compensate. In homogeneous image coordinates each of the
    four image constraints is linear in the translation. Intersect the
    feasible intervals for all eight corners, without taking a test image.
    """
    size = np.asarray(size, float)
    if (size.shape != (3,) or not np.isfinite(size).all() or (size <= 0).any()
            or not np.isfinite(height) or height <= size[2]/2):
        raise ValueError("Invalid overhead envelope")
    fk = model.fk(arm=delivery.ARM)
    camera = fk["wrist_camera_optical_link"]
    origin = camera[:3, 3]-fk["gripper_tcp_link"][:3, 3]+[0., 0., height]
    direction = -camera[:3, 2].copy()
    direction[2] = 0.
    direction /= max(np.linalg.norm(direction), 1.e-9)
    corners = CORNERS*(size/2+[STATION_JITTER_M, STATION_JITTER_M, 0.])
    low, high = PLAN_INSET, rgbd.WRIST_SIZE-1-PLAN_INSET
    planes = np.array([[1., 0., -low], [-1., 0., high],
                       [0., 1., -low], [0., -1., high], [0., 0., 1.]])
    projection = planes @ rgbd.wrist_intrinsics() @ camera[:3, :3].T
    intercept = np.min((corners-origin) @ projection.T, axis=0)
    intercept[-1] -= .01  # nearest allowed optical depth
    slope = -projection @ direction
    lower, upper = 0., np.inf
    for a, b in zip(intercept, slope):
        if b > 1.e-9:
            lower = max(lower, -a/b)
        elif b < -1.e-9:
            upper = min(upper, -a/b)
        elif a < 0:
            raise ValueError("No feasible overhead framing")
    if lower > upper:
        raise ValueError("No feasible overhead framing")
    return lower*direction


def overhead_home(model, case, report):
    """Keep the sampled XY offset and height. Never track a settled object."""
    name = case["target"]
    offset = np.asarray(case["tool_offset_m"], float)
    shift = station_correction(model, report["sizes"][name], offset[2])
    tcp = np.asarray(report["objects"][name])+offset+shift
    return base_for_pad_center(model, tcp, yaw=0., arm=delivery.ARM)


def _numeric(a, shape):
    return a.shape == shape and a.dtype.kind in "fiu" and np.isfinite(a).all()


def _rotation(r):
    return (_numeric(r, (3, 3)) and np.allclose(r.T @ r, np.eye(3), rtol=0., atol=1.e-5)
            and np.linalg.det(r) > 0)


def image_checks(frame, *, historical=False):
    """Check one unaltered sensor packet. A legacy audit cannot certify entry."""
    reasons, info = [], {}
    rgb, depth, mask, k, pose = (np.asarray(frame.get(key)) for key in SENSOR)
    if rgb.shape != (*SHAPE, 3) or rgb.dtype != np.uint8 or not np.ptp(rgb):
        reasons.append("invalid_rgb")
    if not _numeric(k, (3, 3)) or not np.allclose(k, rgbd.wrist_intrinsics(), rtol=0., atol=1.e-3):
        reasons.append("invalid_intrinsics")
    if (not _numeric(pose, (4, 4)) or not _rotation(pose[:3, :3])
            or not np.allclose(pose[3], [0., 0., 0., 1.], rtol=0., atol=1.e-7)):
        reasons.append("invalid_extrinsics")
    if depth.shape != SHAPE or depth.dtype.kind != "f":
        reasons.append("invalid_depth")
    if (mask.shape != SHAPE or mask.dtype.kind not in "bui"
            or not np.isin(mask, (0, 1)).all()):
        return dict(info, reasons=[*reasons, "invalid_mask"])
    instance = np.asarray(frame.get("instance", mask if historical else None))
    if instance.shape != SHAPE or instance.dtype != np.bool_:
        return dict(info, reasons=[*reasons, "missing_instance"])
    if not np.array_equal(mask, instance):
        reasons.append("instance_mismatch")
    y, x = np.nonzero(instance)
    info["pixels"] = len(y)
    if not len(y):
        return dict(info, reasons=[*reasons, "empty_instance"])
    info["margins_px"] = [int(v) for v in (x.min(), y.min(), SHAPE[1]-1-x.max(), SHAPE[0]-1-y.max())]
    border = min(info["margins_px"])
    if border < MIN_BORDER:
        reasons.append("touches_border" if border == 0 else "insufficient_margin")
    if len(y) < MIN_AREA:
        reasons.append("insufficient_area")
    components = label(instance, structure=np.ones((3, 3)))[0]
    info["connected_fraction"] = float(np.bincount(components[instance]).max()/len(y))
    if info["connected_fraction"] < MIN_CONNECTED:
        reasons.append("fragmented_instance")
    if "invalid_depth" not in reasons:
        z = depth[instance]
        info["valid_depth_pixels"] = int(np.count_nonzero(np.isfinite(z) & (z > .01) & (z < 1000.)))
        if info["valid_depth_pixels"] != len(y):
            reasons.append("missing_target_depth")
    return dict(info, reasons=reasons)


def inspect(model, packet, expected_arm, *, expected_base):
    """Qualify a live or archived expert entry independently of its outcome."""
    report = image_checks(packet)
    errors = report["reasons"]
    for key, minimum in (("frame", 1), ("tick", 0)):
        value = np.asarray(packet.get(key))
        if value.shape or value.dtype.kind not in "ui" or value < minimum:
            errors.append("invalid_"+key)
    state = tuple(np.asarray(packet.get(k)) for k in STATE)
    shapes = ((3,), (3, 3), (3,), (3,), (3,), (2,), (4,))
    if not all(_numeric(v, s) for v, s in zip(state, shapes)) or not _rotation(state[1]):
        errors.append("invalid_robot_state")
    else:
        report["station_error_m"] = float(np.linalg.norm(state[0]-expected_base))
        if not np.isfinite(report["station_error_m"]) or report["station_error_m"] > MAX_STATION_ERROR_M:
            errors.append("off_station")
        if np.linalg.norm(state[2]) > .05 or np.linalg.norm(state[3]) > .1:
            errors.append("unsettled_robot")
        if (np.max(np.abs(state[4]-expected_arm)) > np.deg2rad(2)
                or np.linalg.norm(state[1]-np.eye(3)) > 2*np.sin(np.deg2rad(2)/2)*np.sqrt(2)):
            errors.append("unexpected_attitude")
        if np.max(np.abs(state[5]-.031)) > .001:
            errors.append("gripper_not_open")
        if ("invalid_extrinsics" not in errors and not np.allclose(
                packet["camera_to_world"], rgbd.wrist_pose(model, state), rtol=0., atol=1.e-4)):
            errors.append("camera_fk_mismatch")
    # A foreground obstacle hiding the workpiece's reference centre can
    # leave a large, connected mask well inside the sensor boundaries.
    center = np.asarray(packet.get("landmark"))
    if not _numeric(center, (3,)):
        errors.append("missing_landmark")
    elif not errors:
        pose = packet["camera_to_world"]
        q = packet["K"] @ (pose[:3, :3].T @ (center-pose[:3, 3]))
        if q[2] <= .01:
            errors.append("landmark_behind_camera")
        else:
            x, y = np.rint(q[:2]/q[2]).astype(int)
            if not (0 <= x < SHAPE[1] and 0 <= y < SHAPE[0] and packet["instance"][y, x]):
                errors.append("landmark_occluded")
    return dict(report, rule=RULE, qualified=not errors)
