"""X650 wrist calibration, optical-depth backprojection and robot self filtering.

No work order, grasp profile, simulator scene or object model enters this module.
"""
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..tools.backends.geometry_search import CLEARANCE_M as CLEARANCE
from ..tools.backends.grasp import cloud_from_view
from ..tools.gripper import CalibratedGripper
from ..tools.self_filter import without_current_gripper
from .model import GRIPPER_JOINTS, _origin


def calibrated_hand(model):
    """Convert the URDF wrist, camera and pad collision boxes to benchmark tip bounds."""
    root = ET.parse(model.path).getroot()
    stops = [(model.limits[name].lower, model.limits[name].upper) for name in GRIPPER_JOINTS]

    def bounds(frames, name, collision="collision"):
        box = root.find(f"link[@name='{name}']/{collision}")
        size = np.fromstring(box.find("geometry/box").get("size"), sep=" ")
        pose = np.linalg.inv(frames["gripper_tcp_link"]) @ frames[name] @ _origin(box)
        half = np.abs(pose[:3, :3]) @ size / 2
        return np.stack((pose[:3, 3] - half, pose[:3, 3] + half))

    def pads(grip):
        frames = model.fk(grip=grip)
        # benchmark sorts by increasing closing-axis position, right (negative Y) first.
        return np.stack([bounds(frames, "gripper_finger_" + side) for side in ("right", "left")])

    closed, opened = (pads(grip) for grip in stops[0])
    tip = np.array([opened[:, 1, 0].min(), 0., 0.])
    band = (float(opened[:, 0, 0].max()), float(tip[0]))
    wrist = model.fk()
    palm = bounds(wrist, "arm_wrist_link", "collision[@name='wrist_body_col']")
    camera = bounds(wrist, "arm_wrist_link", "collision[@name='gemini305_col']")
    return CalibratedGripper(tip, *np.sum(stops, axis=0), palm - tip, closed - tip, opened - tip,
                             model.path.name, band, camera - tip, (1, 0), tuple(stops))


def _reading(model, hand, depth, mask, K, camera_to_world, *, evidence):
    depth = np.asarray(depth, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    K = np.asarray(K, dtype=float)
    pose = np.asarray(camera_to_world, dtype=float)
    if depth.ndim != 2 or mask.shape != depth.shape or not mask.any():
        raise ValueError("geometry_search_requires_target_mask")
    if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[[0, 1], [1, 0]], 0.) or not np.allclose(K[2], [0., 0., 1.])):
        raise ValueError("geometry_search_invalid_intrinsics")
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0., 0., 0., 1.])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1.e-5)
            or np.linalg.det(pose[:3, :3]) <= 0):
        raise ValueError("geometry_search_invalid_camera_pose")
    clipped = bool(mask[[0, -1]].any() or mask[:, [0, -1]].any())
    if clipped and not evidence:
        raise ValueError("geometry_search_truncated_target")

    view = SimpleNamespace(depth=depth, intrinsic=K, optical_to_local=pose[:3, :3], origin=pose[:3, 3])
    scene, rows, cols = cloud_from_view(view)
    target = mask[rows, cols]
    if target.sum() < 12:
        raise ValueError("geometry_search_no_target_depth")
    # Both frames are rigidly attached to the wrist for every arm configuration.
    fk = model.fk()
    tcp = pose @ np.linalg.inv(fk["wrist_camera_optical_link"]) @ fk["gripper_tcp_link"]
    observation = SimpleNamespace(jaw_width=hand.open_width,
        pose=np.r_[tcp[:3, 3], np.roll(Rotation.from_matrix(tcp[:3, :3]).as_quat(), 1)])
    keep = without_current_gripper(scene, target, view, observation, hand)
    sample = SimpleNamespace(view=view, scene=scene, keep=keep, target=target, tcp=tcp, clipped=clipped,
                             points=scene[target] @ view.optical_to_local.T + view.origin)
    if evidence:
        sample.mask = mask
        sample.pixels = rows[target], cols[target]
        sample.hand_pixels = np.zeros_like(mask)
        sample.hand_pixels[rows[~keep], cols[~keep]] = True
    return sample


def _wrist_shell(model, reading):
    """Suppress only non-target returns on the URDF wrist's visual surface.

    The camera can see the wrist cover beyond its simplified collision box.
    An expanded collision box would also hide obstacles in the intervening air.
    """
    visual = ET.parse(model.path).find("link[@name='arm_wrist_link']/visual")
    mesh = visual.find("geometry/mesh")
    path = model.path.parent/mesh.get("filename")
    triangles = np.fromfile(path, offset=84, dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)),
                                                   ("attribute", "<u2")])["vertices"]
    fk = model.fk()
    transform = np.linalg.inv(fk["gripper_tcp_link"]) @ fk["arm_wrist_link"] @ _origin(visual)
    triangles = triangles*np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
    triangles = triangles @ transform[:3, :3].T + transform[:3, 3]
    view, tcp = reading.view, reading.tcp
    points = (reading.scene @ view.optical_to_local.T + view.origin - tcp[:3, 3]) @ tcp[:3, :3]
    lo, hi = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    candidates = np.flatnonzero(reading.keep & ~reading.target &
                                np.all((points >= lo-CLEARANCE) & (points <= hi+CLEARANCE), axis=1))
    if not len(candidates):
        return 0
    # Bounding spheres prune point/triangle pairs. Require Euclidean distance
    # within the same 1 mm shell as the existing hand filter.
    center = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles-center[:, None], axis=2).max(axis=1)
    ids = cKDTree(points[candidates]).query_ball_point(center, radii+CLEARANCE)
    pairs = np.array([(i, j) for i, near in enumerate(ids) for j in near], dtype=int)
    if not len(pairs):
        return 0
    i, j = pairs.T
    p = points[candidates[j]]
    a, b, c = triangles[i].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    scale = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(scale[:, None], 1e-14)
    on_face = (scale > 1e-14) & (abs(np.sum(normal*(p-a), axis=1)) <= CLEARANCE)
    near_edge = np.zeros(len(p), bool)
    for x, y in ((a, b), (b, c), (c, a)):
        edge, offset = y-x, p-x
        on_face &= np.sum(np.cross(edge, offset)*normal, axis=1) >= 0.
        t = np.sum(edge*offset, axis=1)/np.maximum(np.sum(edge*edge, axis=1), 1e-14)
        near_edge |= np.linalg.norm(offset-np.clip(t, 0., 1.)[:, None]*edge, axis=1) <= CLEARANCE
    removed = np.unique(candidates[j[on_face | near_edge]])
    reading.keep[removed] = False
    rows, cols = np.where(np.isfinite(view.depth) & (view.depth > 0))
    reading.hand_pixels[rows[removed], cols[removed]] = True
    return len(removed)
