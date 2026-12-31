"""Physical aperture and collision envelopes from the benchmark's gripper assets."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import GripperGeometry

# Judge tolerance is on the sum of joint travel, independent of residual pad gap.
# Grasp, transport and release must use the same mechanical end stops.
JAW_STOP_MARGIN_M = .002


def held_width(hand, travel):
    return hand.closed_width + JAW_STOP_MARGIN_M < travel < hand.open_width - JAW_STOP_MARGIN_M


CALIBRATED_METHODS = {"geometry", "ggcnn"}
# The on-board arm controls the tool frame 65 mm ahead of panda_hand.
# Shared tool axes are hand +Z, +Y and -X.
_PANDA_AXES = ((0., 0., -1.), (0., 1., 0.), (1., 0., 0.))


@dataclass(frozen=True)
class CalibratedGripper(GripperGeometry):
    """Bounds in the shared fingertip-reference frame, indexed by physical jaw side."""

    palm: np.ndarray
    fingers_closed: np.ndarray
    fingers_open: np.ndarray
    source: str
    band: tuple[float, float] | None = None
    wrist: np.ndarray | None = None
    joint_order: tuple = (0, 1)
    joint_stops: tuple = ()
    hulls: tuple = ()
    open_vertices: tuple = ()

    @property
    def front(self):
        return float(self.tip_offset[0] + self.fingers_open[:, 1, 0].min())

    @property
    def center(self):
        if self.band is None:
            raise ValueError("No verified contact patch for this gripper")
        return sum(self.band) / 2

    @property
    def symmetric(self):
        def matches(pair):
            opposite = np.sort(pair[0] * [1., -1., -1.], axis=0)
            return np.allclose(opposite, pair[1], atol=.0001, rtol=0)
        return (self.band is not None and self.wrist is not None
                and matches(self.fingers_closed) and matches(self.fingers_open))

    def fingers(self, command):
        return self.fingers_closed + ((np.clip(command, -1., 1.) + 1.) / 2) * (
            self.fingers_open - self.fingers_closed)

    def measured_fingers(self, joints):
        limits = np.asarray(self.joint_stops)
        values = np.asarray(joints, dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or limits.shape != (2, 2):
            raise ValueError("Two measured finger positions required")
        # Do not clip actual excursions at the joint stops.
        fraction = ((values - limits[:, 0]) / np.diff(limits, axis=1).ravel())[list(self.joint_order)]
        return self.fingers_closed + fraction[:, None, None] * (self.fingers_open - self.fingers_closed)

    def aperture(self, command):
        left, right = self.fingers(command)
        return max(0., float(right[0, 1] - left[1, 1]))

    def command_for_aperture(self, aperture):
        # Raw gaps retain the sign at the closed limit, where collision meshes
        # can overlap slightly. Interpolate before applying the actuator limits.
        left, right = self.fingers_closed
        closed_gap = right[0, 1] - left[1, 1]
        span = self.aperture(1.) - closed_gap
        return float(np.clip(2 * (aperture - closed_gap) / span - 1., -1., 1.))

    def aperture_from_measurement(self, joint_sum):
        fraction = (joint_sum - self.closed_width) / (self.open_width - self.closed_width)
        return self.aperture(2 * fraction - 1.)


def panda_gripper(root, nominal):
    return _load(
        str(Path(root) / "amg_generated/airvla_quad_panda.usda"), "panda_hand",
        ("panda_finger_joint1", "panda_finger_joint2"), _PANDA_AXES,
        (.065, 0., 0.), tuple(nominal.tip_offset), None,
    )


def ambench_gripper(spec, joint_limits):
    # The Scorpion profiles use the same two prismatic joints and ee_link.
    return _load(str(Path(spec.asset.spawn.usd_path).resolve()), spec.ee_body_name,
                 tuple(spec.gripper.joint_names), tuple(map(tuple, np.eye(3))),
                 (0., 0., 0.), tuple(spec.end_effector.tool_tip_offset_local),
                 tuple(map(tuple, joint_limits)))


@lru_cache(maxsize=8)
def _load(asset, palm_name, joint_names, axes, tool_in_shared, tip_in_tool, joint_limits):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(asset)
    if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.):
        raise ValueError("Gripper model expects a metre-scale articulation")
    visible = {prim.GetName(): prim for prim in stage.Traverse()}
    palm = visible[palm_name]
    if len(joint_names) != 2:
        raise ValueError("Expected two independently commanded prismatic finger joints")
    cache = UsdGeom.XformCache()
    reference = np.add(tool_in_shared, tip_in_tool)
    axes = np.asarray(axes)
    def hull(vertices):
        from scipy.spatial import ConvexHull
        return np.unique(ConvexHull(vertices - vertices.min(axis=0)).equations.round(10), axis=0)
    palm_mesh = _collision_vertices(palm, cache) @ axes - reference
    palm_box = _bounds(palm_mesh)
    hulls, open_vertices = [], []
    closed, opened, pads = [], [], []
    limits = []
    for i, name in enumerate(joint_names):
        joint = UsdPhysics.PrismaticJoint(visible[name])
        parents = joint.GetBody0Rel().GetTargets()
        if not joint or parents != [palm.GetPath()]:
            raise ValueError(f"{name} is not a prismatic joint on the expected palm")
        finger = stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
        vertices = _collision_vertices(finger, cache)
        rot0, rot1 = (_rotation(quat.Get()) for quat in (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr()))
        pos0, pos1 = (np.asarray(pos.Get()) for pos in (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr()))
        neutral = rot0.apply(rot1.inv().apply(vertices - pos1)) + pos0
        axis = np.eye(3)["XYZ".index(str(joint.GetAxisAttr().Get()))]
        direction = rot0.apply(axis) @ axes
        if not np.isclose(abs(direction[1]), 1., atol=1e-5):
            raise ValueError(f"{name} does not slide along the closing axis")
        lower, upper = ((joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get())
                        if joint_limits is None else (joint_limits[0][i], joint_limits[1][i]))
        limits.append((lower, upper))
        vertices_shared = neutral @ axes - tool_in_shared
        bounds = _bounds(vertices_shared - tip_in_tool)
        hulls.append(hull(vertices_shared))
        open_vertices.append(vertices_shared - tip_in_tool + upper * direction)
        pads.append(_inner_patch(vertices_shared, palm_name))
        closed.append(bounds + lower * direction)
        opened.append(bounds + upper * direction)
    order = np.argsort(np.asarray(opened)[:, :, 1].mean(axis=1))
    band = wrist = None
    if all(p is not None for p in pads):
        band = (max(p[0] for p in pads), min(p[1] for p in pads))
        wrist = _wrist_bounds(stage, visible, palm, axes, reference, cache)
    model = CalibratedGripper(np.asarray(tip_in_tool), *np.sum(limits, axis=0), palm_box,
                             np.asarray(closed)[order], np.asarray(opened)[order], Path(asset).name,
                             band, wrist, tuple(map(int, order)), tuple(limits),
                             (hulls[order[0]], hulls[order[1]], hull(palm_mesh)),
                             (open_vertices[order[0]], open_vertices[order[1]], palm_mesh))
    if model.aperture(1.) <= model.aperture(-1.):
        raise ValueError("Gripper asset does not open with the configured actuator commands")
    return model


def _rotation(quat):
    return Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])


def _collision_vertices(body, cache):
    from pxr import Usd, UsdGeom, UsdPhysics

    vertices = []
    world_to_body = cache.GetLocalToWorldTransform(body).GetInverse()
    for mesh in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if not mesh.IsA(UsdGeom.Mesh):
            continue
        collider = mesh
        while collider != body and not collider.HasAPI(UsdPhysics.CollisionAPI):
            collider = collider.GetParent()
        if collider == body or not UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get():
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(mesh) * world_to_body)
        vertices.append(np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3])
    if not vertices:
        raise ValueError(f"No enabled collision mesh found under {body.GetPath()}")
    return np.concatenate(vertices)


def _bounds(vertices):
    return np.array([vertices.min(axis=0), vertices.max(axis=0)])

def _inner_patch(xyz, name):
    """Calibrated CAD landmarks in TCP meters. Reject mismatched mesh revisions."""
    side = np.sign(np.mean(xyz[:, 1]))
    y = side * xyz[:, 1]
    # 0.1 mm covers the tessellation/runout of the inner pad plane.
    inner = xyz[y <= y.min() + .0001]
    if name == "ee_link":
        # The two 1300 mm² triangles form the full-width 100 x 26 mm pad.
        # Narrow rails proximal to them must not enter the contact estimate.
        limits = []
        for x in (.094, .194):
            edge = inner[np.abs(inner[:, 0] - x) < .0001]
            if not len(edge) or np.ptp(edge[:, 2]) < .0259:
                return None
            limits.append(float(np.mean(edge[:, 0])))
        return tuple(limits)
    if name == "panda_hand":
        a, b = np.min(inner[:, 0]), np.max(inner[:, 0])
        if np.allclose([a, b], [.02965, .04715], atol=.0001):
            return float(a), float(b)
    return None


def _wrist_bounds(stage, visible, palm, axes, reference, cache):
    from pxr import UsdPhysics
    name = "panda_hand_joint" if palm.GetName() == "panda_hand" else "ee_fixed"
    if name not in visible or not visible[name].IsA(UsdPhysics.FixedJoint):
        return None
    joint = UsdPhysics.FixedJoint(visible[name])
    if joint.GetBody1Rel().GetTargets() != [palm.GetPath()]:
        return None
    parent = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
    try:
        verts = _collision_vertices(parent, cache)
    except ValueError:
        return None
    # Fixed body0 (wrist) to body1 (palm), then shared fingertip coordinates.
    x = _rotation(joint.GetLocalRot0Attr().Get()).inv().apply(verts - np.array(joint.GetLocalPos0Attr().Get()))
    x = _rotation(joint.GetLocalRot1Attr().Get()).apply(x) + np.array(joint.GetLocalPos1Attr().Get())
    return _bounds(x @ axes - reference)
