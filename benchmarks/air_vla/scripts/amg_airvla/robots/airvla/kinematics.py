"""Panda kinematics read from USD joint frames; no hard-coded DH convention."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def matrix(pos, quat):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
    t[:3, 3] = pos
    return t

class PandaKinematics:
    toolOffset = 0.065

    def __init__(self, asset):
        from pxr import Usd, UsdGeom, UsdPhysics
        s = Usd.Stage.Open(str(asset))
        cache = UsdGeom.XformCache()
        base = np.array(cache.GetLocalToWorldTransform(s.GetPrimAtPath('/AirVla/Geometry/chassis'))).T
        mount = np.array(cache.GetLocalToWorldTransform(s.GetPrimAtPath('/AirVla/Geometry/panda_link0'))).T
        self.mount = np.linalg.inv(base) @ mount
        self.mount[:3, :3] = Rotation.from_matrix(self.mount[:3, :3]).as_matrix()
        self.mount[:3, 3] = mount[:3, 3] - base[:3, 3]
        self.frames = []
        lo = []
        hi = []
        for i in range(1, 8):
            p = next((p for p in s.Traverse() if p.GetName() == f'panda_joint{i}'))
            j = UsdPhysics.RevoluteJoint(p)
            a = matrix(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
            b = matrix(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
            axis = {'X': 0, 'Y': 1, 'Z': 2}[str(j.GetAxisAttr().Get())]
            self.frames.append((a, np.linalg.inv(b), np.eye(3)[axis]))
            lo.append(j.GetLowerLimitAttr().Get())
            hi.append(j.GetUpperLimitAttr().Get())
        p = next((p for p in s.Traverse() if p.GetName() == 'panda_hand_joint'))
        j = UsdPhysics.Joint(p)
        self.hand = matrix(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()) @ np.linalg.inv(matrix(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()))
        self.lower = np.deg2rad(lo)
        self.upper = np.deg2rad(hi)
        self.centers = {p.GetName(): np.asarray(UsdPhysics.MassAPI(p).GetCenterOfMassAttr().Get() or (0, 0, 0), dtype=float) for p in s.Traverse() if p.GetName().startswith('panda_') and p.HasAPI(UsdPhysics.RigidBodyAPI)}
        self.tool_rotation = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)
        self.nominal = np.deg2rad([0, -30, 0, -130, 0, 30, 45])

    @staticmethod
    def quaternionToMatrix(q):
        return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]]).as_matrix()

    @staticmethod
    def matrixToQuaternion(r):
        return Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]]

    def local(self, joints, toolOffset=None, jacobian=False):
        """Return the tool transform in the upright chassis frame, optionally with its geometric Jacobian."""
        t = self.mount.copy()
        origins = []
        axes = []
        for q, (a, b, axis) in zip(joints, self.frames):
            t = t @ a
            origins.append(t[:3, 3].copy())
            axes.append(t[:3, :3] @ axis)
            m = np.eye(4)
            m[:3, :3] = Rotation.from_rotvec(axis * q).as_matrix()
            t = t @ m @ b
        t = t @ self.hand
        t[:3, 3] += t[:3, :3] @ np.array([0.0, 0.0, self.toolOffset if toolOffset is None else toolOffset])
        t[:3, :3] = t[:3, :3] @ self.tool_rotation
        if not jacobian:
            return t
        j = np.zeros((6, 7))
        for i, (o, a) in enumerate(zip(origins, axes)):
            j[:3, i] = np.cross(a, t[:3, 3] - o)
            j[3:, i] = a
        return (t, j)

    def arm_mass_moment(self, joints, masses):
        """Return the Panda mass-weighted COM offset used by the aggregate-COM controller."""
        t = self.mount.copy()
        result = masses['panda_link0'] * (t[:3, 3] + t[:3, :3] @ self.centers['panda_link0'])
        for i, (q, (a, b, axis)) in enumerate(zip(joints, self.frames), 1):
            m = np.eye(4)
            m[:3, :3] = Rotation.from_rotvec(axis * q).as_matrix()
            t = t @ a @ m @ b
            name = 'panda_link' + str(i)
            result += masses[name] * (t[:3, 3] + t[:3, :3] @ self.centers[name])
        t = t @ self.hand
        for name in ['panda_hand', 'panda_leftfinger', 'panda_rightfinger']:
            result += masses[name] * (t[:3, 3] + t[:3, :3] @ self.centers[name])
        return result

    def forwardKinematics(self, basePos, baseQuat, joints, toolOffset=None):
        t = self.local(joints, toolOffset)
        r = self.quaternionToMatrix(baseQuat)
        p = np.asarray(basePos) + r @ t[:3, 3]
        rr = r @ t[:3, :3]
        return (p, self.matrixToQuaternion(rr), rr)

