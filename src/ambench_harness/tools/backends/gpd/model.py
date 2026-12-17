import os
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from ambench_harness.tools.gripper import _collision_vertices

ROOT = Path(os.environ.get("AERIAL_HARNESS_ROOT", Path(__file__).resolve().parents[5]))


def R(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()


def tf(r=None, x=(0, 0, 0)):
    t = np.eye(4)
    if r is not None:
        t[:3, :3] = r
    t[:3, 3] = x
    return t


def pose(p):
    return tf(R(p[3:7]), p[:3])


def frame(p, q):
    return tf(Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix(), p)


class Robot:
    def __init__(self, platform, cfg):
        self.hexa = platform == "fa_hexa"
        self.asset = asset = ROOT / cfg["asset"]
        stage = Usd.Stage.Open(str(asset))
        cache = UsdGeom.XformCache()
        prims = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        self.names = (
            [
                "base_link",
                "arm_base_link",
                "arm_link1_pitch_link",
                "arm_link2_pitch_link",
                "arm_link3_pitch_link",
                "arm_link4_roll_link",
                "ee_link",
                "manipulation_lfinger_link",
                "manipulation_rfinger_link",
            ]
            if self.hexa
            else ["chassis"]
            + ["panda_link" + str(i) for i in range(8)]
            + ["panda_hand", "panda_leftfinger", "panda_rightfinger"]
        )
        self.base = self.names[0]
        self.palm = self.names[-3]
        self.tcp = (
            tf()
            if self.hexa
            else tf(np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]), [0, 0, 0.065])
        )

        self.limits = []
        self.chain = []
        self.mesh = {}
        for name in self.names:
            # The Panda chassis uses the separate primitive collision model.
            if name != "chassis":
                self.mesh[name] = _collision_vertices(prims[name], cache)
        for child in self.names[1:]:
            parent = self.names[self.names.index(child) - 1] if child != self.names[-1] else self.palm
            for p in stage.Traverse():
                if not p.IsA(UsdPhysics.Joint):
                    continue
                j = UsdPhysics.Joint(p)
                names = [
                    str(l.GetTargets()[0]).split("/")[-1] if l.GetTargets() else "-"
                    for l in [j.GetBody0Rel(), j.GetBody1Rel()]
                ]
                if set(names) != {child, parent}:
                    continue
                a = frame(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
                b = frame(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
                if names[1] != child:
                    a, b = b, a
                axis = None
                opening = None
                if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint):
                    v = np.eye(3)["XYZ".index(p.GetAttribute("physics:axis").Get())]
                    hi = p.GetAttribute("physics:upperLimit").Get()
                    if p.IsA(UsdPhysics.RevoluteJoint):
                        self.limits.append(np.deg2rad([p.GetAttribute("physics:lowerLimit").Get(), hi]))
                        axis = v
                    else:
                        opening = v * hi
                if child == "panda_link0":
                    x, y = [np.array(cache.GetLocalToWorldTransform(prims[z])).T for z in (parent, child)]
                    a = tf(
                        Rotation.from_matrix(np.linalg.inv(x[:3, :3]) @ y[:3, :3]).as_matrix(),
                        y[:3, 3] - x[:3, 3],
                    )
                    b = np.eye(4)
                self.chain.append((child, parent, a, np.linalg.inv(b), axis, opening))
                break
            else:
                raise ValueError(child)
        self.limits = np.array(self.limits)
        if self.hexa:
            bound = np.deg2rad(cfg["joint_limit_deg"])
            self.limits = np.clip(self.limits, -bound, bound)
        if len(self.limits) != (4 if self.hexa else 7):
            raise ValueError("Unexpected arm model")

    def fk(self, q):
        Q = iter(q)
        T = {self.base: np.eye(4)}
        for name, parent, a, b, axis, opening in self.chain:
            m = a
            if axis is not None:
                m = m @ tf(Rotation.from_rotvec(axis * next(Q)).as_matrix())
            if opening is not None:
                m = m @ tf(x=opening)
            T[name] = T[parent] @ m @ b
        return T[self.palm] @ self.tcp, T
