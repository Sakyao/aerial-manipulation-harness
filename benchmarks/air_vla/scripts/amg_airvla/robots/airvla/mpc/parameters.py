"""Rigid-body prediction parameters: live PhysX inertials, USD joint geometry."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics
from ..kinematics import matrix


def rigid_matrix(value):
    a = np.asarray(value).T.copy()
    a[:3, :3] = Rotation.from_matrix(a[:3, :3]).as_matrix()
    return a


def body_parameters(asset, measured, finger_opening=.04):
    """Require measured inertials; never infer flight inertias from mesh bounds."""
    stage = Usd.Stage.Open(str(asset))
    cache = UsdGeom.XformCache()
    base = rigid_matrix(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/AirVla/Geometry/chassis')))
    result = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        name = prim.GetName()
        entry = dict(measured[name])
        entry['name'] = name
        if 'finger' in name:
            joint_name = 'panda_finger_joint1' if name=='panda_leftfinger' else 'panda_finger_joint2'
            j = UsdPhysics.PrismaticJoint(next(p for p in stage.Traverse() if p.GetName()==joint_name))
            a = matrix(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
            b = matrix(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
            shift = np.eye(4)
            shift[{'X':0,'Y':1,'Z':2}[str(j.GetAxisAttr().Get())], 3] = finger_opening
            entry['fixed_transform'] = (a@shift@np.linalg.inv(b)).tolist()
        elif not name.startswith('panda_'):
            entry['fixed_transform'] = (np.linalg.inv(base)@rigid_matrix(cache.GetLocalToWorldTransform(prim))).tolist()
        result.append(entry)
    return sorted(result, key=lambda b:b['name'])
