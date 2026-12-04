"""Shared arm mounting transform for USD, numerical FK and symbolic MPC.

Below mount: rotate the entire arm 180 degrees about base X, and lower its
mounting plane 0.12 m. Original armBase X=0.088 is unchanged by this rotation.
"""
import numpy as np
from amg.core.model.kinematics import UamKinematics

MOUNTS = ('above', 'below')
BELOW_DROP_M = .12


def transform(name):
    if name not in MOUNTS:
        raise ValueError(f'Unknown arm mount {name}')
    return (np.diag([1.,-1.,-1.]), np.array([0.,0.,-BELOW_DROP_M])) if name == 'below' else (np.eye(3),np.zeros(3))


class MountedKinematics(UamKinematics):
    def __init__(self, mount='below'):
        self.mount = mount
        self.mount_rotation, self.mount_translation = transform(mount)

    def forwardKinematics(self, basePos, baseQuat, jointAngles, toolOffset=None):
        p, _, r = super().forwardKinematics(np.zeros(3),[1.,0,0,0],jointAngles,toolOffset)
        base_rotation = self.quaternionToMatrix(baseQuat)
        position = np.asarray(basePos) + base_rotation @ (self.mount_rotation @ p + self.mount_translation)
        rotation = base_rotation @ self.mount_rotation @ r
        return position, self.matrixToQuaternion(rotation), rotation


def mounted_mpc_type():
    # Keep acados imports out of offline USD/kinematics preparation.
    import casadi as ca
    from amg.core.control.mpc.ee_mpc import EeCentricMpc, MpcConfig

    class MountedMpc(EeCentricMpc):
        def __init__(self, mass, inertia, config=None, *, mount='below', **kwargs):
            self.mount = mount
            self.mount_kin = MountedKinematics(mount)
            config = self.mount_config(config if config is not None else MpcConfig())
            super().__init__(mass, inertia, config, **kwargs)

        def mount_config(self, config):
            from copy import copy
            config = copy(config)
            if self.mount == 'below':
                # Mirror the original relative-height envelope with the arm installation.
                # Leaving the above envelope clips the default below posture (-0.449 m).
                lower, upper = config.path_h_min, config.path_h_max
                config.path_h_min = -upper - BELOW_DROP_M
                config.path_h_max = -lower - BELOW_DROP_M
            return config

        def computeDefaultEeOffset(self):
            return self.mount_kin.forwardKinematics(np.zeros(3),[1.,0,0,0],
                np.deg2rad(self.cfg.default_arm_angle_deg))[0]

        def configSignature(self):
            return super().configSignature() + f';arm_mount={self.mount};below_drop={BELOW_DROP_M}'

        def armForwardKinematics(self, basePos, armAngle, baseEuler):
            if self.mount == 'above':
                return super().armForwardKinematics(basePos,armAngle,baseEuler)
            # Rz(yaw) Ry(pitch) Rx(roll+pi) = R_base R_mount.
            tilted = baseEuler + ca.vertcat(np.pi,0.,0.)
            original = super().armForwardKinematics(basePos,armAngle,tilted)
            translation = ca.mtimes(self.rotationMatrixFromEuler(baseEuler),ca.vertcat(0.,0.,-BELOW_DROP_M))
            return ca.vertcat(original[:3] + translation,original[3:7])
    return MountedMpc


def prepare_below_asset(source, destination):
    from pathlib import Path
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError('Keep the above asset intact')
    original = Usd.Stage.Open(str(source))
    layer = Sdf.Layer.CreateAnonymous()
    layer.TransferContent(original.GetRootLayer())
    stage = Usd.Stage.Open(layer)
    cache = UsdGeom.XformCache()
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    base = next(p for p in bodies if p.GetName() == 'base_link')
    base_world = cache.GetLocalToWorldTransform(base)
    delta = Gf.Matrix4d().SetRotate(Gf.Quatd(0.,Gf.Vec3d(1,0,0)))
    delta.SetTranslateOnly(Gf.Vec3d(0,0,-BELOW_DROP_M))
    # Cache all transforms before mutation: internal rigid-body frames move together.
    changes = [(p,cache.GetLocalToWorldTransform(p) * base_world.GetInverse() * delta * base_world
                * cache.GetLocalToWorldTransform(p.GetParent()).GetInverse())
               for p in bodies if p != base]
    for prim, matrix in changes:
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(matrix)
    joints = [UsdPhysics.Joint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
    roots = [j for j in joints if j.GetBody0Rel().GetTargets() == [base.GetPath()]]
    if len(roots) != 1 or roots[0].GetBody1Rel().GetTargets()[0].name != 'arm_base_link':
        raise ValueError('Expected exactly one base-to-arm mounting joint')
    mount = roots[0]
    mount.GetLocalPos0Attr().Set(Gf.Vec3f(.088,0.,-BELOW_DROP_M))
    mount.GetLocalRot0Attr().Set(Gf.Quatf(0.,Gf.Vec3f(1,0,0)))
    destination.parent.mkdir(parents=True,exist_ok=True)
    assert stage.GetRootLayer().Export(str(destination))
    return destination
