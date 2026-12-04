"""Adapt AIR-VLA pose reads to Lab 3 live PhysX tensors, including Fabric mode."""
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


class PoseView:
    def __init__(self, stage, sim, path):
        self.prim = stage.GetPrimAtPath(path)
        if not self.prim or not self.prim.IsActive():
            raise ValueError(f'Invalid pose prim: {path}')
        body = self.prim
        while body and not body.IsPseudoRoot() and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body or body.IsPseudoRoot():
            bodies = [p for p in Usd.PrimRange(self.prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(bodies) > 1:
                raise ValueError(f'{path} contains multiple moving bodies; select the actual rigid child for scoring')
            body = bodies[0] if len(bodies) == 1 else None
        self.view = None
        if body:
            self.view = sim.physics_manager.get_physics_sim_view().create_rigid_body_view(str(body.GetPath()))
            if self.view.count != 1:
                raise ValueError(f'Expected one live rigid body for {path}, got {self.view.count}')
            world = UsdGeom.Xformable(self.prim).ComputeLocalToWorldTransform(0)
            body_world = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(0)
            # Physics tensors contain rigid transforms, not the USD mesh scale.
            # Form offsets from unit-scale poses; inverse mesh scale would magnify
            # root-to-body translation (e.g. a basket goal tens of metres away).
            def rigid(matrix):
                result=Gf.Matrix4d().SetRotate(Gf.Transform(matrix).GetRotation())
                result.SetTranslateOnly(matrix.ExtractTranslation())
                return result
            self.offset = rigid(world) * rigid(body_world).GetInverse()
            self.offset_position=np.asarray(self.offset.ExtractTranslation())
            self.offset_rotation=Rotation.from_matrix(np.array(self.offset)[:3,:3].T)

    def get_world_poses(self):
        if self.view is None:
            matrix=UsdGeom.Xformable(self.prim).ComputeLocalToWorldTransform(0)
            transform=Gf.Transform(matrix);q=transform.GetRotation().GetQuat()
            return (np.asarray(matrix.ExtractTranslation())[None],
                    np.r_[q.GetReal(),np.asarray(q.GetImaginary())][None])
        value=self.view.get_transforms()
        data=value.numpy()[0] if hasattr(value,'numpy') else np.asarray(value)[0]
        body_rotation=Rotation.from_quat(data[3:7])
        position=data[:3]+body_rotation.apply(self.offset_position)
        quaternion=(body_rotation*self.offset_rotation).as_quat()[[3,0,1,2]]
        return position[None],quaternion[None]
