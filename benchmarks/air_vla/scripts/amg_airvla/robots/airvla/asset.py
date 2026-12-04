"""Extract the original AIR-VLA robot as one floating PhysX articulation."""
from pathlib import Path
import json, os
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf

def prepare(root):
    """Build an extracted floating asset; preserve Panda geometry, joint frames and inertia. Added quad mass/thrust values are explicit simulation presets."""
    root = Path(root)
    out = root / 'amg_generated/airvla_quad_panda.usda'
    meta = out.with_suffix('.json')
    source = Usd.Stage.Open(str(root / 'environments/manipulation_room.usd'))
    cache = UsdGeom.XformCache()
    origin = cache.GetLocalToWorldTransform(source.GetPrimAtPath('/World/quadcopter/chassis'))
    rotation = Gf.Transform(origin).GetRotation()
    frame = Gf.Matrix4d(1.0)
    frame.SetRotateOnly(rotation)
    frame.SetTranslateOnly(origin.ExtractTranslation())
    inverse = frame.GetInverse()
    bodies = [p for p in source.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()).startswith(('/World/Franka/', '/World/quadcopter/'))]
    transforms = {p.GetName(): cache.GetLocalToWorldTransform(p) * inverse for p in bodies}
    stage = Usd.Stage.Open(source.Flatten(addSourceFileComment=False))
    UsdGeom.Xform.Define(stage, '/AirVla')
    UsdGeom.Xform.Define(stage, '/AirVla/Geometry')
    for name in ['Franka', 'quadcopter']:
        editor = Usd.NamespaceEditor(stage)
        editor.MovePrimAtPath('/World/' + name, '/AirVla/' + name)
        if not editor.ApplyEdits():
            raise RuntimeError('Cannot extract ' + name)
    stage.RemovePrim('/AirVla/Franka/rootJoint')
    for prim in list(stage.Traverse()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    for p in bodies:
        old = '/AirVla/' + str(p.GetPath()).split('/World/', 1)[1]
        new = '/AirVla/Geometry/' + p.GetName()
        editor = Usd.NamespaceEditor(stage)
        editor.MovePrimAtPath(old, new)
        if not editor.ApplyEdits():
            raise RuntimeError('Cannot flatten ' + old)
        prim = stage.GetPrimAtPath(new)
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(transforms[p.GetName()])
    for prim in list(stage.Traverse()):
        if not str(prim.GetPath()).startswith('/AirVla/'):
            continue
        if prim.IsA(UsdGeom.Camera):
            stage.RemovePrim(prim.GetPath())
            continue
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            if 'rotor' in prim.GetName() or prim.GetName() == 'FixedJoint':
                targets = [r.GetTargets()[0] for r in (joint.GetBody0Rel(), joint.GetBody1Rel())]
                if not all((stage.GetPrimAtPath(p) for p in targets)):
                    raise RuntimeError('Unresolved native joint')
                x = UsdGeom.XformCache()
                a = x.GetLocalToWorldTransform(stage.GetPrimAtPath(targets[0]))
                b = x.GetLocalToWorldTransform(stage.GetPrimAtPath(targets[1]))
                rel = b * a.GetInverse()
                q = Gf.Transform(rel).GetRotation().GetQuat()
                path = prim.GetPath()
                stage.RemovePrim(path)
                j = UsdPhysics.FixedJoint.Define(stage, path)
                j.GetBody0Rel().SetTargets([targets[0]])
                j.GetBody1Rel().SetTargets([targets[1]])
                j.GetLocalPos0Attr().Set(Gf.Vec3f(*rel.ExtractTranslation()))
                j.GetLocalRot0Attr().Set(Gf.Quatf(q.GetReal(), Gf.Vec3f(*q.GetImaginary())))
                j.GetLocalPos1Attr().Set(Gf.Vec3f(0))
                j.GetLocalRot1Attr().Set(Gf.Quatf(1))
    stage.RemovePrim('/World')
    geometry = stage.GetPrimAtPath('/AirVla/Geometry/chassis')
    UsdPhysics.ArticulationRootAPI.Apply(geometry)
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            b = UsdPhysics.RigidBodyAPI(p)
            b.GetRigidBodyEnabledAttr().Set(True)
            b.GetKinematicEnabledAttr().Set(False)
            name = p.GetName()
            if name == 'chassis' or name.startswith('rotor'):
                m = UsdPhysics.MassAPI.Apply(p)
                m.GetMassAttr().Set(8.0 if name == 'chassis' else 0.1 if name.startswith('rotor_arm') else 0.025)
            if name.startswith('panda_'):
                p.CreateAttribute('physxRigidBody:solverPositionIterationCount', Sdf.ValueTypeNames.Int, custom=False).Set(32)
                p.CreateAttribute('physxRigidBody:solverVelocityIterationCount', Sdf.ValueTypeNames.Int, custom=False).Set(8)
    stage.SetDefaultPrim(stage.GetPrimAtPath('/AirVla'))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, 'Z')

    def relative(path):
        if not path:
            return path
        if os.path.isabs(path):
            return os.path.relpath(path, out.parent)
        return path
    from pxr import UsdUtils
    UsdUtils.ModifyAssetPaths(stage.GetRootLayer(), relative)
    stage.GetRootLayer().Export(str(out))
    report = dict(rotor_positions_body_flu_m=[list(transforms['rotor' + str(i)].ExtractTranslation()) for i in range(4)], source='../environments/manipulation_room.usd', output=out.name, body_count=len(bodies), root_body='chassis', arm_joints=[f'panda_joint{i}' for i in range(1, 8)], gripper_joints=['panda_finger_joint1', 'panda_finger_joint2'], rotor_count=4, source_panda_mass_preserved=True, simulation_parameters=dict(chassis_mass_kg=8.0, rotor_arm_mass_kg=0.1, rotor_mass_kg=0.025, maximum_thrust_per_rotor_n=180.0, reaction_torque_per_thrust_m=0.025), parameter_provenance='Added simulation parameters; not measured vehicle calibration.')
    meta.write_text(json.dumps(report, indent=2) + '\n')
    return report
