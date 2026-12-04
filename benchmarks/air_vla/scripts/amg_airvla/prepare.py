"""Compose original AIR-VLA tasks and a separate AMG robot profile, without Kit."""
from pathlib import Path
import json
import os
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from .contract import SCENES, task_paths

DISABLED = ('Franka', 'quadcopter', 'Quadcopter', 'Camera_Perspective', 'Camera_Side')


def prepare_scene(root, scene, tasks):
    root = Path(root).resolve()
    source = root / 'environments' / (scene + '.usd')
    output = root / 'amg_generated' / (scene + '.usda')
    if scene not in SCENES or not source.is_file():
        raise ValueError(f'Missing source scene {source}')
    stage = Usd.Stage.CreateInMemory()
    world = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, 'Z')
    # Block the original embodiment before composing references. Keep object transforms,
    # scene scale and world coordinates exactly as authored; no episode reconstruction.
    for name in DISABLED:
        stage.OverridePrim('/World/' + name).SetActive(False)
    # Use an absolute reference only while composing the anonymous validation stage.
    world.GetPrim().GetReferences().AddReference(str(source), '/World')
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdPhysics.Scene) or prim.IsA(UsdGeom.Camera):
            stage.OverridePrim(prim.GetPath()).SetActive(False)
    bolt_anchor=stage.GetPrimAtPath('/World/bolt/root_joint')
    if bolt_anchor:
        stage.OverridePrim(bolt_anchor.GetPath()).SetActive(False)
        body=stage.GetPrimAtPath('/World/bolt/factory_bolt_loose')
        for name,kind,value in [('physxRigidBody:solverPositionIterationCount',Sdf.ValueTypeNames.Int,32),('physxRigidBody:solverVelocityIterationCount',Sdf.ValueTypeNames.Int,16),('physxRigidBody:angularDamping',Sdf.ValueTypeNames.Float,10.),('physxRigidBody:linearDamping',Sdf.ValueTypeNames.Float,1.),('physxCollision:contactOffset',Sdf.ValueTypeNames.Float,.0005)]:
            body.CreateAttribute(name,kind,custom=False).Set(value)
        for collider in Usd.PrimRange(body):
            if collider.HasAPI(UsdPhysics.CollisionAPI):
                collider.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float,custom=False).Set(.0005)
                collider.CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float,custom=False).Set(0.)
    for name in ('red_plate', 'black_plate'):
        prim = stage.GetPrimAtPath('/World/' + name)
        if prim:
            # Original material binding targets the removed Franka subtree.
            prim.CreateRelationship('material:binding').SetTargets([])
    for task in tasks:
        for path in task_paths(task):
            if not stage.GetPrimAtPath(path) or not stage.GetPrimAtPath(path).IsActive():
                raise ValueError(f'{source.name}: missing task prim {path}')
    table = stage.GetPrimAtPath('/World/table_instanceable')
    if not table:
        raise ValueError('Missing table')
    UsdPhysics.RigidBodyAPI(table).GetRigidBodyEnabledAttr().Set(False)
    from .prop_stability import stabilize_sugar_box
    stabilized_props = stabilize_sugar_box(stage)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
    box = cache.ComputeWorldBound(table).ComputeAlignedBox()
    table_min, table_max = list(box.GetMin()), list(box.GetMax())
    objects = {}
    for path in sorted({p for task in tasks for p in task_paths(task)}):
        matrix = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
        objects[path] = list(matrix.ExtractTranslation())
    prims = list(stage.Traverse(Usd.TraverseInstanceProxies()))
    robots = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)
              and any(str(p.GetPath()).startswith('/World/' + n) for n in DISABLED[:3])]
    if robots:
        raise ValueError(f'Original robot still active: {robots}')
    output.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateAnonymous()
    text = stage.GetRootLayer().ExportToString().replace('@' + str(source) + '@', '@' + os.path.relpath(source, output.parent) + '@')
    assert layer.ImportFromString(text)
    assert layer.Export(str(output))
    report = dict(source=os.path.relpath(source, output.parent), output=output.name,
                  table_min=table_min, table_max=table_max, objects=objects,
                  disabled=list(DISABLED), stabilized_props=stabilized_props, source_geometry_preserved=True,
                  collision_prims=sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims),
                  gpu_verified=False)
    output.with_suffix('.json').write_text(json.dumps(report, indent=2))
    return report


def prepare_robot(root):
    from .robot_asset import prepare
    root = Path(root)
    source = root / 'third_party/amg/assets/converted_kit/hexa_scorpion_4dofarm_nofreemotor/hexa_scorpion_4dofarm_nofreemotor.usda'
    output = root / 'amg_generated/amg_physx.usda'
    prepare(source, output)
    from .mount import prepare_below_asset
    prepare_below_asset(output, root / 'amg_generated/amg_physx_below.usda')
    return output
