"""PhysX robot asset conversion, reused from the AMG/AM-Bench bundle.

Preserves original joint definitions, body poses and physical collision materials.
"""

import argparse
from collections import Counter
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "third_party/amg/assets/converted_kit/hexa_scorpion_4dofarm_nofreemotor"
          / "hexa_scorpion_4dofarm_nofreemotor.usda")
DESTINATION = ROOT / "amg_generated/amg_physx.usda"
PHYSICS_MATERIAL_BINDING = "material:binding:physics"


def rigid_bodies(stage):
    return [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]


def joint_signatures(stage):
    """Compare physical joint definitions independent of the enclosing USD path."""
    signatures = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            bodies = []
            for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                targets = rel.GetTargets()
                if any(not stage.GetPrimAtPath(target) for target in targets):
                    raise RuntimeError(f"Unresolved joint relationship: {rel.GetPath()}")
                bodies.append(tuple(target.name for target in targets))
            attrs = tuple(sorted((attr.GetName(), str(attr.Get())) for attr in prim.GetAttributes()
                                 if attr.GetName().startswith(("physics:", "drive:", "limit:"))))
            signatures.append((prim.GetName(), prim.GetTypeName(), tuple(bodies), attrs))
    return Counter(signatures)


def verify(source, converted):
    source_bodies = {prim.GetName(): prim for prim in rigid_bodies(source)}
    converted_bodies = {prim.GetName(): prim for prim in rigid_bodies(converted)}
    if source_bodies.keys() != converted_bodies.keys() or joint_signatures(source) != joint_signatures(converted):
        raise RuntimeError("The converted asset changed the articulation's bodies or joints.")
    if source.GetDefaultPrim().GetName() != converted.GetDefaultPrim().GetName():
        raise RuntimeError("The asset's default prim changed.")
    src_cache, dst_cache = UsdGeom.XformCache(), UsdGeom.XformCache()
    for name, prim in converted_bodies.items():
        if any(parent.HasAPI(UsdPhysics.RigidBodyAPI) for parent in parents(prim)):
            raise RuntimeError(f"Nested rigid body after conversion: {prim.GetPath()}")
        src = src_cache.GetLocalToWorldTransform(source_bodies[name])
        dst = dst_cache.GetLocalToWorldTransform(prim)
        if max(abs(src[i][j] - dst[i][j]) for i in range(4) for j in range(4)) > 1e-7:
            raise RuntimeError(f"Link transform changed for {name}")
        for attr in source_bodies[name].GetAttributes():
            if attr.GetName().startswith("physics:") and attr.Get() != prim.GetAttribute(attr.GetName()).Get():
                raise RuntimeError(f"Physics attribute changed for {name}: {attr.GetName()}")
    return len(source_bodies), sum(joint_signatures(source).values())


def parents(prim):
    parent = prim.GetParent()
    while parent and not parent.IsPseudoRoot():
        yield parent
        parent = parent.GetParent()


def instance_materials(source):
    """Read authored bindings that an internal mesh reference cannot resolve in its own scope."""
    bindings = {}
    for prim in Usd.PrimRange(source.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if not prim.IsInstanceProxy() or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        instance = next(parent for parent in parents(prim) if parent.IsInstance())
        for spec in prim.GetPrimStack():
            binding = spec.relationships.get(PHYSICS_MATERIAL_BINDING)
            if binding is None:
                continue
            targets = binding.targetPathList.GetAddedOrExplicitItems()
            if targets and source.GetPrimAtPath(targets[0]).HasAPI(UsdPhysics.MaterialAPI):
                bindings[instance.GetPath()] = targets[0]
                break
    return bindings


def collision_signature(prim, material):
    if not material or not material.HasAPI(UsdPhysics.MaterialAPI):
        raise RuntimeError(f"Missing physics material for {prim.GetPath()}")
    surface = UsdPhysics.MaterialAPI(material)
    attributes = tuple(prim.GetAttribute(name).Get() if prim.HasAttribute(name) else None for name in (
        "physics:collisionEnabled", "physics:approximation", "physics:mass", "physics:density",
    ))
    return (prim.GetTypeName(), prim.GetName(), material.GetName(), attributes,
            surface.GetStaticFrictionAttr().Get(), surface.GetDynamicFrictionAttr().Get())


def verify_reference(asset_path, expected_colliders):
    """Verify assets under the prim path used by the environment's articulation spawner."""
    scene = Usd.Stage.CreateInMemory()
    robot = scene.DefinePrim("/World/envs/env_0/Robot")
    robot.GetReferences().AddReference(str(asset_path.resolve()))
    prims = list(Usd.PrimRange(robot, Usd.TraverseInstanceProxies()))
    roots = [prim.GetName() for prim in prims if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if roots != ["base_link"]:
        raise RuntimeError(f"Expected one articulation rooted at base_link, got {roots}")
    joint_signatures(scene)
    colliders = [prim for prim in prims if prim.HasAPI(UsdPhysics.CollisionAPI)]
    actual_colliders = Counter()
    for prim in colliders:
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        actual_colliders[collision_signature(prim, material.GetPrim())] += 1
    if actual_colliders != expected_colliders:
        raise RuntimeError("The benchmark robot changed the expected collider properties.")


def prepare(source_path: Path, output_path: Path):
    source = Usd.Stage.Open(str(source_path.resolve()))
    source_geometry = source.GetDefaultPrim().GetPath().AppendChild("Geometry")
    original_bodies = rigid_bodies(source)
    cache = UsdGeom.XformCache()
    geometry_inverse = cache.GetLocalToWorldTransform(source.GetPrimAtPath(source_geometry)).GetInverse()
    moves = [(prim.GetPath(), source_geometry.AppendChild(prim.GetName()),
              cache.GetLocalToWorldTransform(prim) * geometry_inverse)
             for prim in original_bodies if prim.GetParent().GetPath() != source_geometry]
    names = [prim.GetName() for prim in original_bodies]
    if len(names) != len(set(names)):
        raise RuntimeError("Rigid body names must be unique to move them under Geometry.")

    ground = source_geometry.AppendChild("ground")
    materials = instance_materials(source)
    expected_colliders = Counter()
    for prim in Usd.PrimRange(source.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetPath() == ground:
            continue
        material_path = next((materials[parent.GetPath()] for parent in parents(prim)
                              if parent.GetPath() in materials), None)
        if material_path is not None:
            material = source.GetPrimAtPath(material_path)
        else:
            bound_material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            material = bound_material.GetPrim()
        expected_colliders[collision_signature(prim, material)] += 1
    stage = Usd.Stage.Open(source.Flatten(addSourceFileComment=False))
    # AM-Bench supplies its own floor. This fixed plane belongs to the standalone AMG scene.
    if stage.GetPrimAtPath(ground):
        stage.RemovePrim(ground)
    for instance_path, material_path in materials.items():
        binding = UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(instance_path))
        binding.Bind(UsdShade.Material.Get(stage, material_path), materialPurpose="physics")
    for old, new, transform in sorted(moves, key=lambda move: -move[0].pathElementCount):
        editor = Usd.NamespaceEditor(stage)
        editor.MovePrimAtPath(old, new)
        possible = editor.CanApplyEdits()
        if not possible or not editor.ApplyEdits():
            raise RuntimeError(f"Could not move {old} to {new}: {possible.whyNot}")
        UsdGeom.Xformable(stage.GetPrimAtPath(new)).MakeMatrixXform().Set(transform)

    # Keep mesh geometry, materials, all joints and their relationship targets in one archive.
    bodies, joints = verify(source, stage)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not stage.GetRootLayer().Export(str(output_path.resolve())):
        raise RuntimeError(f"Could not write {output_path}")
    _, assets, unresolved = UsdUtils.ComputeAllDependencies(str(output_path.resolve()))
    if unresolved or assets:
        raise RuntimeError(f"Expected a self-contained asset, found external files: {unresolved or assets}")
    verify_reference(output_path, expected_colliders)
    print(f"{output_path.name}: {bodies} unchanged body transforms, {joints} unchanged joint definitions, "
          f"{sum(expected_colliders.values())} resolved colliders and materials")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Use a separate output path for the PhysX-compatible USD.")
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
