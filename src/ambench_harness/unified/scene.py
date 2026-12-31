"""Compose independent seeded USD stages without mutating any source assets."""

import hashlib
import json
import os
from pathlib import Path

from . import ASSET, assembly
from .missions import build_receiver, order_for, OVERVIEWS


def build(root, destination, cases):

    generated = destination / "amg_generated"
    generated.mkdir(parents=True, exist_ok=False)
    objects = Path(__file__).resolve().parents[3] / "benchmarks/ambench/source/ambench/ambench/assets/objects"
    cache = Path(os.environ.get("AMBENCH_ASSET_CACHE", Path.home() / "ambench_assets"))
    sources = {}

    def register(path):
        path = path.resolve(strict=True)
        if str(path) not in sources:
            with path.open("rb") as stream:
                sources[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        return str(path)

    register(ASSET)
    for part in ("base", "robot", "physics", "sensor"):
        register(ASSET.parent / "configuration" / f"hexa_scorpion_{part}.usd")

    rooms = {}
    for case in cases:
        key = case["scene"]
        if key in rooms:
            continue
        report = compose(generated / f"{key}.usda", case, root, objects, cache, register)
        (generated / f"{key}.json").write_text(json.dumps(report, indent=2))
        rooms[key] = report
    return {"sources": sources, "scenes": rooms}


def _fruit_physics(prim):
    """Use the SimReady rigid variants selected by AM-Bench's lemon.usd wrapper."""
    from pxr import UsdPhysics, UsdShade

    for node in (prim, prim.GetChild("lemon_01_inst")):
        variants = node.GetVariantSet("PhysicsVariant")
        if "RigidBody" not in variants.GetVariantNames() or not variants.SetVariantSelection("RigidBody"):
            raise ValueError(f"Missing SimReady rigid variant at {node.GetPath()}")
    mesh = prim.GetChild("lemon_01_inst").GetChild("Lemon_01")
    material = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial("physics")[0]
    if not material or not material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
        raise ValueError(f"Missing fruit contact material at {mesh.GetPath()}")
    props = UsdPhysics.MaterialAPI(material.GetPrim())
    return dict(material=str(material.GetPath()), static=props.GetStaticFrictionAttr().Get(),
                dynamic=props.GetDynamicFrictionAttr().Get(),
                collision=UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get())


def support_vertices(prim, focus):
    """Collision hull in nominal world axes relative to the scored landmark."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    parts = []
    for child in Usd.PrimRange(prim):
        if not child.IsA(UsdGeom.Mesh) or not child.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get():
            continue
        if UsdPhysics.MeshCollisionAPI(child).GetApproximationAttr().Get() not in ("convexHull", "convexDecomposition"):
            raise ValueError(f"Expected convex fruit collision at {child.GetPath()}")
        transform = np.asarray(UsdGeom.Xformable(child).ComputeLocalToWorldTransform(0))
        points = np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get())
        parts.append(points @ transform[:3, :3] + transform[3, :3] - np.asarray(focus))
    if not parts:
        raise ValueError(f"No collision mesh for {prim.GetPath()}")
    return np.concatenate(parts)


def compose(path, case, root, objects, cache, register):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    from . import interiors

    air = root / "amg_generated"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    kit = interiors.Set(stage, register)
    scene, seed, job = case["zone"], case["seed"], case["job"]
    layout, family = case["layout"], case["family"]
    basic = case["level"] == "L1"
    order = order_for(case)
    if family == "indoor":
        from .kitchen import kitchen
        wood = register(objects / "configuration/materials/light-wood.png")
        kitchen(kit, wood, job=job, initial=case.get("initial_open_m", 0.))
    else:
        interiors.shell(kit, scene)
    if basic and scene != "breakfast":
        interiors.bench(kit, 0., 0., .92, 1.40, 2.75, "375857",
                        surface=None if scene == "workshop" else "oak")
    if family == "indoor":
        interiors.pantry(kit)
    elif family == "industrial":
        interiors.industrial(kit, basic)
    elif family == "agriculture":
        targets = [p[:3] for p in layout.values()] if not basic else [None]
        extras = interiors.orchard(kit, seed, *targets)
        for pos in extras:
            fruit = UsdGeom.Sphere.Define(stage, kit.path("Citrus"))
            fruit.CreateRadiusAttr(.027)
            fruit.AddTranslateOp().Set(Gf.Vec3d(*pos))
            fruit.AddScaleOp().Set(Gf.Vec3f(.94,1.18,1.))
            kit.finish(fruit, "f3c536", True)

    def bounds(prim):
        b = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(prim).ComputeAlignedRange()
        if b.IsEmpty() or not (0 < min(b.GetSize()) <= max(b.GetSize()) < 1.):
            raise ValueError(f"Invalid metric geometry for {prim.GetPath()}: {b}")
        return b

    eye, focus = OVERVIEWS[order.receiver]
    report = dict(objects={}, sizes={}, anchors={}, family=family, seed=seed,
                  overview=dict(eye=eye, focus=focus), receiver=order.receiver,
                  destination=list(order.destination))
    build_receiver(kit, order)
    for name, (x, y, z, yaw) in layout.items():
        target = "/World/" + name
        if name in ("plate", "pin"):
            prim = assembly.body(kit, target)
        elif name == "stock":
            box = UsdGeom.Cube.Define(stage, target)
            box.CreateSizeAttr(1.)
            size = (.072, .045, .048)
            box.AddScaleOp().Set(Gf.Vec3f(*size))
            kit.finish(box, interiors.STEEL, True)
            prim = box.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
        else:
            if name == "meat_can":
                source, prim_path = air / "manipulation_room.usda", target
                register(root / "environments/manipulation_room.usd")
            elif name == "cabinet_can":
                source, prim_path = objects / "cabinet_can/can.usd", "/can"
            elif name.startswith("lemon"):
                prim_path = "/RootNode"
                # Preserve relative references from the prop to its physics material.
                content = cache / "isaac/omniverse-content-staging.s3.us-west-2.amazonaws.com/Assets/simready_content"
                source = content / "common_assets/props/lemon_01/lemon_01.usd"
                register(content / "materials/physics/physics_organic.usda")
            else:
                raise ValueError(f"Unknown work-order object: {name}")
            prim = stage.DefinePrim(target)
            prim.GetReferences().AddReference(register(source), prim_path)
            # Some authored industrial assets bind a material on a parent Xform
            # without declaring the binding API. Author the schema on our layer only.
            for node in Usd.PrimRange(prim):
                if node.GetRelationship("material:binding") and not node.HasAPI(UsdShade.MaterialBindingAPI):
                    UsdShade.MaterialBindingAPI.Apply(node)
            if name.startswith("lemon"):
                report.setdefault("fruit_physics", {})[target] = _fruit_physics(prim)
                if "targets" in case:
                    green = target in case["protected_fruit"]
                    report.setdefault("fruit_labels", {})[target] = "green" if green else "yellow"
                    if green:
                        # Override only the render binding. Preserve the authored physics purpose.
                        skin = UsdGeom.Mesh.Get(stage, target+"/lemon_01_inst/Lemon_01")
                        kit.finish(skin, "719b27")
        mass = .05 if name.startswith("lemon") else .08 if name == "stock" else None
        if mass:
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        bodies = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if (bodies != [prim] or not UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
                or UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
                or not any(p.HasAPI(UsdPhysics.CollisionAPI) and
                           UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in Usd.PrimRange(prim))):
            raise ValueError(f"Expected one moving collision body at {target}")
        xf = UsdGeom.Xformable(prim)
        matrix = xf.ComputeLocalToWorldTransform(0)
        matrix = matrix * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1), yaw))
        op = xf.MakeMatrixXform()
        op.Set(matrix)
        b = bounds(prim)
        size = b.GetSize()
        attached = name.startswith("lemon") and not basic
        center = Gf.Vec3d(x, y, z if attached else z + .002 + size[2]/2)
        shift = center - b.GetMidpoint()
        matrix.SetTranslateOnly(matrix.ExtractTranslation() + shift)
        op.Set(matrix)
        focus = Gf.Vec3d(center)
        report["objects"][target] = list(focus)
        report["sizes"][target] = list(size)
        # Measured object motion is scored at the visible workpiece, not the USD pivot.
        q = Gf.Transform(matrix).GetRotation()
        report["anchors"][target] = list(q.GetInverse().TransformDir(focus - matrix.ExtractTranslation()))
        quat = [q.GetQuat().GetReal(), *q.GetQuat().GetImaginary()]
        report.setdefault("nominal_quat", quat)
        report.setdefault("rotations", {})[target] = quat
        if name.startswith("lemon"):
            vertices = support_vertices(prim, focus)
            report.setdefault("support_vertices", {})[target] = vertices.tolist()
        if attached:
            joint = UsdPhysics.FixedJoint.Define(stage, "/World/" + name + "Joint")
            joint.CreateBody1Rel().SetTargets([prim.GetPath()])
            joint.CreateLocalPos0Attr(Gf.Vec3f(matrix.ExtractTranslation()))
            joint.CreateLocalRot0Attr(Gf.Quatf(q.GetQuat()))
            joint.CreateBreakForceAttr(10.)
            joint.CreateExcludeFromArticulationAttr(True)
    if job in ("A2", "A3"):
        from .check import inspect_orchard
        report["orchard_audit"] = inspect_orchard(stage, case, report)
        if report["orchard_audit"]["errors"]:
            raise ValueError(report["orchard_audit"]["errors"])
    stage.GetRootLayer().Save()
    with path.open("rb") as stream:
        report["layer_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return report
