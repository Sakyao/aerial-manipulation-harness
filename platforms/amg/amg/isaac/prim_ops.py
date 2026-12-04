"""Runtime USD edits used by per-episode scene randomisation.

All functions operate on an already-built Isaac stage: visual colour, physics material and
light properties are mutated in place. These are the cheap (episode-level) knobs; anything
that changes the asset topology stays in the scene config (run-level).
"""


class PrimOps:
    @staticmethod
    def prims(pathExpr):
        import isaaclab.sim as simUtils
        from isaaclab import cloner

        return simUtils.find_matching_prims(cloner.expand_env_regex_ns(pathExpr))

    @staticmethod
    def setVisualColor(prim, rgb):
        from pxr import Gf, Sdf, UsdShade

        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not material:
            return
        source = material.ComputeSurfaceSource()
        shader = source[0] if source else None
        if not shader:
            return
        colorInput = shader.GetInput("diffuseColor")
        if not colorInput:
            colorInput = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        colorInput.Set(Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2])))

    @staticmethod
    def setPhysicsMaterial(prim, staticFriction, dynamicFriction, restitution):
        import isaaclab.sim as simUtils
        from pxr import UsdShade

        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        if not material:
            return
        materialPrim = material.GetPrim()
        simUtils.safe_set_attribute_on_usd_prim(materialPrim, "physics:staticFriction", float(staticFriction), False)
        simUtils.safe_set_attribute_on_usd_prim(materialPrim, "physics:dynamicFriction", float(dynamicFriction), False)
        simUtils.safe_set_attribute_on_usd_prim(materialPrim, "physics:restitution", float(restitution), False)

    @staticmethod
    def disableCollisions(path):
        # Turn an environment shell into a visual-only backdrop: walk every descendant and switch
        # off any UsdPhysics collision API so the workspace is not obstructed by scene geometry.
        import isaaclab.sim as simUtils
        from pxr import Usd, UsdPhysics

        prim = simUtils.get_prim_at_path(path)
        if not prim or not prim.IsValid():
            return
        for child in Usd.PrimRange(prim):
            if child.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Set(False)
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(child).GetRigidBodyEnabledAttr().Set(False)

    @staticmethod
    def setLight(path, intensity, color, direction=None):
        import isaaclab.sim as simUtils
        from pxr import Gf, UsdGeom

        prim = simUtils.get_prim_at_path(path)
        if not prim or not prim.IsValid():
            return
        simUtils.safe_set_attribute_on_usd_prim(prim, "inputs:intensity", float(intensity), False)
        colorAttr = prim.GetAttribute("inputs:color")
        if colorAttr and colorAttr.IsValid():
            colorAttr.Set(Gf.Vec3f(float(color[0]), float(color[1]), float(color[2])))
        if direction is not None:
            import math

            orient = Gf.Quatd(math.cos(0.5 * direction), 0.0, 0.0, math.sin(0.5 * direction))
            xformable = UsdGeom.Xformable(prim)
            op = xformable.GetOrientOp()
            if not op:
                op = xformable.AddOrientOp()
            op.Set(orient)