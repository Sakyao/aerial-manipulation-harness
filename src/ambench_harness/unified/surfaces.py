"""Static visual surfaces. The existing cube colliders retain their metric dimensions."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade

# Source, repeat distance in metres, linear colour multiplier, roughness, metallic.
FINISHES = {
    "concrete": ("concrete_wall_004", 2.5, (1., 1.04, 1.22), .65, 0.),
    "paving": ("concrete_floor_02", 2.8, (.92, 1., 1.15), .8, 0.),
    "brick": ("red_brick_03", 1.4, (1.38, 1.24, 1.1), .76, 0.),
    "plaster": ("plastered_wall_02", 2., (1.14, 1.16, 1.18), .88, 0.),
    "oak": ("brown_planks_03", 1.7, (2.15, 1.59, 1.12), .54, 0.),
    "siding": ("corrugated_iron", 2., (.28, .48, .54), .44, .38),
    "carton": ("cardboard_box_01", 2.8, (1.2, .99, .89), .83, 0.),
    "soil": ("brown_mud_leaves_01", 1.25, (1., .91, .86), .98, 0.),
}

TYPES = Sdf.ValueTypeNames


def material(kit, finish):
    if finish in kit.materials:
        return kit.materials[finish]
    asset, _, tint, roughness, metallic = FINISHES[finish]
    path = "/World/Looks/" + finish
    mat = UsdShade.Material.Define(kit.stage, path)
    shader = UsdShade.Shader.Define(kit.stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", TYPES.Float).Set(roughness)
    shader.CreateInput("metallic", TYPES.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    reader = UsdShade.Shader.Define(kit.stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", TYPES.String).Set("st")
    uv = reader.CreateOutput("result", TYPES.Float2)

    def connect(slot, suffix, dtype, scale, bias=(0., 0., 0.)):
        source = Path(__file__).parent / "textures" / f"{asset}_{suffix}_1k.jpg"
        tex = UsdShade.Shader.Define(kit.stage, path + "/" + slot)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", TYPES.Asset).Set(Sdf.AssetPath(kit.register(source)))
        tex.CreateInput("sourceColorSpace", TYPES.Token).Set("sRGB" if slot == "diffuseColor" else "raw")
        tex.CreateInput("scale", TYPES.Float4).Set(Gf.Vec4f(*scale, 1.))
        tex.CreateInput("bias", TYPES.Float4).Set(Gf.Vec4f(*bias, 0.))
        for key in ("wrapS", "wrapT"):
            tex.CreateInput(key, TYPES.Token).Set("repeat")
        tex.CreateInput("st", TYPES.Float2).ConnectToSource(uv)
        out = "r" if dtype == TYPES.Float else "rgb"
        shader.CreateInput(slot, dtype).ConnectToSource(
            tex.CreateOutput(out, TYPES.Float if out == "r" else TYPES.Float3))

    connect("diffuseColor", "diff", TYPES.Color3f, tint)
    if finish in ("brick", "concrete", "oak", "siding", "paving", "plaster"):
        connect("normal", "nor_gl", TYPES.Normal3f, (2.,)*3, (-1.,)*3)
    if finish in ("concrete", "siding", "oak"):
        connect("roughness", "rough", TYPES.Float, (1.,)*3)
    kit.materials[finish] = mat
    return mat


def panel(kit, label, pos, size, finish, radius=0., yaw=0.):
    """Separate face UVs, with optional rounded edges inscribed in the box."""
    mesh = UsdGeom.Mesh.Define(kit.stage, kit.path(label + "Surface"))
    mesh.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if yaw:
        mesh.AddRotateZOp().Set(yaw)
    half = np.array(size) * .5
    r = min(radius, .92 * half.min())
    points, normals, indices, uv = [], [], [], []
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        for sign in (-1, 1):
            a, b = half[i], half[j]
            xs = (-a, r-a, a-r, a) if r else (-a, a)
            ys = (-b, r-b, b-r, b) if r else (-b, b)
            for u, x in enumerate(xs):
                for v, y in enumerate(ys):
                    pt = np.zeros(3)
                    pt[axis], pt[i], pt[j] = sign * half[axis], x, y
                    if r:
                        core = np.clip(pt, r-half, half-r)
                        normal = (pt-core) / np.linalg.norm(pt-core)
                        pt = core + r * normal
                    else:
                        normal = np.zeros(3)
                        normal[axis] = sign
                    points.append(tuple(pt))
                    normals.append(tuple(normal))
                    world = pt + pos
                    st = (world[1], world[2]) if axis == 0 else (world[0], world[2 if axis == 1 else 1])
                    if finish == "siding" and label != "Facade":
                        st = st[::-1]
                    uv.append(tuple(float(f) / FINISHES[finish][1] for f in st))
                    if u and v:
                        k, n = len(points)-1, len(ys)
                        quad = (k-n-1, k-1, k, k-n)
                        indices.extend(quad if sign == 1 else reversed(quad))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreatePointsAttr(points)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation("vertex")
    mesh.CreateFaceVertexCountsAttr([4] * (len(indices)//4))
    mesh.CreateFaceVertexIndicesAttr(indices)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", TYPES.TexCoord2fArray, "vertex").Set(uv)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material(kit, finish))
