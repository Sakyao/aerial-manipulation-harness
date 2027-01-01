"""Procedural sets in metres. Only fixtures and substantial obstacles carry colliders."""

import math
import random

from .surfaces import panel

from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

OAK, ASH, INK, JADE, CREAM = "b97849", "dfb680", "253b44", "30645f", "eee8d9"
SKY, ORANGE = "b6d7e3", "e87231"


STEEL, GLASS, ENAMEL = "b2b5b6", "191c22", "e5e3de"


class Set:
    def __init__(self, stage, register=str):
        self.register = register
        self.stage = stage
        self.index = 0
        self.materials = {}
        UsdGeom.Xform.Define(stage, "/World/Set")

    def path(self, label):
        self.index += 1
        return f"/World/Set/{label}_{self.index}"

    def finish(self, geom, color, solid=False):
        rgb = tuple((byte / 255.) ** 2.2 for byte in bytes.fromhex(color))
        geom.CreateDisplayColorAttr([rgb])
        if color not in self.materials:
            path = "/World/Looks/M" + color
            mat = UsdShade.Material.Define(self.stage, path)
            shader = UsdShade.Shader.Define(self.stage, path + "/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            if color == STEEL:
                shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.74)
            roughness = {STEEL: .30, GLASS: .15, ENAMEL: .40}.get(color, .68)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            self.materials[color] = mat
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(self.materials[color])
        if solid:
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())

    def box(self, label, pos, size, color, solid=False, yaw=0., *, surface=None, radius=0.):
        if surface:
            panel(self, label, pos, size, surface, radius, yaw)
            if not solid:
                return
        geom = UsdGeom.Cube.Define(self.stage, self.path(label))
        geom.CreateSizeAttr(1.)
        geom.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if yaw:
            geom.AddRotateZOp().Set(yaw)
        geom.AddScaleOp().Set(Gf.Vec3f(*size))
        if surface:
            geom.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        else:
            self.finish(geom, color, solid)

    def rod(self, start, end, radius, color, solid=False, *, rounded=False):
        """Use the same tip-to-tip length for flat and hemispherical ends."""
        a, b = Gf.Vec3d(*start), Gf.Vec3d(*end)
        length = (b-a).GetLength() - (2*radius if rounded else 0.)
        if length <= 0 or radius <= 0:
            raise ValueError("Invalid rod dimensions")
        shape = UsdGeom.Capsule if rounded else UsdGeom.Cylinder
        geom = shape.Define(self.stage, self.path("Post"))
        geom.CreateRadiusAttr(radius)
        geom.CreateHeightAttr(length)
        geom.AddTranslateOp().Set((a+b)*.5)
        geom.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), b-a).GetQuat()))
        self.finish(geom, color, solid)


def oak(kit, texture, label, pos, size):
    """Use a closed box with world-aligned UVs so adjacent boards share the grain."""
    mesh = UsdGeom.Mesh.Define(kit.stage, kit.path(label))
    points = [(pos[0]+i*size[0], pos[1]+j*size[1], pos[2]+k*size[2])
              for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh.CreatePointsAttr(points)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateFaceVertexCountsAttr([4]*6)
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    uv = []
    for face, axes in zip(faces, [(2, 1)]*2 + [(2, 0)]*2 + [(0, 1)]*2):
        uv.extend((points[i][axes[0]]/1.45, points[i][axes[1]]/2.75) for i in face)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(uv)
    kit.finish(mesh, "d9b98c", True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    mat = kit.materials["d9b98c"]
    path = str(mat.GetPath())
    if not kit.stage.GetPrimAtPath(path + "/Oak"):
        reader = UsdShade.Shader.Define(kit.stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        tex = UsdShade.Shader.Define(kit.stage, path + "/Oak")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        for key in ("wrapS", "wrapT"):
            tex.CreateInput(key, Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        shader = UsdShade.Shader.Get(kit.stage, path + "/Shader")
        shader.GetInput("diffuseColor").ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))


class Foliage:
    """Batch curved, double-sided citrus leaves by shade, with a separate visual RNG."""
    colors = ("284b29", "53732d", "5e822c", "324e1d", "759635", "425f23")

    def __init__(self, kit, seed):
        self.kit = kit
        self.rng = random.Random(f"canopy-{seed}")
        self.buffers = [[] for _ in self.colors]

    def blade(self, a, delta, width, shade):
        rng = self.rng
        side = Gf.Cross(delta, Gf.Vec3d(-1, .18, .36)).GetNormalized()
        side = Gf.Rotation(delta.GetNormalized(), rng.uniform(-55,55)).TransformDir(side)
        normal = Gf.Cross(delta, side).GetNormalized()
        points = self.buffers[shade % len(self.colors)]
        # Each cross section rolls down from a narrow, raised midrib.
        curl = rng.uniform(.14, .31)
        twist = rng.uniform(-.32, .32)
        for k in range(9):
            t = k / 8
            w = width * (.013 + math.sin(math.pi*t)**.76) * (1.14 - .32*t)
            p = a + t*delta + Gf.Vec3d(0., 0., width*(1.15*t*(1-t) - .46*t*t))
            across = (side + twist*t*normal)*w
            points.extend((p-across, p+normal*w*curl, p+across))

    def add(self, a, b, width, shade):
        a, b = Gf.Vec3d(*a), Gf.Vec3d(*b)
        delta = b-a
        if delta.GetLength() < .03:
            return
        self.blade(a, delta, width*.75, shade)
        # Short lateral leaves fill out the shoot without extending the fruiting plane.
        for sign in (-1, 1):
            branch = Gf.Rotation(Gf.Vec3d(0,0,1), sign*self.rng.uniform(27.,74.)).TransformDir(delta)
            branch[0] = max(branch[0], 1.59-a[0])
            branch[2] += self.rng.uniform(-.042,.086)
            self.blade(a, branch*.82, width*.54, self.rng.randrange(len(self.colors)))

    def write(self, fruit=()):
        for color, points in zip(self.colors, self.buffers):
            if fruit and points:
                # Discard whole leaves, never individual vertices. Keep the same canopy
                # for paired jobs, including the access lanes of protected green fruit.
                import numpy as np
                blades = np.asarray(points).reshape(-1, 27, 3)
                lo, hi = blades.min(axis=1), blades.max(axis=1)
                keep = np.ones(len(blades), dtype=bool)
                for x,y,z in fruit:
                    keep &= ((lo[:,0] > x+.082) | (lo[:,1] > y+.085) | (hi[:,1] < y-.085)
                             | (lo[:,2] > z+.085) | (hi[:,2] < z-.085))
                points = blades[keep].reshape(-1, 3).tolist()
            if not points:
                continue
            mesh = UsdGeom.Mesh.Define(self.kit.stage, self.kit.path("Leaves"))
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDoubleSidedAttr(True)
            mesh.CreatePointsAttr([Gf.Vec3f(p) for p in points])
            mesh.CreateFaceVertexCountsAttr([4] * (16*len(points)//27))
            mesh.CreateFaceVertexIndicesAttr([base+i for leaf in range(0,len(points),27)
                                              for row in range(8) for side in (0,1)
                                              for base in (leaf + row*3 + side,)
                                              for i in (0,1,4,3)])
            self.kit.finish(mesh,color)
            shader = UsdShade.Shader.Get(self.kit.stage, "/World/Looks/M"+color+"/Shader")
            shader.GetInput("roughness").Set(.43)


def shell(kit, scene):
    b = kit.box
    industrial = scene == "workshop"
    b("Floor", (-.5, 0., -.06), (8., 7., .12), "939792" if industrial else "b3ad9f", True,
      surface="concrete" if industrial else "paving")
    b("Plaster",(2.56,0,1.82),(.12,7,3.64),CREAM if not industrial else "9daba9",True,
      surface="brick" if industrial else "plaster")
    b("EndWall",(-.9,3.43,1.82),(6.8,.12,3.64),CREAM,True,surface="plaster")
    # Continue the visible walls above the overview frustum, leaving the
    # physical enclosure and the open light path above the work area intact.
    if scene == "orchard":
        b("UpperWall",(2.56,0,4.14),(.12,7.,1.),CREAM,surface="brick" if industrial else "plaster")
        b("UpperWall",(-.9,3.43,4.14),(6.8,.12,1.),CREAM,surface="plaster")
        b("WallCap",(2.48,0,3.63),(.07,6.8,.12),INK)
        b("WallCap",(-.9,3.35,3.63),(6.8,.07,.12),INK)
    b("Baseboard",(2.47,0,.08),(.06,6.9,.16),INK)
    b("Baseboard",(-.9,3.34,.08),(6.8,.06,.16),INK)
    b("Window",(-.3,3.34,1.97),(3.8,.05,1.95),SKY)
    for z in (.99,2.31,2.96):
        b("Sill",(-.3,3.28,z),(3.96,.14,.064),INK)
    for x in (-2.2,-1.25,-.3,.65,1.6):
        b("Mullion",(x,3.28,1.98),(.042,.10,2.),INK)
    daylight(kit, scene)
    for x in (-1.725,-.775,.175,1.125):
        for z, h in ((1.65,1.22),(2.63,.55)):
            b("Glazing",(x,3.305,z),(.89,.012,h),"e5f2f8")
    # Reveals and a recessed sill cast shadows on the window wall.
    for x in (-2.24, 1.64):
        b("Reveal",(x,3.24,1.98),(.08,.2,2.06),ENAMEL)
    b("WindowLedge",(-.3,3.21,.95),(4.04,.29,.066),ASH,surface="oak",radius=.008)


def daylight(kit, scene):
    # Direction points from the sun into the set. Keep the door canopy in shadow.
    sun = UsdLux.DistantLight.Define(kit.stage, "/World/Daylight")
    sun.CreateAngleAttr(4. if scene == "orchard" else 7.)
    sun.CreateColorAttr((1., .925, .81))
    sun.CreateIntensityAttr(1450. if scene == "pantry" else 2000.)
    ray = (.48, -.72, -1.26)
    sun.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0,0,-1), Gf.Vec3d(*ray)).GetQuat()))
    sky = UsdLux.RectLight.Define(kit.stage, "/World/Skylight")
    sky.CreateWidthAttr(3.75)
    sky.CreateHeightAttr(1.8)
    sky.CreateColorAttr((.78, .89, 1.))
    sky.CreateIntensityAttr(620.)
    sky.AddTranslateOp().Set((-.3, 3.13, 2.05) if scene != "pantry" else (-.3, 2.94, 2.1))
    sky.AddRotateXOp().Set(-72.)
    if scene != "pantry":
        softbox(kit)


def pantry(kit):
    """Shared backsplash and lighting for the wall and island work orders."""
    daylight(kit, "pantry")
    b = kit.box
    b("Splashback", (2.64,-.4,1.15), (.016,3.79,.45), "d4dedc")
    for i in range(4):
        b("Joint",(2.630,-.4,.926+.113*i),(.004,3.79,.004),"8d948f")
        for j in range(14):
            b("Joint",(2.630,-2.23+.26*j+.13*(i%2),.98+.113*i),(.004,.004,.112),"8d948f")
    b("WallFinish", (2.64,.60,2.79), (.018,6.32,2.82), CREAM, surface="plaster")
    for y in (-2.61, 3.81):
        b("UpperWall", (.15,y,3.6), (5.,.12,1.2), "e6e2db")
        b("Cornice", (.15,y,3.), (5.,.22,.10), ENAMEL)
    b("Cornice", (2.60,.60,3.), (.10,6.3,.10), ENAMEL)
    for y in (1.,-1.8):
        b("Strip",(2.32,y,1.382),(.044,.89,.016),STEEL)
        light = UsdLux.RectLight.Define(kit.stage, kit.path("ShelfLight"))
        light.CreateWidthAttr(.065)
        light.CreateHeightAttr(.85)
        light.CreateColorAttr((1., .84, .63))
        light.CreateIntensityAttr(1700.)
        light.AddTranslateOp().Set((2.32,y,1.37))


def softbox(kit):
    light = UsdLux.RectLight.Define(kit.stage, "/World/Softbox")
    light.CreateWidthAttr(4.)
    light.CreateHeightAttr(3.)
    light.CreateIntensityAttr(380.)
    light.AddTranslateOp().Set((0.,0.,3.58))


def bench(kit, x, y, top, width, length, color, *, surface="oak"):
    b = kit.box
    b("Counter",(x,y,top-.035),(width,length,.07),color,True,surface=surface,radius=.008)
    b("Lip",(x,y,top-.08),(width-.025,length-.025,.024),ORANGE)
    for i in (-1,1):
        for j in (-1,1):
            b("Leg",(x+i*(width/2-.09),y+j*(length/2-.10),(top-.09)/2),
              (.089,.089,top-.09),INK,True)
        b("Stretcher",(x,y+i*(length/2-.10),.16),(width-.13,.065,.074),INK,True)


def industrial(kit, standard_bench=False):
    b = kit.box
    for y in (-2.2,2.2):
        for dy in (-.56,.56):
            b("Upright",(2.07,y+dy,1.41),(.12,.08,2.82),INK,True)
        for j in range(4):
            z=.25+j*.72
            b("Beam",(2.1,y,z),(.67,1.25,.072),ORANGE,True)
            for i in range(2):
                h = .32+.083*((j+i)%3)
                b("Bin",(2.10,y-.27+i*.53,z+.036+h/2),(.53,.49,h),"ba9068",True,
                  surface="carton",radius=.011)
                b("Tape",(1.831,y-.41+i*.53,z+.036+h/2),(.011,.056,h),"ae8853")
                for k in range(8):
                    b("Code",(1.819,y-.33+i*.53+.013*k,z+.126),(.005,.004+.002*(k%3),.039),INK)
                b("Label",(1.829,y-.27+i*.53,z+.13),(.016,.21,.095),CREAM)
    b("Panel",(2.44,0,1.5),(.11,2.84,2.65),INK,True,surface="siding")
    for y in (-2.2,2.2):
        for sign in (-1,1):
            b("FrontPost",(1.76,y+sign*.592,1.42),(.055,.064,2.84),INK)
            for i in range(4):
                kit.rod((1.72,y+sign*.592,.25+.72*i),(1.74,y+sign*.592,.25+.72*i),.016,STEEL)
    # Lipped steel tool drawers under the back panel.
    for i in (-1,0,1):
        y = .83*i
        b("Cabinet",(2.345,y,.55),(.071,.818,.8),"3d525b")
        for j in range(4):
            b("Drawer",(2.299,y,.262+.19*j),(.024,.791,.175),"4c6872")
            b("Handle",(2.273,y,.313+.19*j),(.034,.553,.028),STEEL)
    for y in (-1.10,1.10):
        kit.rod((2.32,y,.99),(2.32,y,2.7),.017,STEEL)
    b("TaskLight",(2.28,0,2.57),(.18,2.48,.106),INK)
    b("Diffuser",(2.255,0,2.51),(.12,2.32,.017),"fffbe7")
    for y in (-1.12,1.12):
        b("ServiceBox",(2.302,y,1.50),(.096,.21,.29),ENAMEL)
        for z in (1.44,1.55):
            kit.rod((2.232,y,z),(2.256,y,z),.045,GLASS)
    for i in range(10):
        b("MatLine",(2.375,0,1.04+.14*i),(.012,2.6,.012),STEEL)
    for y in (-1.31, 1.31):
        b("Frame", (2.36, y, 1.50), (.055, .052, 2.66), STEEL, True)
    b("Rail", (2.36, 0., 2.80), (.055, 2.65, .052), STEEL, True)
    for sign in (-1,1):
        b("Lane",(.1,1.4*sign,.001),(4.05,.08,.002),"f3b839")
    if not standard_bench:
        bench(kit,0,0,.87,1.08,2.13,"697a7c")
        b("Mat",(0,0,.8703),(.91,1.62,.0006),"375857")
        for sign in (-1,1):
            b("Ruler",(sign*.465,0,.8704),(.018,1.65,.0006),STEEL)
            for i in range(33):
                b("Mark",(sign*.462,(i-16)*.05,.8708),(.009 if i%2 else .014,.002,.0002),INK)
        for i in range(3):
            b("PartsBin",(-.28+i*.28,.924,.926),(.25,.18,.112),"aa5931",True)
            b("BinLip",(-.28+i*.28,.924,.981),(.21,.14,.005),INK)


def orchard(kit, seed, target, *others):
    targets = (target, *others) if target is not None else ()
    rng = random.Random(f"trees-{seed}")
    b = kit.box
    b("Planter",(1.98,0,.25),(.90,5.7,.50),"87664e",True,surface="oak",radius=.015)
    for i in range(8):
        b("Band",(1.523,(i-3.5)*.79,.25),(.02,.047,.49),"474943")
    for i in range(1,4):
        b("Seam",(1.527,0,i*.124),(.006,5.67,.006),"493622")
    b("Rim", (1.53, 0, .496), (.079, 5.73, .065), "ab8966", True)
    b("Soil",(1.98,0,.51),(.82,5.6,.026),"51372a",surface="soil")
    for j in range(7):
        b("Trellis",(2.18,(j-3)*.88,1.62),(.06,.07,2.60),ASH,True)
    for j in range(6):
        b("Trellis",(2.16,0,.70+j*.37),(.05,5.7,.05),ASH,True)
    # Irrigation header and glazed panels behind the trellis.
    kit.rod((1.62,-2.78,.55),(1.62,2.78,.55),.018,INK)
    for i in range(7):
        y = (i-3)*.76
        kit.rod((1.62,y,.55),(1.90,y,.542),.007,INK)
        for z in (.84,2.28):
            b("Glazing",(2.468,y,z),(.018,.742,1.42),"d5e5dd")
        b("Mullion",(2.436,y-.38,1.59),(.058,.034,3.18),STEEL)
    for z in (1.56,3.):
        b("Transom",(2.434,0,z),(.054,5.4,.036),STEEL)
    leaves = Foliage(kit,seed)
    branch_nodes = []
    fruit = []
    for i in range(7):
        y0=(i-3)*.76
        prev=(1.91,y0,.51)
        for j in range(6):
            point=(1.90+rng.uniform(-.07,.09),y0+rng.uniform(-.105,.105),.80+j*.33)
            kit.rod(prev,point,.041-.004*j,"6d4931",True)
            prev=point
            for sign in (-1,1):
                tip=(rng.uniform(1.66,1.86),point[1]+sign*rng.uniform(.23,.43),point[2]+rng.uniform(.03,.25))
                kit.rod(point,tip,.012,"7d5935")
                branch_nodes.extend((point, tip, tuple((p+q)/2 for p, q in zip(point, tip))))
                for k in range(14):
                    f=rng.random()
                    a=tuple(p*(1-f)+q*f for p,q in zip(point,tip))
                    end=(a[0]+rng.uniform(-.16,.08),a[1]+rng.uniform(-.20,.20),a[2]+rng.uniform(-.10,.18))
                    leaves.add(a,end,rng.uniform(.025,.064),rng.randrange(5))
                if rng.random()<.62 and all(math.dist(t, tip) > .27 for t in targets):
                    fruit.append((tip[0]-.038,tip[1],tip[2]-.058))
    leaves.write(targets)
    for x, y, z in targets:
        if len(targets) > 1:
            # Connect each short pedicel to the closest limb behind the picking plane.
            fork = (x+.12, y, z+.09)
            node = min(branch_nodes, key=lambda p: math.dist(p, fork))
            kit.rod(node, fork, .007, "7d5935")
            kit.rod(fork, (x, y, z+.018), .004, "587035")
        else:
            kit.rod((x,y,z+.025),(1.88,y,z+.16),.006,"587035")
    if len(targets) > 1:
        # The paired harvest scenes have only real, individually detachable fruit.
        return []
    for x,y,z in fruit:
        kit.rod((x,y,z+.02),(x+.038,y,z+.058),.004,"587035")
    return fruit
