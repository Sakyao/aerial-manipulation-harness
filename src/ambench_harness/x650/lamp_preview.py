"""Single high lamp above a loading door, for static USD review.

All coordinates are in metres. The screw bulb and the ribbed carrier travel
together. Only the rear plug mates with the fixed receptacle. This layer
deliberately has no physics, flight registration, scoring or recovery logic.
"""

from math import cos, pi, sin

from pxr import Gf, Usd, UsdGeom, UsdLux

from ..unified.interiors import INK, STEEL, Set, daylight
from .high_layout import JOBS, WALL, SPARE, RETURN, HOME, OVERVIEW, FOCAL_MM


def _revolve(kit, path, profile, color, sides=64):
    """Annular cross-section along X. The bulb faces -X, the contacts +X."""
    mesh = UsdGeom.Mesh.Define(kit.stage, path)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    angles = [2*pi*i/sides for i in range(sides)]
    mesh.CreatePointsAttr([Gf.Vec3f(x, r*cos(a), r*sin(a)) for x, r in profile for a in angles])
    mesh.CreateFaceVertexCountsAttr([4]*(sides*(len(profile)-1)))
    mesh.CreateFaceVertexIndicesAttr([
        row*sides+i for k in range(len(profile)-1) for j in range(sides)
        for row, i in ((k, j), (k, (j+1)%sides), (k+1, (j+1)%sides), (k+1, j))])
    kit.finish(mesh, color)


VERSION = "high-lamp-preview"
GREEN, GRAPHITE, GOLD = "29786e", "30393c", "e2ab42"

# Each tuple gives the whereabouts of (used lamp, spare lamp). Separate stills
# are intentional. No position in this mapping is a command for a robot.
LAYOUT = {
    "R1": {"start": ("wall", None), "finish": ("return", None)},
    "R2": {"start": (None, "spare"), "finish": (None, "wall")},
    "R3": {"start": ("wall", "spare"), "between": ("return", "spare"),
           "finish": ("return", "wall")},
}


def _stock(kit):
    """Place only the original factory's two carton racks beyond the operating bay."""
    from ..unified import interiors

    def shifted(p):
        return p[0]-2.42, p[1], p[2]

    class Aisles:
        # The original central workcell has its own table and fixtures. Only
        # render the outlying racks. Do not extend the collision domain.
        def box(self, label, pos, size, color, solid=False, **kw):
            if abs(pos[1]) > 1.5:
                kit.box(label, shifted(pos), size, color, **kw)

        def rod(self, start, end, radius, color):
            if abs(start[1]) > 1.5:
                kit.rod(shifted(start), shifted(end), radius, color)

    interiors.industrial(Aisles(), standard_bench=True)


def _block(kit, parent, label, pos, size, color):
    cube = UsdGeom.Cube.Define(kit.stage, parent + "/" + label)
    cube.CreateSizeAttr(1.)
    cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    kit.finish(cube, color)


def _axial(kit, parent, label, x, radius, length, color, y=0., z=0.):
    # Explicit circular sections prevent low-tessellation cylinders from
    # clipping the annular ridges when seen close up.
    path = parent + "/" + label
    a, b = x-length/2, x+length/2
    sides = 96 if radius > .008 else 24
    _revolve(kit, path, [(a, 0.), (a, radius), (b, radius), (b, 0.)], color, sides)
    UsdGeom.Xformable(kit.stage.GetPrimAtPath(path)).AddTranslateOp().Set(Gf.Vec3d(0., y, z))


def _lamp(kit, name, pos):
    """P45-style frosted globe installed in a plug-in holder, as screened."""
    root = "/World/" + name
    xf = UsdGeom.Xform.Define(kit.stage, root)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))

    def turn(label, profile, color):
        _revolve(kit, root + "/" + label, [(x*.001, r*.001) for x, r in profile], color, 96)

    def ring(label, x, r, length, color):
        _axial(kit, root, label, x*.001, r*.001, length*.001, color)

    globe = [(-59-22.5*cos(i*pi/96), 22.5*sin(i*pi/96)) for i in range(64)]
    turn("Diffuser", globe, "faf8f1")
    dome = UsdGeom.Mesh.Get(kit.stage, root + "/Diffuser")
    dome.CreateNormalsAttr([Gf.Vec3f(p[0]+.059, p[1], p[2]).GetNormalized()
                            for p in dome.GetPointsAttr().Get()])
    dome.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    turn("Skirt", [globe[-1], (-46, 19.1), (-41, 16.4), (-38, 15.2),
                   (-33, 14.4), (-30, 13.6), (-29, 13.3), (-28.8, 12.6)], "eeeae0")
    ring("Seam", -47.9, 19.69, .4, "e6e3db")
    ring("ScrewShell", -26.1, 12.8, 5.7, "8d8781")
    for j in range(2):
        x = -28 + j*2.25
        turn(f"Thread{j}", [(x-.93, 12.75), (x-.55, 13.33),
                           (x+.30, 13.35), (x+.92, 12.75)], STEEL)
    turn("Insulation", [(-24.7, 13.5), (-25.2, 14), (-25.2, 18.6),
                        (-24.5, 19.3), (-22., 19.3), (-21., 18.3)], "353b3a")
    ring("InnerRim", -24, 14.6, 1.75, "343839")
    turn("GripSleeve", [(-22, 18), (-21, 19.1), (-17, 19.6), (-16.8, 19.75),
                        (12, 19.75), (14, 19.2), (16, 17.4), (18, 16.6), (20, 16.4)], "595f60")
    ring("GripCollar", -18.6, 19.83, 2.1, "454d50")
    for j in range(44):
        a = 2*pi*j/44
        _axial(kit, root, f"GripRidge{j}", -.0023, .0005, .0226, "6f7472",
               .0195*cos(a), .0195*sin(a))
    ring("GripEnd", 12.5, 19.62, 1.1, "434b4c")
    ring("Closure", 20, 16.4, 2, "dadbd7")
    ring("PlugBase", 22, 15.3, 2.8, "e9e5dc")
    _block(kit, root, "Plug", (.0275, 0., 0.), (.009, .026, .014), "dedcd6")
    for j, y in enumerate((-.007, 0., .007)):
        _block(kit, root, f"Pin{j}", (.0395, y, 0.), (.015, .002, .005), "cba463")


def _receptacle(kit, wall):
    """Open from above to accommodate the wrist. No twist, retaining ring or cover."""
    x, y, z = wall
    root = "/World/Receptacle"
    UsdGeom.Xform.Define(kit.stage, root).AddTranslateOp().Set(Gf.Vec3d(x, y, z))

    def block(label, pos, size, color):
        _block(kit, root, label, pos, size, color)

    # Real recess around the seated plug. A rear wall starts after the pin tips.
    block("Back", (.056, 0., 0.), (.016, .061, .048), "353e42")
    block("Liner", (.0477, 0., 0.), (.0006, .032, .016), "1f252a")
    for j, dy in enumerate((-.007, 0., .007)):
        block(f"Contact{j}", (.0473, dy, 0.), (.0002, .0024, .006), "957945")
    for side in (-1, 1):
        tag = "A" if side == 1 else "B"
        block("Side"+tag, (.0401, side*.02225, 0.), (.0158, .0165, .048), "626d71")
        block("Lip"+tag, (.0401, 0., side*.01575), (.0158, .028, .0165), "626d71")
        _axial(kit, root, "Bolt"+tag, .0319, .0022, .0016, STEEL, side*.024)
        block("Slot"+tag, (.031, side*.024, 0.), (.00012, .0034, .0006), "292b28")
    _axial(kit, root, "Stem", .092, .031, .056, GRAPHITE)
    _axial(kit, root, "Flange", .121, .056, .008, "718084")
    block("Junction", (.145, 0., 0.), (.04, .152, .146), "344950")
    block("Cover", (.126, 0., 0.), (.005, .143, .137), "617478")
    for j in (-1, 1):
        for k in (-1, 1):
            _axial(kit, root, f"Fix{int(j>0)}{int(k>0)}", .123, .004, .003, STEEL, j*.059, k*.056)
    kit.rod((x+.141, y, z+.073), (x+.141, y, 4.18), .011, STEEL)
    for h in (z+.078, z+.23, 3.88):
        kit.rod((x+.141, y, h), (x+.141, y, h+.018), .016, GRAPHITE)


def _cart(kit, spare, recycle):
    """Off-axis service trolley with separate anti-roll nests."""
    b, rod = kit.box, kit.rod
    x, y = spare[0]+.084, (spare[1]+recycle[1])/2
    b("Top", (x, y, .879), (.54, .96, .042), "", surface="oak", radius=.008)
    b("TopRim", (x, y, .838), (.53, .947, .041), "325962")
    b("LowerShelf", (x, y, .214), (.506, .916, .033), "385962")
    for j in (-1, 1):
        a = y+j*.431
        b("ShelfLip", (x, a, .253), (.507, .017, .058), "426971")
        for k in (-1, 1):
            t = x+k*.221
            b("Upright", (t, a, .503), (.038, .038, .716), "345d65")
            b("Caster", (t, a, .136), (.069, .064, .027), STEEL)
            rod((t-.021, a, .064), (t+.021, a, .064), .064, GRAPHITE)
            rod((t-.023, a, .064), (t+.023, a, .064), .038, STEEL)
            for u in (-.025, .025):
                b("Fork", (t+u, a, .094), (.005, .027, .068), STEEL)
                rod((t+u-.004, a, .064), (t+u+.004, a, .064), .009, INK)
    for j in (-1, 1):
        rod((x+j*.20, y-.464, .837), (x+j*.20, y-.57, .94), .014, STEEL)
    rod((x-.212, y-.57, .94), (x+.212, y-.57, .94), .017, GRAPHITE)
    for name, (tx, ty, tz), color in (("Spare", spare, "464f56"), ("Return", recycle, GREEN)):
        b(name+"Tray", (tx-.018, ty, .905), (.224, .184, .01), color)
        for j in (-1, 1):
            b(name+"Rail", (tx-.018, ty+j*.089, .919), (.224, .006, .018), color)
            # Two low rails support only the holder. Both fingers can enter and
            # the larger diffuser hangs clear of the bottom of the tray.
            rod((tx-.018, ty+j*.011, tz-.02135), (tx+.014, ty+j*.011, tz-.02135),
                .004, GRAPHITE, rounded=True)
            b(name+"Nest", (tx-.002, ty+j*.011, .914), (.032, .008, .008), GRAPHITE)
        b(name+"Stop", (tx+.091, ty, .919), (.006, .173, .018), color)


def _room(kit):
    """The benchmark workshop's brick, window fill, roller door and storage."""

    b = kit.box
    b("Floor", (-2.72, 0., -.05), (6., 7.2, .10), "", surface="concrete")
    b("Brick", (.19, 0., 2.95), (.12, 7.2, 5.9), "", surface="brick")
    b("EndWall", (-2.76, 3.48, 2.95), (5.8, .12, 5.9), "", surface="plaster")
    b("NearWall", (-2.76, -3.48, 2.95), (5.8, .12, 5.9), "", surface="plaster")
    # A narrow soffit leaves the workshop skylight open above the service lane.
    b("Soffit", (-.22, 0., 5.96), (.70, 6.84, .12), "", surface="plaster")
    b("Base", (.094, 0., .065), (.072, 7., .13), INK)
    b("Window", (-2.4, 3.38, 2.2), (3.95, .06, 2.30), "e5f2f8")
    for j in range(6):
        b("Mullion", (-4.37+j*.787, 3.33, 2.2), (.038, .09, 2.32), INK)
    for h in (1.05, 2.54, 3.34):
        b("Sill", (-2.4, 3.33, h), (3.99, .14, .06), INK)
    b("Ledge", (-2.4, 3.27, 1.01), (4., .24, .055), "", surface="oak", radius=.006)
    _stock(kit)
    # The loading door clears the travel lane. The spare cart is parked to its side.
    center = WALL[1]
    b("Shutter", (.07, center, 1.306), (.058, 1.96, 2.61), "", surface="siding")
    for j in range(1, 15):
        b("Slat", (.038, center, j*.18), (.008, 1.96, .008), "41545c")
    for k in (-1, 1):
        y = center + k*1.01
        b("Jamb", (.015, y, 1.45), (.16, .091, 2.90), "203941")
        b("Track", (-.062, y-k*.022, 1.3), (.019, .026, 2.6), STEEL)
        b("PostGuard", (-.086, y, .334), (.062, .127, .668), GOLD)
        for height in (.084, .578):
            b("GuardBand", (-.086, y, height), (.064, .129, .048), INK)
        b("Lane", (-2.33, y, .001), (4.42, .043, .002), GOLD)
        b("HandleFoot", (.011, center+k*.145, .68), (.064, .035, .074), GRAPHITE)
    kit.rod((-.025, center-.16, .68), (-.025, center+.16, .68), .014, STEEL)
    b("WeatherStrip", (.026, center, .033), (.058, 1.96, .058), GRAPHITE)
    b("RollerHeader", (.011, center, 2.734), (.227, 2.163, .246), "2d4951")
    b("HeaderEdge", (-.105, center, 2.63), (.01, 2.14, .024), STEEL)
    b("Lintel", (.053, center, WALL[2]), (.138, 2.17, .26), "415a60")
    for h in (2.926, 3.174):
        b("LintelLip", (.03, center, h), (.135, 2.187, .012), "2e454e")
    for offset in (-.97, -.90, .90, .97):
        for h in (3., 3.10):
            kit.rod((-.024, center+offset, h), (-.015, center+offset, h), .011, STEEL)
    b("HighRail", (.026, 0., 4.16), (.18, 6.84, .13), INK)
    for y in (-2.65, -.75, 1.15, 3.05):
        b("Purlin", (-2.72, y, 5.71), (5.7, .096, .38), "536368")
    daylight(kit, "workshop")
    fill = UsdLux.RectLight.Define(kit.stage, "/World/WindowBounce")
    fill.CreateWidthAttr(3.8)
    fill.CreateHeightAttr(2.2)
    fill.CreateIntensityAttr(215.)
    fill.CreateColorAttr((.94, .963, 1.))
    fill.AddTranslateOp().Set((-4.3, -2.9, 3.99))
    fill.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(3., 2., -1.4)).GetQuat()))
    for name, pos in (("Skylight", (-2.4, 3.13, 2.24)), ("Softbox", (-2., 0., 4.1))):
        kit.stage.GetPrimAtPath("/World/"+name).GetAttribute("xformOp:translate").Set(pos)


def build(job="R3", moment="start", *, homes=None):
    """Construct one inspection layout. No action or state transitions are executed."""
    if job not in LAYOUT or moment not in LAYOUT[job]:
        raise ValueError(f"No static view for {job} {moment}")
    stage = Usd.Stage.CreateInMemory()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world.SetCustomDataByKey("previewOnly", True)
    world.SetCustomDataByKey("job", job)
    world.SetCustomDataByKey("moment", moment)
    kit = Set(stage, lambda path: str(path.resolve(strict=True)))
    _room(kit)
    homes = HOME if homes is None else homes
    _cart(kit, homes["spare"], homes["return"])
    _receptacle(kit, homes["wall"])
    for name, where in zip(("old_lamp", "new_lamp"), LAYOUT[job][moment], strict=True):
        if where:
            _lamp(kit, name, homes[where])
    for label, eye, look_at, focal in (
        ("Overview", *OVERVIEW, FOCAL_MM),
        ("Fixture", (-.401, .204, 3.162), (-.192, .45, 3.05), 33.),
        ("Trays", (-1.74, -1.595, 1.322), (-1.231, -1.21, .924), 19.),
    ):
        cam = UsdGeom.Camera.Define(stage, "/World/Cameras/" + label)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(15.71625)
        cam.CreateFocalLengthAttr(focal)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.003, 70.))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look_at), Gf.Vec3d(0., 0., 1.))
        cam.AddTransformOp().Set(view.GetInverse())
    return stage
