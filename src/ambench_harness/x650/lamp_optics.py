"""MR16-inspired reflector cartridge and matching wall lights. Units in metres.

This fixture uses a keyed carrier with a pair of recessed contacts. It is a
simplified robot service interface, not a dimensionally accurate GU5.3 socket.
"""
from math import cos, pi, sin

from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

from ..unified.interiors import STEEL
from . import lamp_asset
from .lamp import MASS

GLOW = (420., 345., 241.)
INTENSITY = 102_000.

IVORY, ALLOY, GRAPHITE, PORCELAIN = "eeece5", "9ca6ad", "343d42", "fcf9f0"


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


def _bulb(kit, name, xyz, *, fixed=False):
    root = "/World/" + name
    frame = UsdGeom.Xform.Define(kit.stage, root)
    frame.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    if not fixed:
        UsdPhysics.RigidBodyAPI.Apply(frame.GetPrim()).CreateRigidBodyEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(frame.GetPrim()).CreateMassAttr(MASS)

    def finish(geom, xyz, color, solid):
        geom.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        kit.finish(geom, color, solid and not fixed)

    def disc(label, x, r, length, color, solid=False, y=0.):
        geo = UsdGeom.Cylinder.Define(kit.stage, root+"/"+label)
        geo.CreateAxisAttr("X")
        geo.CreateRadiusAttr(r)
        geo.CreateHeightAttr(length)
        finish(geo, (x, y, 0.), color, solid)
        return geo

    def box(label, pos, size, color, solid=False, angle=0.):
        geo = UsdGeom.Cube.Define(kit.stage, root+"/"+label)
        geo.CreateSizeAttr(1.)
        finish(geo, pos, color, solid)
        if angle:
            geo.AddRotateXOp().Set(angle)
        geo.AddScaleOp().Set(Gf.Vec3f(*size))

    # Round, turned white aluminium heat sink with two actual flat grip faces.
    disc("Driver", 0., .0163, .040, IVORY, True)
    for i in range(24):
        a = 2*pi*i/24
        if abs(cos(a)) > .72 or sin(a) < -.80:
            continue
        box(f"Fin{i}", (-.001, .0175*cos(a), .0175*sin(a)),
            (.033, .005, .0016), PORCELAIN, angle=i*15.)
    for side in (-1, 1):
        box(f"Grip{int(side>0)}", (0., side*.018, 0.), (.036, .008, .020), IVORY, True)
        for j in range(9):
            box(f"Rib{int(side>0)}_{j}", ((j-4)*.0035, side*.02198, 0.),
                (.0006, .00006, .016), "bbbdb8")
    box("Foot", (0., 0., -.0175), (.024, .024, .007), IVORY, True)
    disc("Seal", .015, .0173, .0012, GRAPHITE)
    disc("Ceramic", .019, .0166, .004, PORCELAIN, True)
    box("Guide", (.033, 0., 0.), (.024, .024, .012), PORCELAIN, True)
    for i, y in enumerate((-.005, .005)):
        disc(f"Pin{i}", .0525, .00165, .015, "cfa459", True, y=y)
    # The protective rim overhangs the flat stand. Its collision envelope ends
    # before the finger pads. The recessed optical surfaces carry no forces.
    disc("RimCollider", -.035, .025, .016, IVORY, True).MakeInvisible()
    disc("Neck", -.023, .018, .010, ALLOY, True)
    _revolve(kit, root+"/Shell", [(-.043, .0218), (-.043, .024), (-.042, .025),
                                  (-.036, .025), (-.034, .0246), (-.020, .018),
                                  (-.018, .017), (-.018, .015)], PORCELAIN)
    _revolve(kit, root+"/Band", [(-.0363, .02505), (-.0354, .02505)], ALLOY)
    _revolve(kit, root+"/SealRing", [(-.043, .0208), (-.043, .0218),
                                     (-.041, .0218)], GRAPHITE)
    _revolve(kit, root+"/Mirror", [(-.028, .007), (-.031, .010), (-.036, .016),
                                    (-.0425, .0208), (-.043, .0208)], STEEL, 32)
    # One COB light source with a concentric, faceted TIR lens.
    disc("EmitterCup", -.028, .009, .001, "f9f6ed")
    for j, (x, r) in enumerate(((-.033, .0127), (-.037, .0169), (-.040, .019))):
        _revolve(kit, root+f"/Prism{j}", [(x+.0003, r-.0004), (x, r),
                                           (x+.0005, r+.0002)], "d8e0e2", 32)

    # Independent materials allow the healthy and failed lenses to share
    # the same unpowered appearance. No visual code for which bulb is faulty.
    color = "fff0c1" if fixed else "fff0c2" if name == "new_lamp" else "fff0c3"
    _revolve(kit, root+"/LightRing", [(-.0427, .0198), (-.0427, .0207)], color)
    shader = UsdShade.Shader.Get(kit.stage, "/World/Looks/M"+color+"/Shader")
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*GLOW) if fixed else Gf.Vec3f(0.))
    shader.GetInput("diffuseColor").Set(Gf.Vec3f(.93, .62, .14))
    disc("Phosphor", -.029, .0064, .0015, color)


def _beam(kit, y, name, power):
    """A downward asymmetric beam from the lower edge of the installed lens."""
    spot = UsdLux.RectLight.Define(kit.stage, "/World/"+name)
    spot.CreateWidthAttr(.14)
    spot.CreateHeightAttr(.125)
    spot.CreateNormalizeAttr(False)
    spot.CreateColorAttr((1., .83, .61))
    spot.CreateIntensityAttr(power)
    spot.AddTranslateOp().Set(Gf.Vec3d(-.148, y, 2.35))
    spot.AddRotateYOp().Set(10.)
    wash = UsdLux.SphereLight.Define(kit.stage, "/World/"+name+"Wash")
    wash.CreateRadiusAttr(.021)
    wash.CreateNormalizeAttr(False)
    wash.CreateColorAttr((1., .84, .61))
    wash.CreateIntensityAttr(power*.55)
    wash.AddTranslateOp().Set(Gf.Vec3d(-.094, y, 2.395))


def _hood(kit, y):
    """Rolled steel visor with a pale underside, open below the optical axis."""
    for label, color, cross in (
            ("Visor", "264349", [(.041, .093), (-.095, .121), (-.108, .121),
                                   (-.111, .118), (-.111, .114)]),
            ("Lining", "dedacd", [(-.111, .114), (-.095, .116), (.041, .088)])):
        mesh = UsdGeom.Mesh.Define(kit.stage, kit.path(label))
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateSubdivisionSchemeAttr("none")
        angles = [pi*i/48 for i in range(49)]
        mesh.CreatePointsAttr([Gf.Vec3f(x, y+r*cos(t), 2.4+r*sin(t)) for x, r in cross for t in angles])
        mesh.CreateFaceVertexCountsAttr([4]*(48*(len(cross)-1)))
        mesh.CreateFaceVertexIndicesAttr([k*49+i+j for k in range(len(cross)-1)
                                         for i in range(48) for j in (0, 1, 50, 49)])
        kit.finish(mesh, color)


def _tool_panel(kit):
    b = kit.box
    b("SteelBack", (.062, 0., 1.72), (.024, 1.64, 1.60), "59686b")
    for i in (-1, 0, 1):
        y = .53*i
        b("EnamelPanel", (.047, y, 1.72), (.01, .526, 1.57), "a3aca8")
        for a in (-.245, .245):
            for z in (1.01, 2.468):
                kit.rod((.042, y+a, z), (.039, y+a, z), .0045, STEEL)
    b("ToolRail", (.024, 0., 1.55), (.032, 1.23, .055), "35454e")
    for y in (-.57, 0., .57):
        kit.rod((.008, y, 1.55), (.005, y, 1.55), .006, STEEL)
    # Upright drivers held by their handles, above the rear edge of the bench.
    for j in range(5):
        y = -.45+j*.068
        h = 1.65 + .008*(j%3)
        kit.rod((-.012, y, 1.32+.017*j), (-.012, y, 1.58), .005, STEEL)
        kit.rod((-.012, y, 1.567), (-.012, y, h), .017, "bd6328" if j < 3 else "296375")
        kit.rod((-.012, y, h), (-.012, y, h+.012), .015, GRAPHITE)
        b("Clip", (-.01, y, 1.55), (.044, .042, .019), "202b31")
    # Ring spanners on the magnetic rail. The holes are real annular openings.
    for j in range(6):
        y, r = .14+.064*j, .012+.0019*j
        z = 1.38-.021*j
        b("Handle", (.002, y, (1.59+z)/2), (.010, r*.88, 1.59-z), STEEL)
        for h in (1.59, z):
            _revolve(kit, kit.path("Spanner"), [(-.004, r*.62), (-.004, r),
                                                 (.008, r), (.008, r*.62), (-.004, r*.62)], STEEL, 24)
            UsdGeom.Xformable(kit.stage.GetPrimAtPath(f"/World/Set/Spanner_{kit.index}")).AddTranslateOp().Set(
                Gf.Vec3d(0., y, h))
    for name, value in (("Daylight", 620.), ("Skylight", 420.), ("Softbox", 160.)):
        kit.stage.GetPrimAtPath("/World/"+name).GetAttribute("inputs:intensity").Set(value)


def service(kit, case):
    """Three wired stations. Only the selected seat can accept a loose spare."""
    _tool_panel(kit)
    for index, y in enumerate(case["socket_bank"]):
        active = y == case["socket"][1]
        lamp_asset._socket(kit, (0., y, 2.4), twin=True)
        # Turned mounting plate, retaining collar, cable gland and two fasteners.
        _hood(kit, y)
        for start, end, radius, color in ((.041, .034, .098, GRAPHITE),):
            kit.rod((start, y, 2.4), (end, y, 2.4), radius, color, True)
        _revolve(kit, kit.path("Collar"), [(.003, .049), (.003, .072), (.006, .075),
                                             (.035, .075)], "515e65")
        UsdGeom.Xformable(kit.stage.GetPrimAtPath(f"/World/Set/Collar_{kit.index}")).AddTranslateOp().Set(
            Gf.Vec3d(0., y, 2.4))
        for dy in (-.090, .090):
            kit.rod((.048, y+dy, 2.4), (.043, y+dy, 2.4), .005, STEEL)
        for z in (2.52, 2.79, 2.91):
            kit.rod((.062, y, z-.008), (.062, y, z+.008), .020, GRAPHITE)
        if not active:
            _bulb(kit, f"WorkingSpot{index}", (-.030, y, 2.40), fixed=True)
            kit.rod((-.073, y, 2.4), (-.002, y, 2.4), .025, IVORY, True)
            # Use a conservative collider, retaining the detailed lamp surface.
            UsdGeom.Imageable(kit.stage.GetPrimAtPath(f"/World/Set/Post_{kit.index}")).MakeInvisible()
        _beam(kit, y, "RepairBeam" if active else f"WorkBeam{index}", 0. if active else INTENSITY)
    for name, xyz in case["objects"].items():
        _bulb(kit, name, xyz)
