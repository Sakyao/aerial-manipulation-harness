"""Procedural maintenance wall in metres. No external USD, meshes or textures."""
from math import cos, pi, sin

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from ..unified.interiors import Set, STEEL, ENAMEL, daylight
from .lamp import BODY, PLUG, OPENING, DEPTH, MASS, SOCKET, SUPPLY, RECYCLE

INK, TEAL, AMBER, GOLD = "233442", "12877c", "e38236", "d3a552"


def _module(kit, name, xyz, *, bench=False):
    """A frosted indicator dome, two flat grip faces and a keyed contact tongue."""
    root = "/World/" + name
    frame = UsdGeom.Xform.Define(kit.stage, root)
    frame.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    UsdPhysics.RigidBodyAPI.Apply(frame.GetPrim()).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(frame.GetPrim()).CreateMassAttr(MASS)
    old = name == "old_lamp"

    def box(label, pos, size, color, solid=False):
        geom = UsdGeom.Cube.Define(kit.stage, root + "/" + label)
        geom.CreateSizeAttr(1.)
        geom.AddTranslateOp().Set(Gf.Vec3d(*pos))
        geom.AddScaleOp().Set(Gf.Vec3f(*size))
        kit.finish(geom, color, solid)

    def disc(label, pos, radius, length, color, solid=False):
        d = UsdGeom.Cylinder.Define(kit.stage, root + "/" + label)
        d.CreateAxisAttr("X")
        d.CreateRadiusAttr(radius)
        d.CreateHeightAttr(length)
        d.AddTranslateOp().Set(Gf.Vec3d(*pos))
        kit.finish(d, color, solid)

    box("InsulatedGrip", (0., 0., 0.), BODY, "676b69" if old else ENAMEL, True)
    box("ContactTongue", ((BODY[0]+PLUG[0])/2, 0., 0.), PLUG, INK, True)
    for i in range(3):
        y = (i-1)*.007
        box(f"Contact{i}", (.051, y, .006), (.017, .004, .0002), GOLD)
    # The shoulder is flush with the shell. No rim extends into the finger corridor.
    disc("Bezel", (-.0235, 0., 0.), .021, .005, INK, True)
    disc("Trim", (-.0255, 0., 0.), .0204, .0013, STEEL)
    lens = UsdGeom.Sphere.Define(kit.stage, root + "/FrostedLens")
    lens.CreateRadiusAttr(.019)
    lens.AddTranslateOp().Set(Gf.Vec3d(-.024, 0., 0.))
    kit.finish(lens, "68605c" if old else "fff3c5", True)
    # Individual LED lenses in the diffuser. The spent module is visibly dark.
    for i in range(8):
        a = i*pi/4
        disc(f"Lens{i}", (-.039, .011*cos(a), .011*sin(a)), .0023, .002,
             "393637" if old else "f9cf67")
    for k in range(5):
        box(f"Vent{k}", (.005*k-.009, 0., .021), (.0023, .030, .0003), INK)
    if bench:
        # A fluted metal collar, insulating seam and matching double-sided
        # contacts. Keep the actual glass dome and flat contact faces unchanged.
        for k in range(3):
            disc(f"Collar{k}", (-.022-.0012*k, 0., 0.), .0212, .00065, STEEL)
            box(f"LowerContact{k}", (.051, (k-1)*.007, -.006), (.017, .004, .0002), GOLD)
        box("ShellSeam", (.016, 0., .021), (.001, .043, .0003), "464542" if old else "899097")
        for sign in (-1, 1):
            for h in (-.015, .015):
                disc(f"Screw{int(sign>0)}{int(h>0)}", (-.0213, sign*.018, h), .0013, .0006, STEEL)
    else:
        box("ServiceBand", (.016, 0., .021), (.005, .043, .0004), AMBER if old else TEAL)


def _socket(kit, position=SOCKET, *, twin=False):
    """Four solid walls, a physical stop and a load-bearing shelf below the grip."""
    x, y, z = position
    b = kit.box
    width, height = OPENING
    face = .098
    for sign in (-1, 1):
        b("Jamb", (x+DEPTH/2, y+sign*(face+width)/4, z),
          (DEPTH, (face-width)/2, face), INK, True)
        b("Lintel", (x+DEPTH/2, y, z+sign*(face+height)/4),
          (DEPTH, width, (face-height)/2), INK, True)
        b("Guide", (x-.0003, y+sign*(width/2+.002), z), (.0006, .004, height+.008), GOLD)
        b("Guide", (x-.0003, y, z+sign*(height/2+.002)), (.0006, width, .004), GOLD)
    lip = .046 if twin else .060
    b("Shelf", (x-lip/2, y, z-BODY[2]/2-.004), (lip, .056, .008), STEEL, True)
    b("Backstop", (x+(DEPTH+.08)/2, y, z), (.08-DEPTH, .176, .166), "416279", True)
    for i in ((-1, 1) if twin else (-1, 0, 1)):
        b("Terminal", (x+DEPTH-.0001, y+(.005 if twin else .007)*i, z), (.0002, .004, .011), GOLD)
    for h in (-.064, .064):
        for w in (-.068, .068):
            kit.rod((x+DEPTH, y+w, z+h), (x+DEPTH-.003, y+w, z+h), .005, STEEL)
    kit.rod((.062, y, z+.083), (.062, y, 3.6), .016, STEEL, True)


def _rack(kit, center, used):
    """Open front and top, short rails only on the separate return tray."""
    x, y, z = center
    top = z-BODY[2]/2
    color = AMBER if used else TEAL
    b = kit.box
    if used:
        b("ReturnTray", (x+.0735, y, top-.006), (.213, .118, .012), color, True)
        for side in (-1, 1):
            b("TrayEdge", (x+.019, y+side*.056, top+.004), (.104, .006, .008), color, True)
        b("TrayStop", (x+.078, y, top+.018), (.008, .118, .036), color, True)
    else:
        for side in (-1, 1):
            b("SupplyFork", (x+.0735, y+side*.013, top-.006), (.213, .012, .012), color, True)
    b("Bracket", (.065, y, top-.073), (.03, .20, .160), INK, True)
    b("Gusset", (x+.069, y, top-.058), (.18, .030, .092), STEEL, True)
    # A large up arrow for supply, down arrow for returns, below the moving wrist.
    b("StationBadge", (x-.024, y, top-.095), (.008, .120, .110), color, True)
    sign = -1 if used else 1
    b("Arrow", (x-.029, y, top-.095), (.003, .013, .069), ENAMEL)
    for side in (-1, 1):
        kit.rod((x-.029, y, top-.095+sign*.031), (x-.029, y+side*.022, top-.095+sign*.007),
                .006, ENAMEL)


def _workbench(kit, case):
    """Front-access maintenance table. Both parts rest freely on open surfaces."""
    b = kit.box
    # 95 mm from the front edge to either pickup centre. The surface stays
    # below the wrist even during a level, fully closed approach.
    top = case["supply"][2] - BODY[2]/2 - .024
    b("Workbench", (-.27, 0., top-.022), (.60, 1.28, .044), "be9363", True)
    b("EdgeTrim", (-.571, 0., top-.022), (.002, 1.28, .036), "977352", True)
    b("Apron", (-.501, 0., top-.083), (.034, 1.12, .078), "346267", True)
    b("Tie", (-.048, 0., .23), (.04, 1.11, .063), INK, True)
    for side in (-1, 1):
        y = side*.575
        b("Stretcher", (-.274, y, .23), (.402, .034, .063), "346267", True)
        for x in (-.50, -.048):
            b("Leg", (x, y, (top-.044)/2), (.05, .05, top-.044), "346267", True)
            b("Foot", (x, y, .018), (.058, .058, .036), INK, True)
            for h in (top-.074, .23):
                kit.rod((x-.025, y, h), (x-.029, y, h), .007, STEEL)
    x, y, _ = case["supply"]
    # The flared optic extends below the grip. Leave its front overhanging.
    cut = .018 if "socket_bank" in case else 0.
    b("SparePad", (x+.023+cut/2, y, top+.012), (.112-cut, .118, .024), "4d565e", True)
    for side in (-1, 1):
        b("PadLip", (x+.023, y+side*.056, top+.026), (.112, .006, .004), INK, True)
    x, y, _ = case["recycle"]
    # Same open front, usable footprint and backstop coordinates as the
    # original judge. The stand underneath the tray is now the tabletop.
    b("ReturnTray", (x+.0245+cut/2, y, top+.012), (.115-cut, .118, .024), TEAL, True)
    for side in (-1, 1):
        b("TrayEdge", (x+.0205, y+side*.056, top+.028), (.107, .006, .008), TEAL, True)
    b("TrayStop", (x+.078, y, top+.034), (.008, .118, .020), TEAL, True)


def _cabinet(kit):
    b = kit.box
    b("Cabinet", (-.035, 0., .815), (.230, .575, 1.63), "344f5e", True)
    b("Door", (-.157, 0., .830), (.014, .534, 1.535), "8196a2", True)
    b("Display", (-.170, 0., 1.38), (.017, .355, .192), INK, True)
    b("Gauge", (-.179, 0., 1.389), (.003, .296, .123), "30606b")
    for j, w in enumerate((.19, .26, .14)):
        b("Readout", (-.181, .135-w/2, 1.426-j*.033), (.001, w, .009), "93e2bd")
    for i, color in enumerate(("4ba07c", "e4bc58", "ab412b")):
        kit.rod((-.164, .098*i-.098, 1.198), (-.186, .098*i-.098, 1.198), .022, color, True)
    for i in range(8):
        b("Vent", (-.167, 0., .22+i*.029), (.006, .33, .012), INK)


def _room(kit, bench_case=None):
    b = kit.box
    b("Floor", (-2.55, 0., -.05), (5.5, 7., .1), "858f91", True)
    b("Wall", (.14, 0., 1.8), (.12, 7., 3.6), "c3c9c7", True)
    for i in range(-6, 7):
        b("Seam", (.079, (i+.5)*.5, 1.8), (.002, .008, 3.6), "93a1a4")
    b("Skirting", (.06, 0., .06), (.04, 7., .12), INK, True)
    if bench_case is None:
        _cabinet(kit)
    else:
        _workbench(kit, bench_case)
    for side in (-1, 1):
        y = side*1.05
        kit.rod((.026, y, 0.), (.026, y, 3.6), .046, STEEL, True)
        for z in (.53, 1.55, 2.95):
            kit.rod((.026, y, z-.020), (.026, y, z+.020), .053, INK)
        b("ServiceLine", (-.8, y, .001), (1.6, .035, .002), "edbe52")
    daylight(kit, "workshop")


def build(case, *, service=None):
    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
    kit = Set(stage)
    bench = case["version"] == "lamp-v3"
    _room(kit, case if bench else None)
    if service is None:
        _socket(kit, case["socket"])
    else:
        service(kit, case)
    if not bench:
        _rack(kit, SUPPLY, False)
        _rack(kit, RECYCLE, True)
    if service is None:
        for name, xyz in case["objects"].items():
            _module(kit, name, xyz, bench=bench)
    supply, tray = case["supply"], case["recycle"]
    supply_eye = (supply[0]-.19, supply[1]+.16, supply[2]+.13) if bench else (-.34, -.37, 1.29)
    tray_eye = (tray[0]-.19, tray[1]-.16, tray[2]+.13) if bench else (-.37, .39, 1.29)
    for name, eye, focus in (("Overview", case["overview"]["eye"], case["overview"]["focus"]),
                              ("Supply", supply_eye, supply),
                              ("Socket", (-.285, case["socket"][1]-.142, 2.475), case["socket"]),
                              ("Return", tray_eye, tray)):
        camera = UsdGeom.Camera.Define(stage, "/World/Cameras/" + name)
        camera.CreateFocalLengthAttr(20.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 50.))
        transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*focus), Gf.Vec3d(0., 0., 1.))
        camera.AddTransformOp().Set(transform.GetInverse())
    return stage
