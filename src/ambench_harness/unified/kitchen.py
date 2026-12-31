"""Kitchen adaptation of RoboCasa365 layout002 / style002. All dimensions in metres.

Transform (x, y, z) -> (2.65 + y, 2.75 - x, z) puts the island at the origin.
The front side is open for the external camera. The wall storage bay can take a passive sliding door.
"""
from math import cos, pi, sin

from .interiors import ENAMEL, GLASS, STEEL, oak, softbox

WALL, BODY, SHADOW, IRON = "f6f5f2", "cccac6", "706f6b", "2f3033"


def pull(kit, x, y, z, length, vertical=False, radius=.008):
    dy, dz = (0, length/2) if vertical else (length/2, 0)
    for sign in (-1, 1):
        t = y+sign*dy*.83, z+sign*dz*.83
        kit.rod((x, *t), (x-.036, *t), radius*.77, STEEL)
    kit.rod((x-.036, y-dy, z-dz), (x-.036, y+dy, z+dz), radius, STEEL)


def fronts(kit, x, y, low, high, width, drawers=0):
    """Paired doors or a bank of drawers. x is the face of the case."""
    b = kit.box
    if drawers:
        h = (high-low)/drawers
        for i in range(drawers):
            z = low+(i+.5)*h
            b("Drawer", (x-.011, y, z), (.022, width-.007, h-.006), ENAMEL)
            pull(kit, x-.022, y, z, min(.22, width*.35))
    else:
        for side in (-1, 1):
            b("Door", (x-.011, y+side*width/4, (low+high)/2),
              (.022, width/2-.006, high-low-.006), ENAMEL)
            pull(kit, x-.022, y+side*.046, low+.16 if low > 1 else high-.16, .20, True)


def tall_units(kit):
    b = kit.box
    b("TallCase", (2.26, 2.385, 1.30), (.78, 1.77, 2.60), BODY, True)
    fronts(kit, 1.87, 2.785, 1.87, 2.6, .97)
    fronts(kit, 1.87, 1.90, 1.80, 2.6, .80)
    fronts(kit, 1.87, 1.90, .055, .55, .8, 2)
    for sign in (-1, 1):
        b("Refrigerator", (1.835, 2.785+.235*sign, .96), (.09, .465, 1.79), STEEL, True)
        pull(kit, 1.79, 2.785+.07*sign, 1.14, .91, True, .017)
    b("Oven", (1.85, 1.90, .905), (.065, .755, .678), STEEL, True)
    b("OvenWindow", (1.813, 1.90, .84), (.012, .646, .407), GLASS)
    b("Controls", (1.813, 1.9, 1.184), (.012, .72, .086), IRON)
    pull(kit, 1.81, 1.90, 1.084, .66, radius=.015)
    for y in (1.61, 2.19):
        kit.rod((1.78, y, 1.182), (1.81, y, 1.182), .029, STEEL)
    b("Microwave", (1.845, 1.9, 1.511), (.062, .754, .388), STEEL, True)
    b("Glass", (1.81, 1.97, 1.51), (.013, .563, .31), GLASS)
    b("Keypad", (1.81, 1.605, 1.51), (.013, .115, .31), IRON)
    for i in range(3):
        for j in range(4):
            b("Button", (1.801, 1.57+i*.035, 1.419+j*.041), (.006, .022, .015), STEEL)


def cooking_wall(kit, texture, job, initial):
    b = kit.box
    tall_units(kit)
    b("Plinth", (2.395, -.4, .035), (.51, 3.80, .07), SHADOW, True)
    b("Base", (2.35, -.40, .48), (.60, 3.80, .82), BODY, True)
    for y in (1., 0., -1.):
        fronts(kit, 2.05, y, .07, .68, 1.)
        fronts(kit, 2.05, y, .68, .89, 1., 1)
    fronts(kit, 2.05, -1.9, .07, .89, .8, 4)
    oak(kit, texture, "Backtop", (2.325, -.40, .905), (.65, 3.8, .03))
    for y, width in ((1., 1.), (-1.93, .74)):
        b("Upper", (2.45, y, 1.85), (.40, width, .92), BODY, True)
        fronts(kit, 2.25, y, 1.39, 2.31, width)
    wall_storage(kit, sliding=job == "K3", initial=initial)
    b("Hood", (2.36, 0., 1.71), (.58, .94, .07), STEEL, True)
    b("Extractor", (2.067, 0., 1.71), (.008, .9, .033), GLASS)
    b("Flue", (2.49, 0., 2.148), (.32, .34, .806), STEEL, True)
    b("Hob", (2.315, 0., .929), (.51, .875, .018), GLASS, True)
    for x in (2.20, 2.42):
        for y in (-.279, 0., .279):
            kit.rod((x, y, .938), (x, y, .939), .096, "686969")
            kit.rod((x, y, .939), (x, y, .940), .090, GLASS)
    b("Espresso", (2.425, -2.05, 1.122), (.315, .241, .404), IRON, True)
    b("Tray", (2.181, -2.05, .935), (.18, .241, .03), GLASS, True)
    b("Brewer", (2.20, -2.05, 1.261), (.158, .24, .124), GLASS, True)
    kit.rod((2.18, -2.05, 1.146), (2.18, -2.05, 1.20), .035, STEEL)
    toaster_y = .96
    b("Toaster", (2.37, toaster_y, 1.022), (.241, .328, .204), STEEL, True)
    for x in (2.33, 2.41):
        b("Slot", (x, toaster_y, 1.125), (.023, .244, .003), GLASS)


def island(kit, texture):
    b = kit.box
    b("IslandBase", (.18, 0., .37), (.96, 2.52, .74), ENAMEL, True)
    b("Apron", (-.065, 0., .813), (.47, 2.52, .146), ENAMEL, True)
    b("Apron", (.63, 0., .813), (.06, 2.52, .146), ENAMEL, True)
    for side in (-1, 1):
        b("Apron", (.385, side*.81, .813), (.43, .9, .146), ENAMEL, True)
    # Recess the sink both visually and physically, including the space under the opening.
    for name, x, y, dx, dy in (
        ("Front", -.265, 0., .87, 2.75), ("Rear", .65, 0., .10, 2.75),
        ("Left", .385, .8675, .43, 1.015), ("Right", .385, -.8675, .43, 1.015)):
        oak(kit, texture, "Island"+name, (x, y, .903), (dx, dy, .034))
    for sign in (-1, 1):
        oak(kit, texture, "EndPanel", (0., sign*1.355, .443), (1.40, .04, .886))
        b("SinkWall", (.385, sign*.352, .835), (.43, .016, .17), STEEL, True)
        b("SinkWall", (.385+sign*.207, 0., .835), (.016, .69, .17), STEEL, True)
    b("Basin", (.385, 0., .746), (.43, .72, .012), STEEL, True)
    kit.rod((.39, 0., .752), (.39, 0., .754), .042, SHADOW)
    kit.rod((.65, 0., .92), (.65, 0., 1.18), .017, STEEL, True)
    prev = (.65, 0., 1.18)
    for i in range(1, 13):
        a = pi*i/12
        nxt = (.54+.11*cos(a), 0., 1.18+.11*sin(a))
        kit.rod(prev, nxt, .016, STEEL, True)
        prev = nxt
    kit.rod(prev, (.43, 0., 1.115), .018, STEEL, True)
    for y in (-.65, 0., .65):
        b("Seat", (-.785, y, .60), (.35, .364, .04), IRON, True)
        for s in (-1, 1):
            for t in (-1, 1):
                kit.rod((-.785+s*.18, y+t*.165, .01), (-.785+s*.14, y+t*.145, .58), .017, IRON, True)
            kit.rod((-.96, y+s*.16, .21), (-.61, y+s*.16, .21), .013, IRON)
        b("Footrest", (-.954, y, .21), (.026, .335, .025), IRON)


def kitchen(kit, texture, *, job, initial=0.):
    b = kit.box
    oak(kit, texture, "Floor", (.15, .60, -.04), (5., 6.3, .08))
    b("BackWall", (2.71, .60, 1.50), (.12, 6.54, 3.), WALL, True)
    for y in (-2.61, 3.81):
        b("SideWall", (.15, y, 1.50), (5., .12, 3.), WALL, True)
    cooking_wall(kit, texture, job, initial)
    island(kit, texture)
    softbox(kit)


def wall_storage(kit, sliding, initial=0.):
    """Use the existing wall depth and shelf levels, with no counter supports."""
    from pxr import Gf, UsdGeom, UsdPhysics
    from .missions import BAY_Y, SHELF_FRONT, SHELF_TOP, DOOR, DOOR_ORIGIN, DOOR_TRAVEL, door_origin
    center = BAY_Y + .26
    for z in (SHELF_TOP-.013, 1.863, 2.297):
        kit.box("Shelf", (SHELF_FRONT+.20, center, z), (.40, 1.04, .026), ENAMEL, True)
    for y in (center-.51, center, center+.51):
        kit.box("Jamb", (SHELF_FRONT+.19, y, 1.633), (.38, .02, .434), ENAMEL, True)
    kit.box("ShelfBack", (2.64, center, 1.633), (.02, 1.04, .434), BODY, True)
    if not sliding:
        return
    for z in (1.394, 1.872):
        kit.box("SlideRail", (DOOR_ORIGIN[0], center, z), (.07, 1.04, .018), STEEL, True)
    stage = kit.stage
    door = UsdGeom.Xform.Define(stage, DOOR)
    door.AddTranslateOp().Set(Gf.Vec3d(*door_origin(initial)))
    UsdPhysics.RigidBodyAPI.Apply(door.GetPrim())
    UsdPhysics.MassAPI.Apply(door.GetPrim()).CreateMassAttr(.25)
    for part, pos, size, color in (
        ("Panel", (0., 0., 0.), (.022, .516, .452), ENAMEL),
        ("Pull", (-.055, -.175, 0.), (.088, .026, .18), IRON)):
        cube = UsdGeom.Cube.Define(stage, DOOR+"/"+part)
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        kit.finish(cube, color, True)
    joint = UsdPhysics.PrismaticJoint.Define(stage, DOOR+"Rail")
    joint.CreateBody1Rel().SetTargets([door.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*DOOR_ORIGIN))
    joint.CreateAxisAttr("Y")
    joint.CreateLowerLimitAttr(0.)
    joint.CreateUpperLimitAttr(DOOR_TRAVEL)
    joint.CreateExcludeFromArticulationAttr(True)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateStiffnessAttr(0.)
    drive.CreateDampingAttr(2.)
    drive.CreateTargetVelocityAttr(0.)
