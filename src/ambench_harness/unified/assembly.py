"""Industrial work orders. All bores are open collision geometry, in metres."""

import random

import numpy as np

PLATE = "/World/plate"
PIN = "/World/pin"
BENCH = .870
BASE = (-.29, .40, .902)  # upper surface of the socket block
PLATE_SIZE = (.076, .060, .042)
POCKET = (.096, .080)
BORE = .040  # square through opening in plate and socket block
SHAFT_R = .010
SHAFT_L = .062
HEAD_R = .028  # widest part, the seating shoulder
HEAD_H = .080
PIN_H = SHAFT_L + HEAD_H
SHOULDER_H = .006
CAP_H = .004
BAND_H = .014
BANDS = ("LowerBand", "UpperBand")
# Two raised gripping lands on a narrower centre sleeve. All sections are
# contiguous and share one rigid body. No extra friction or grasp joint.
PIN_SECTIONS = (
    ("Shaft", SHAFT_R, SHAFT_L, "b2b5b6"),
    ("Shoulder", HEAD_R, SHOULDER_H, "b2b5b6"),
    (BANDS[0], .024, BAND_H, "33393e"),
    ("Grip", .017, HEAD_H-SHOULDER_H-CAP_H-2*BAND_H, "d68718"),
    (BANDS[1], .024, BAND_H, "33393e"),
    ("Cap", .013, CAP_H, "b2b5b6"),
)
FEED = (.055, -.33, BENCH+.024)  # resting tip, suspended above the foot
SUPPORT_Z = FEED[2] + SHAFT_L
FORK_GAP = .032
# Published tool stations. The same wrist looks down 30 degrees, then 88.
PIN_SURVEY = (FEED[0]-.496, FEED[1], 1.205)
SURVEY_ARM = (115., 90., 5., 0.)
# The base may descend below the bench during a long return flight. Keep
# the wrist in the aisle until the aircraft has climbed clear of the edge.
PIN_CLEAR = (*PIN_SURVEY[:2], 1.48)
PIN_VIEW = (FEED[0], FEED[1], 1.36)
PLATE_VIEW = (*BASE[:2], PIN_VIEW[2])


def pin_start():
    """I2 and a standalone I3 pin start at the same fixed oblique station."""
    reset_center = np.add(FEED, [0., 0., .002+PIN_H/2])
    return dict(tool_offset_m=(PIN_SURVEY-reset_center).tolist(),
                survey_arm_deg=list(SURVEY_ARM), access_budget_s=9.)


def layout(seed, assembled):
    rng = random.Random(f"locating-{seed}")
    start = [-.29+rng.uniform(-.022, .022), -.39+rng.uniform(-.04, .04), BENCH, rng.uniform(-5, 5)]
    # Both jobs have the same free, gravity-supported plate, even when pre-positioned.
    placed = [BASE[0]+rng.uniform(-.003,.003), BASE[1]+rng.uniform(-.003,.003),
              BASE[2], rng.uniform(-3.,3.)]
    return {"plate": placed if assembled else start, "pin": [*FEED, 0.]}


def hollow(width, depth, height, opening):
    """Four non-overlapping rails around an open square channel."""
    for sign in (-1, 1):
        yield (sign*(width+opening)/4, 0., 0.), ((width-opening)/2, depth, height)
        yield (0., sign*(depth+opening)/4, 0.), (opening, (depth-opening)/2, height)


def pin_stand():
    """The two tines carry the shoulder. No front wall or socket around the shaft."""
    x, y, _ = FEED
    foot, tine = .008, .007
    post = SUPPORT_Z - BENCH - foot - tine
    yield "PinFoot", (x+.050, y, BENCH+foot/2), (.042, .086, foot), "476576"
    for side in (-1, 1):
        lane = y + side*(FORK_GAP/2+.007)
        yield "PinPost", (x+.039, lane, BENCH+foot+post/2), (.014, .014, post), "476576"
        yield "PinFork", (x+.012, lane, SUPPORT_Z-tine/2), (.068, .014, tine), "7295a3"


def fixture(kit):
    x, y, z = BASE
    for pos, size in hollow(.155, .134, z-BENCH, BORE):
        kit.box("PinSocket", np.add((x, y, (z+BENCH)/2), pos), size, "344455", True)
    for label, center, size, color in pin_stand():
        kit.box(label, center, size, color, True)
    for axis, span in enumerate(POCKET):
        for sign in (-1, 1):
            center = [x, y, z+.005]
            center[axis] += sign*(span/2+.005)
            size = [.116, .080, .010]
            size[axis] = .010
            kit.box("PinFence", center, size, "229374", True)


def grip_points(radius, height):
    """Turned contact ring with a 1 mm bevel and opposed 24 mm flats."""
    arc = np.arange(-60, 61, 15)
    angles = np.deg2rad(np.r_[arc, arc+180])
    end, inset = height/2, .001
    profile = ((radius-inset, -end), (radius, -end+inset),
               (radius, end-inset), (radius-inset, end))
    return [(r*np.cos(a), r*np.sin(a), z) for r, z in profile for a in angles]


def _grip(stage, path, radius, height):
    from pxr import UsdGeom, UsdPhysics
    points = grip_points(radius, height)
    n = len(points)//4
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateSubdivisionSchemeAttr("none")
    faces = [range(n-1, -1, -1), range(3*n, 4*n)]
    for k in range(3):
        for edge in range(n):
            i, j = k*n+edge, k*n+(edge+1)%n
            faces.append((i, j, j+n, i+n))
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    return mesh


def body(kit, path):
    from pxr import Gf, UsdGeom, UsdPhysics
    root = UsdGeom.Xform.Define(kit.stage, path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    if path == PLATE:
        for i, (pos, size) in enumerate(hollow(*PLATE_SIZE, BORE)):
            part = UsdGeom.Cube.Define(kit.stage, f"{path}/Rail{i}")
            part.CreateSizeAttr(1.)
            part.AddTranslateOp().Set(Gf.Vec3d(*pos))
            part.AddScaleOp().Set(Gf.Vec3f(*size))
            kit.finish(part, "bb7543", True)
    else:
        bottom = -PIN_H/2
        for name, radius, height, color in PIN_SECTIONS:
            if name in BANDS:
                part = _grip(kit.stage, path+"/"+name, radius, height)
            else:
                part = UsdGeom.Cylinder.Define(kit.stage, path+"/"+name)
                part.CreateAxisAttr("Z")
                part.CreateHeightAttr(height)
                part.CreateRadiusAttr(radius)
            part.AddTranslateOp().Set(Gf.Vec3d(0, 0, bottom+height/2))
            kit.finish(part, color, True)
            if name == "Grip":
                # Satin anodized finish, distinct from steel and matte contact rings.
                from pxr import Sdf, UsdShade
                shader = UsdShade.Shader.Get(kit.stage, kit.materials[color].GetPath().AppendChild("Shader"))
                shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.50)
                shader.GetInput("roughness").Set(.35)
            bottom += height
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(.080 if path == PLATE else .055)
    return root


def plate_fit(center, rotation):
    """A resting plate must fit inside all four fences, including its yaw."""
    extent = abs(rotation.as_matrix()) @ (np.array(PLATE_SIZE)/2)
    rel = np.subtract(center, BASE)
    margin = float(min(np.array(POCKET)/2 - abs(rel[:2]) - extent[:2]))
    supported = abs(rel[2]-extent[2]) <= .003 and rotation.as_matrix()[2, 2] > .995
    return margin, bool(supported)


def bore_margin(point, axis, half_height):
    # Intersect the actual shaft cylinder with both end faces in the bore frame.
    if axis[2] < .9:
        return -1.
    slopes = axis[:2]/axis[2]
    ends = point[:2] + (np.array([[-half_height], [half_height]])-point[2])*slopes
    return float(np.min(BORE/2 - np.abs(ends) - SHAFT_R*np.sqrt(1+slopes**2)))


def insertion(point, rotation, plate, attitude):
    """Measure both bores. No attachment, pose snapping or commanded pose scoring."""
    axis = rotation.as_matrix()[:, 2]
    end = point - PIN_H/2 * axis
    shoulder = end + SHAFT_L * axis
    depth = float(BASE[2]-end[2])
    fit, supported = plate_fit(plate, attitude)
    p = attitude.inv().apply(shoulder-plate)
    direction = attitude.inv().apply(axis)
    upper = bore_margin(p, direction, PLATE_SIZE[2]/2)
    lower = bore_margin(shoulder-BASE, axis, 0.)
    bottom = float(np.min(BORE/2-abs(end[:2]-BASE[:2])-SHAFT_R))
    margin = min(fit, upper, lower, bottom)
    seated = (supported and .016 <= depth <= .024 and axis[2] > .995
              and abs(p[2]-PLATE_SIZE[2]/2) <= .003 and direction[2] > .995)
    return margin, bool(seated), depth
