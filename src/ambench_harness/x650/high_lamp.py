"""Physical high service station. Only the scene, references and judge know the work order."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import delivery, side_plan as plan
from .high_layout import WALL, SPARE, RETURN, OVERVIEW, FOCAL_MM, fixtures

VERSION = "high-lamp"
MASS = .085
WIDTH = .040
ORDERS = {"I1": ("old_lamp",), "I2": ("new_lamp",), "I3": ("old_lamp", "new_lamp")}


TEXTURES = Path(__file__).resolve().parents[1] / "unified" / "textures"
MAPS = {
    "brown_planks_03": ("diff", "nor_gl", "rough"),
    "cardboard_box_01": ("diff",),
    "concrete_wall_004": ("diff", "nor_gl", "rough"),
    "corrugated_iron": ("diff", "nor_gl", "rough"),
    "plastered_wall_02": ("diff", "nor_gl"),
    "red_brick_03": ("diff", "nor_gl"),
}


def _textures():
    names = [f"{base}_{suffix}_1k.jpg" for base, suffixes in MAPS.items() for suffix in suffixes]
    return {key: sha256((TEXTURES/key).read_bytes()).hexdigest() for key in names}


def _validate(case, expected):
    if (any(case.get(k) != v for k, v in expected.items()) or type(case.get("seed")) is not int
            or case.get("fixture_layout") != expected.get("fixture_layout")
            or type(case.get("randomized")) is not bool):
        raise ValueError("Wrong lamp workbench or trial identity")
    if type(case.get("station_jitter", False)) is not bool:
        raise ValueError("Invalid lamp camera perturbation")


def make_case(job, seed, *, layout="fixed"):
    if job not in ORDERS or type(seed) is not int or seed < 0:
        raise ValueError("Expected high service order and nonnegative seed")
    homes = fixtures(seed, layout)
    seat, supply, recycle = homes["wall"], homes["spare"], homes["return"]
    objects = {k: list(seat if k == "old_lamp" else supply) for k in ORDERS[job]}
    # Preserve the original fixed case file and scene name byte for byte.
    extra = {} if layout == "fixed" else {"fixture_layout": layout}
    scene = f"{VERSION}-{job}-{seed}" + ("" if layout == "fixed" else "-"+layout)
    return dict(version=VERSION, job=job, seed=seed, scene=scene,
                preview_order="R"+job[1], objects=objects, randomized=layout != "fixed",
                seat=list(seat), supply=list(supply), recycle=list(recycle),
                socket=[seat[0]+.0322, *seat[1:]], axis=[1., 0., 0.],
                width_m=WIDTH, tip_offset_m=.047, opening_m=[.028, .015],
                socket_depth_m=.0158, mass_kg=MASS, support_profile="round_ended_rails",
                overview=dict(eye=list(OVERVIEW[0]), focus=list(OVERVIEW[1]), focal_mm=FOCAL_MM), **extra)


def validate_case(case):
    """Rebuild the registered fixture independently of any recorded coordinates."""
    expected = make_case(case["job"], case["seed"], layout=case.get("fixture_layout", "fixed"))
    _validate(case, expected)
    return expected


def build(case):
    """Add passive contact geometry to the start layout only. No joints, pose drives or latches."""
    from pxr import Gf, UsdGeom, UsdPhysics
    from . import lamp_preview
    from ..unified.interiors import Set, STEEL

    validate_case(case)
    homes = {"wall": case["seat"], "spare": case["supply"], "return": case["recycle"]}
    stage = lamp_preview.build(case["preview_order"], "start", homes=homes)
    stage.RemovePrim("/World/Cameras")
    world = stage.GetDefaultPrim()
    world.ClearCustomDataByKey("previewOnly")
    world.SetCustomDataByKey("job", case["job"])
    world.SetCustomDataByKey("version", VERSION)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
    kit = Set(stage)
    kit.index = len(stage.GetPrimAtPath("/World/Set").GetChildren())

    def solid(prim):
        UsdPhysics.CollisionAPI.Apply(prim)

    def proxy(path, xyz, *, size=None, radius=None, length=None):
        if size:
            g = UsdGeom.Cube.Define(stage, path)
            g.CreateSizeAttr(1.)
            g.AddScaleOp().Set(Gf.Vec3f(*size))
        elif length:
            g = UsdGeom.Cylinder.Define(stage, path)
            g.CreateAxisAttr("X")
            g.CreateRadiusAttr(radius)
            g.CreateHeightAttr(length)
        else:
            g = UsdGeom.Sphere.Define(stage, path)
            g.CreateRadiusAttr(radius)
        g.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        if size:
            g.SetXformOpOrder(g.GetOrderedXformOps()[::-1])
        g.MakeInvisible()
        solid(g.GetPrim())

    for name in case["objects"]:
        root = "/World/" + name
        prim = stage.GetPrimAtPath(root)
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(case["mass_kg"])
        # Approximate a light diffuser on a heavier connector. SI inertia about the COM.
        mass.CreateCenterOfMassAttr(Gf.Vec3f(-.004, 0., 0.))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.000017, .000065, .000065))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
        proxy(root+"/GlobeContact", (-.059, 0., 0.), radius=.0225)
        proxy(root+"/NeckContact", (-.032, 0., 0.), radius=.0145, length=.016)
        proxy(root+"/SleeveContact", (-.003, 0., 0.), radius=.020, length=.044)
        proxy(root+"/EndContact", (.021, 0., 0.), radius=.016, length=.004)
        for tag in ("Plug", "Pin0", "Pin1", "Pin2"):
            solid(prim.GetChild(tag))
    for tag in ("SideA", "SideB", "LipA", "LipB", "Back", "Junction", "Cover"):
        solid(stage.GetPrimAtPath("/World/Receptacle/"+tag))
    proxy("/World/Receptacle/StemContact", (.092, 0., 0.), radius=.031, length=.056)
    for prim in stage.GetPrimAtPath("/World/Set").GetChildren():
        if prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Capsule):
            solid(prim)
    for name, xyz, size in [
        ("Worktop", (case["supply"][0]+.084, (case["supply"][1]+case["recycle"][1])/2, .879),
         (.54, .96, .042)),
        ("Floor", (-2.72, 0., -.05), (6., 7.2, .10)),
        ("Wall", (.19, 0., 2.95), (.12, 7.2, 5.9)),
        ("Door", (.07, .45, 1.306), (.058, 1.96, 2.61)),
        ("Far", (-2.76, 3.48, 2.95), (5.8, .12, 5.9)),
        ("Near", (-2.76, -3.48, 2.95), (5.8, .12, 5.9))]:
        proxy("/World/"+name+"Contact", xyz, size=size)
    # The three pins alone cannot support a cantilever. Two visible rails form
    # the same passive cradle as on the cart, open to the top and to withdrawal.
    x, y, z = case["seat"]
    for sign in (-1, 1):
        at = (y+sign*.011, z-.02135)
        kit.rod((x-.018, *at), (x+.035, *at), .004, STEEL, True, rounded=True)
    return stage


def compose(case, output_dir):
    validate_case(case)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / (case["scene"] + ".usda")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    textures = _textures()
    stage = build(case)
    if not stage.GetRootLayer().Export(str(path)):
        raise OSError(f"Cannot export {path}")
    report = dict(case, layer_sha256=sha256(path.read_bytes()).hexdigest(), textures_sha256=textures)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path, report


def check_report(case, report):
    expected = validate_case(case)
    if "station_jitter" in case:
        expected["station_jitter"] = case["station_jitter"]
    if report != dict(expected, layer_sha256=report["layer_sha256"], textures_sha256=_textures()):
        raise ValueError("Wrong factory scene or texture checksums")


def add_scene(cfg, sim_utils, case, output_dir, *, prepared=None):
    """For IsaacPlant.setup_scene. No grip constraints or per-step pose writes."""
    from isaaclab.assets import RigidObjectCfg
    from pxr import UsdGeom

    validate_case(case)
    path, report = prepared if prepared is not None else compose(case, output_dir)
    check_report(case, report)
    world = UsdGeom.Xform.Define(sim_utils.get_current_stage(), "/World").GetPrim()
    if not world.GetReferences().AddReference(str(path), "/World"):
        raise RuntimeError(f"Cannot reference {path}")
    for name, xyz in report["objects"].items():
        if not world.GetChild(name):
            raise ValueError(f"Missing lamp {name}")
        setattr(cfg, name, RigidObjectCfg(prim_path="/World/" + name, spawn=None,
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(xyz), rot=(0., 0., 0., 1.))))
    return report


def evidence(folder, job, seed, *, layout="fixed"):
    folder = Path(folder)
    expected = make_case(job, seed, layout=layout)
    name = expected["scene"]

    def read(key):
        p = folder/key
        if p.is_symlink() or not p.is_file():
            raise ValueError("Missing regular evidence file")
        return p.read_bytes()

    raw, meta, layer = read("case.json"), read(name+".json"), read(name+".usda")
    case, scene = json.loads(raw), json.loads(meta)
    _validate(case, expected)
    check_report(case, scene)
    digest = sha256(layer).hexdigest()
    if (scene != json.loads(read("scene.json")) or digest != scene["layer_sha256"]
            or not layer.startswith(b"#usda ") or b"previewOnly" in layer
            or b"PhysicsJoint" in layer or b"Receptacle" not in layer
            or layer.count(b"PhysicsRigidBodyAPI") != len(expected["objects"])
            or any(layer.count(b'def Xform "'+k.encode()+b'"') != int(k in expected["objects"])
                   for k in ("old_lamp", "new_lamp"))):
        raise ValueError("Inconsistent physical station")
    return dict(job=job, seed=seed, version=VERSION, layer_sha256=digest,
                scene_sha256=sha256(meta).hexdigest(), case_sha256=sha256(raw).hexdigest(),
                textures_sha256=scene["textures_sha256"], overview=case["overview"])


def targets(case):
    return ["/World/"+key for key in ORDERS[case["job"]]]


def posture(model):
    return model.fk(arm=delivery.ARM)["gripper_tcp_link"][:3, 3], delivery.ARM.copy()


def station(case, report, index):
    key = targets(case)[index]
    center = np.asarray(case["seat" if key.endswith("old_lamp") else "supply"])
    delta = plan.lamp_station_offset(case["seed"], key) if case.get("station_jitter") else 0.
    return center + [.012, 0., .214] + delta


def transfer(route, case, point, index, *, insertion_offset=None):
    old = targets(case)[index].endswith("old_lamp")
    if not route.parts:  # Privileged reference only. Measured pickups arrive complete.
        route.move("pick", "align", point+[0., 0., .14])
        route.move("pick", "enter", point, .065, hold=.55)
        route.wait("pick", "close", 1.8, plan.CLOSE)
        if old:
            route.move("pick", "unload", point+[0., 0., .002], .008)
            route.move("pick", "extract", point+[-.14, 0., .002], .065, hold=.85)
        else:
            route.move("pick", "extract", point+[0., 0., .14], .075, hold=.85)
    goal = np.asarray(case["recycle" if old else "seat"])
    if old:
        route.move("carry", "clear", route.point+[-.30, 0., 0.], .13)
        route.move("carry", "above_tray", goal+[0., 0., .19], .15, hold=.6)
        route.move("lower", "seat", goal+[0., 0., .002], .065, hold=.6)
    else:
        if insertion_offset is not None:
            # Optional alignment changes only the commanded tool path.
            # The receiver, collision shapes and scoring frame never move.
            goal = goal + insertion_offset
        route.move("carry", "above_cart", route.point+[0., 0., .23], .12)
        route.move("carry", "approach", goal+[-.24, 0., .002], .15, hold=.6)
        route.move("carry", "align_socket", goal+[-.055, 0., .002], .10, hold=.5)
        route.move("lower", "insert", goal+[0., 0., .002], .03, hold=.65)
    route.wait("open", "open", 2.5, plan.OPEN)
    route.move("retreat", "withdraw", goal+[0., 0., .15], .09)
    route.move("retreat", "retreat", goal+[-.16, 0., .19], .12, hold=1.15)
    route.turn("retreat", "level_heading", 0.)
    return route.finish()


@contextmanager
def installed(method):
    from . import rgbd
    if method not in ("geometry", "mask"):
        raise ValueError("Unknown proposal method")
    configure = rgbd.configure

    def sensors(cfg, *, overview=False):
        configure(cfg, overview=overview)
        if overview:
            cfg.overview.spawn.focal_length = FOCAL_MM

    with (patch.object(plan, "posture", posture),
          patch.object(rgbd, "configure", sensors)):
        yield
