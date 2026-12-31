"""Matched X650 industrial room. The movable lamps, fixtures and motion remain v3."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
from unittest.mock import patch

from . import lamp, lamp_v3, side_plan

VERSION = "lamp-v4"
JOBS = lamp_v3.JOBS
TEXTURES = Path(__file__).resolve().parents[1] / "unified" / "textures"
MAPS = {
    "brown_planks_03": ("diff", "nor_gl", "rough"),
    "cardboard_box_01": ("diff",),
    "concrete_wall_004": ("diff", "nor_gl", "rough"),
    "corrugated_iron": ("diff", "nor_gl", "rough"),
    "plastered_wall_02": ("diff", "nor_gl"),
    "red_brick_03": ("diff", "nor_gl"),
}


def make_case(job, seed):
    case = lamp_v3.make_case(job, seed)
    # Keep the table and high socket in one shot. A higher view looks through
    # the front rotor disk when picking the spare from the near end of the table.
    return dict(case, version=VERSION, scene=f"{VERSION}-{job}-{seed}",
                overview=dict(eye=[-3.52, -2.64, 2.09], focus=[-1.02, 0., 1.60]))


def _textures():
    names = [f"{base}_{suffix}_1k.jpg" for base, suffixes in MAPS.items() for suffix in suffixes]
    return {key: sha256((TEXTURES/key).read_bytes()).hexdigest() for key in names}


def _stock(kit):
    """Place only the original factory's two carton racks beyond the operating bay."""
    from ..unified import interiors

    def shifted(p):
        return p[0]-2.42, p[1], p[2]

    class Aisles:
        # The original central workcell has its own table and fixtures. Only
        # render the outlying racks. Do not extend the v3 collision domain.
        def box(self, label, pos, size, color, solid=False, **kw):
            if abs(pos[1]) > 1.5:
                kit.box(label, shifted(pos), size, color, **kw)

        def rod(self, start, end, radius, color):
            if abs(start[1]) > 1.5:
                kit.rod(shifted(start), shifted(end), radius, color)

    interiors.industrial(Aisles(), standard_bench=True)


def _workshop(kit, *, strip=True):
    """Window return, ribbed steel service bay and tool storage under the table."""
    from ..unified.interiors import INK, ASH, STEEL, CREAM, ENAMEL

    b = kit.box
    b("EndWall", (-2.61, 3.43, 1.80), (5.38, .12, 3.6), CREAM, surface="plaster")
    # Extend the visible walls at the far corner, as in the orchard.
    b("UpperWall", (-2.61, 3.43, 4.10), (5.38, .12, 1.), CREAM, surface="plaster")
    b("UpperWall", (.14, 0., 4.10), (.12, 7., 1.), CREAM, surface="brick")
    b("WallCap", (-2.61, 3.35, 3.60), (5.38, .07, .12), INK)
    b("WallCap", (.06, 0., 3.60), (.07, 6.8, .12), INK)
    b("Baseboard", (-2.61, 3.34, .06), (5.38, .06, .12), INK)
    b("Window", (-2.18, 3.34, 1.98), (3.8, .05, 1.98), "e5f2f8")
    for x in (-4.08, -3.13, -2.18, -1.23, -.28):
        b("Mullion", (x, 3.28, 1.98), (.042, .10, 2.), INK)
    for z in (.99, 2.31, 2.96):
        b("Sill", (-2.18, 3.28, z), (3.96, .14, .064), INK)
    b("WindowLedge", (-2.18, 3.21, .95), (4.04, .29, .066), ASH, surface="oak", radius=.008)
    # Keep the face of the steel cladding flush behind the original wall socket.
    b("Panel", (.084, 0., 1.56), (.010, 2.65, 2.86), INK, surface="siding")
    for sign in (-1, 1):
        b("Frame", (.052, sign*1.315, 1.56), (.050, .055, 2.88), STEEL)
        y = sign*1.185
        b("ServiceBox", (.038, y, 1.53), (.08, .154, .27), ENAMEL)
        for z in (1.473, 1.585):
            kit.rod((-.006, y, z), (-.002, y, z), .034, INK)
            for dy in (-.009, .009):
                kit.rod((-.007, y+dy, z), (-.006, y+dy, z), .003, STEEL)
    b("Rail", (.025, 0., 2.96), (.036, 2.62, .055), STEEL)
    if strip:
        b("TaskLight", (-.069, 0., 2.96), (.154, 1.78, .071), INK)
        b("Diffuser", (-.073, 0., 2.918), (.12, 1.68, .013), "fffbe7")
    b("Cabinet", (-.267, 0., .555), (.395, .796, .548), INK)
    for j in range(4):
        z = .357+j*.133
        b("Drawer", (-.473, 0., z), (.017, .766, .119), "4c6872")
        b("Handle", (-.494, 0., z+.026), (.025, .414, .018), STEEL)
        b("CardHolder", (-.483, -.295, z+.017), (.003, .108, .044), STEEL)
        b("Card", (-.485, -.295, z+.017), (.001, .096, .033), CREAM)
    _stock(kit)


def build(case, *, service=None):
    """Decorate the v3 stage. Retain exactly its collision prim paths and transforms."""
    from pxr import UsdGeom
    from ..unified.interiors import Set
    from . import lamp_asset

    # The v3 scene already supplies interiors.daylight("workshop"), including
    # the same distant light, window fill light and softbox used in the orchard.
    stage = lamp_asset.build(dict(case, version=lamp_v3.VERSION), service=service)
    # Translate the fill lights with the room. Keep the shared intensities,
    # dimensions, colour temperatures and sun direction.
    for name, xyz in (("Skylight", (-2.18, 3.13, 2.05)), ("Softbox", (-2., 0., 3.58))):
        stage.GetPrimAtPath("/World/"+name).GetAttribute("xformOp:translate").Set(xyz)
    kit = Set(stage, lambda src: str(src.resolve(strict=True)))
    kit.index = len(stage.GetPrimAtPath("/World/Set").GetChildren())
    surfaces = {"Floor": "concrete", "Wall": "brick", "Workbench": "oak"}
    for prim in list(stage.GetPrimAtPath("/World/Set").GetChildren()):
        label = prim.GetName().split("_")[0]
        if label in surfaces:
            # Exactly as in interiors.Set.box, keep the existing solid box
            # and bind the tiled appearance on a separate visual mesh.
            UsdGeom.Imageable(prim).MakeInvisible()
            pos = prim.GetAttribute("xformOp:translate").Get()
            size = prim.GetAttribute("xformOp:scale").Get()
            kit.box(label, tuple(pos), tuple(size), "", surface=surfaces[label],
                    radius=.004 if label == "Workbench" else 0.)
        elif label == "Seam":
            UsdGeom.Imageable(prim).MakeInvisible()
    _workshop(kit, strip=service is None)
    return stage


def compose(case, output_dir, *, factory=make_case, builder=build):
    lamp_v3._validate(case, factory(case["job"], case["seed"]))
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / (case["scene"] + ".usda")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    textures = _textures()
    stage = builder(case)
    if not stage.GetRootLayer().Export(str(path)):
        raise OSError(f"Cannot export {path}")
    report = dict(case, layer_sha256=sha256(path.read_bytes()).hexdigest(), textures_sha256=textures)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path, report


def check_report(case, report, *, factory=make_case):
    expected = factory(case["job"], case["seed"])
    lamp_v3._validate(case, expected)
    if "station_jitter" in case:
        expected["station_jitter"] = case["station_jitter"]
    if report != dict(expected, layer_sha256=report["layer_sha256"], textures_sha256=_textures()):
        raise ValueError("Wrong factory scene or texture checksums")


def evidence(folder, job, seed, *, factory=make_case):
    """Verify local maps by hash. Never follow asset paths from a saved episode."""
    folder = Path(folder)
    expected = factory(job, seed)
    name = expected["scene"]

    def read(filename):
        path = folder / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular lamp episode file")
        return path.read_bytes()

    case_raw, scene_raw = read("case.json"), read(name + ".json")
    case, scene = json.loads(case_raw), json.loads(scene_raw)
    lamp_v3._validate(case, expected)
    check_report(case, scene, factory=factory)
    layer = read(name + ".usda")
    digest = sha256(layer).hexdigest()
    if scene != json.loads(read("scene.json")) or scene["layer_sha256"] != digest:
        raise ValueError("Lamp workbench reports or layer digest disagree")
    maps = scene["textures_sha256"]
    references = re.findall(rb"@([^@]+)@", layer)
    if (not layer.startswith(b"#usda ") or len(references) != len(maps)
            or any(sum(ref.endswith(b"/unified/textures/"+key.encode()) for ref in references) != 1
                   for key in maps)
            or any(label in layer for label in (b"Arrow_", b"StationBadge_", b"SupplyFork_", b"Bracket_"))
            or any(label not in layer for label in (b"WorkbenchSurface_", b"SparePad_", b"ReturnTray_",
                                                     b"Jamb_", b"Drawer_", b"BinSurface_", b"Daylight"))
            or layer.count(b'def Xform "new_lamp"') != 1
            or layer.count(b'def Xform "old_lamp"') != int(job == "I3")):
        raise ValueError("Unexpected workshop layer or texture references")
    return dict(job=job, seed=seed, version=expected["version"], layer_sha256=digest,
                scene_sha256=sha256(scene_raw).hexdigest(), case_sha256=sha256(case_raw).hexdigest(),
                textures_sha256=maps, overview=case["overview"])


@contextmanager
def installed(method):
    """Keep motion, policy and scoring identical to the earlier maintenance table."""
    original = side_plan._lamp

    def transfer(route, case, point, index):
        routed = dict(case, version=lamp_v3.VERSION) if case.get("version") == VERSION else case
        return original(route, routed, point, index)

    with (lamp_v3.installed(method), patch.object(lamp, "make_case", make_case),
          patch.object(lamp, "compose", compose), patch.object(side_plan, "_lamp", transfer)):
        yield
