"""X650 maintenance bench. A single plug-in lamp, table, tray and wall socket.

The experiment process installs its selector separately. USD is imported
only during composition, after Kit has initialized its own Python extensions.
"""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from . import lamp, side_plan

VERSION = "lamp-v3"
JOBS = ("I1", "I2", "I3")
SUPPLY = (-.475, -.340, .995)
RECYCLE = (-.475, .340, .995)


def make_case(job, seed):
    if job not in JOBS or type(seed) is not int or seed < 0:
        raise ValueError("Expected I1, I2 or I3 and a nonnegative integer seed")
    case = lamp._case(VERSION, job, seed, SUPPLY, RECYCLE,
                      dict(eye=[-2.35, 3.10, 2.22], focus=[-.88, 0., 1.66]))
    return dict(case, scene=f"{VERSION}-{job}-{seed}")


def _validate(case, expected):
    if any(case.get(k) != v for k, v in expected.items()) or type(case.get("seed")) is not int:
        raise ValueError("Wrong lamp workbench or trial identity")
    if type(case.get("station_jitter", False)) is not bool:
        raise ValueError("Invalid lamp camera perturbation")


def compose(case, output_dir):
    from .lamp_asset import build

    _validate(case, make_case(case["job"], case["seed"]))
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / (case["scene"] + ".usda")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    stage = build(case)
    if not stage.GetRootLayer().Export(str(path)):
        raise OSError(f"Cannot export {path}")
    report = dict(case, layer_sha256=sha256(path.read_bytes()).hexdigest())
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path, report


def evidence(folder, job, seed):
    """Bind metadata to the self-contained stage without opening untrusted USD."""
    folder = Path(folder)
    expected = make_case(job, seed)
    name = expected["scene"]

    def read(filename):
        path = folder / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular lamp episode file")
        return path.read_bytes()

    case_raw, scene_raw = read("case.json"), read(name + ".json")
    case, scene = json.loads(case_raw), json.loads(scene_raw)
    _validate(case, expected)
    _validate(scene, expected)
    if "station_jitter" in case:
        expected["station_jitter"] = case["station_jitter"]
    layer = read(name + ".usda")
    digest = sha256(layer).hexdigest()
    if scene != json.loads(read("scene.json")) or scene != dict(expected, layer_sha256=digest):
        raise ValueError("Lamp workbench reports or layer digest disagree")
    if (not layer.startswith(b"#usda ") or b"@" in layer or
            any(label in layer for label in (b"Arrow_", b"StationBadge_", b"SupplyFork_", b"Bracket_")) or
            any(label not in layer for label in (b"Workbench_", b"SparePad_", b"ReturnTray_", b"Jamb_")) or
            layer.count(b'def Xform "new_lamp"') != 1 or
            layer.count(b'def Xform "old_lamp"') != int(job == "I3")):
        raise ValueError("Unexpected lamp workbench layer")
    return dict(job=job, seed=seed, version=VERSION, layer_sha256=digest,
                scene_sha256=sha256(scene_raw).hexdigest(), case_sha256=sha256(case_raw).hexdigest())


@contextmanager
def installed(method):
    """Bind the bench only for a v3 worker or its serial replay."""
    if method not in ("geometry", "mask"):
        raise ValueError("Unknown lamp selector")
    with ExitStack() as stack:
        stack.enter_context(patch.object(side_plan, "JOBS", (*side_plan.JOBS, "I1")))
        stack.enter_context(patch.object(lamp, "make_case", make_case))
        stack.enter_context(patch.object(lamp, "compose", compose))
        yield
