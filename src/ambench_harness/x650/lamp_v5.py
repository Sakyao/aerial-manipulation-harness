"""X650 service-light workshop for visual review only. No flight registration."""
from pathlib import Path

from . import lamp_v3, lamp_v4

VERSION = "lamp-v5"
JOBS = lamp_v3.JOBS
BANK = (-.425, 0., .425)


def make_case(job, seed):
    case = lamp_v4.make_case(job, seed)
    # Three possible service positions. The preview keeps the centre one.
    y = BANK[seed % len(BANK)]
    case["seat"][1] = case["socket"][1] = y
    if "old_lamp" in case["objects"]:
        case["objects"]["old_lamp"][1] = y
    return dict(case, version=VERSION, scene=f"{VERSION}-{job}-{seed}",
                socket_bank=list(BANK), randomized=False, optic_diameter_m=.050,
                preview_only=True)


def build(case):
    from .lamp_optics import service
    return lamp_v4.build(case, service=service)


def compose(case, output_dir):
    return lamp_v4.compose(case, output_dir, factory=make_case, builder=build)


def check_report(case, report):
    lamp_v4.check_report(case, report, factory=make_case)


def evidence(folder, job, seed):
    record = lamp_v4.evidence(folder, job, seed, factory=make_case)
    stage = (Path(folder)/f"{VERSION}-{job}-{seed}.usda").read_bytes()
    if (stage.count(b'def RectLight "RepairBeam"') != 1 or stage.count(b'def RectLight "WorkBeam') != 2
            or stage.count(b'def Xform "WorkingSpot') != 2 or b"FrostedLens" in stage
            or any(stage.count(b'"'+key+b'"') != 3+int(job == "I3")
                   for key in (b"Mirror", b"Pin0", b"Pin1", b"Phosphor"))):
        raise ValueError("Missing lamp optics or wrong light bank")
    return record
