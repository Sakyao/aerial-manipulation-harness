"""V5 work orders on the shared FA-Hexa platform."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

NAME = "unified"
HZ = 120
POS_MIN = (-6.75, -2., 0.)
POS_MAX = (1.9, 2.9, 3.)
ASSET = Path(__file__).resolve().parents[3] / "benchmarks/ambench/source/ambench/ambench/assets/robots/hexa_scorpion.usd"


@lru_cache(maxsize=1)
def robot_model():
    from ..tools.backends.gpd.model import Robot
    return Robot("fa_hexa", dict(asset=str(ASSET), joint_limit_deg=180.))


def build_cases(spec):
    from .missions import suite
    return suite(spec)


def fingerprint():
    folder = Path(__file__).parent
    return sha256(b"".join(p.read_bytes() for p in sorted(folder.glob("*.py")))).hexdigest()


def execution(method, *, historical=False):
    from ..tools.execution import settings
    if not isinstance(historical, bool):
        raise ValueError("historical must be a boolean")
    if not historical:
        return settings(dict(planar_reference="contact_center", approach="force_guarded",
                             closure_check="measured_contact_region"))
    if method in ("ggcnn", "grconvnet_v2"):
        return settings(dict(planar_reference="contact_center", approach="force_guarded",
                             closure_check="position_or_contact", historical=True))
    return settings({"historical": True})
