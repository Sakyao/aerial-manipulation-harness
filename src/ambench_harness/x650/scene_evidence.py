"""SimReady fruit assets, measured collision mesh and recorded scene hashes."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from ..unified import missions


def _digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular scene file")
    return sha256(path.read_bytes()).hexdigest()


LEMON_DIR = Path("isaac/omniverse-content-staging.s3.us-west-2.amazonaws.com/Assets/"
                 "simready_content/common_assets/props/lemon_01")
LEMON_LAYERS = {
    "lemon_01.usd": "ccef07d8bf203e3ee40c964fbacad8d5a33eedb946c6c7c7d71c3f49969c690a",
    "lemon_01_base.usd": "e68d9ba37c5c57edc99e523137adf1c6e05aa0396e6ae9d625295d2c97487f02",
    "lemon_01_inst.usd": "f9dd3761f1ef1a7415dbc690fa6f9e9d135c29734fede7113f9c960d23ed83ab",
    "lemon_01_inst_base.usd": "5d3702e2afb9177dbf32d2c20033a4cefe1d3cf05e0f422ab2936316d7c54a13",
}
LEMON_POINTS = "0f48ced68c6e0fb94b077d438c6d500e8808e6a9f9926099d1b9f3618c49ccc7"


def _read(path):
    if path.is_symlink():
        raise ValueError("Expected a regular episode file")
    return json.loads(path.read_bytes())


def _assets():
    directory = Path(os.environ.get("AMBENCH_ASSET_CACHE", Path.home()/"ambench_assets")).expanduser() / LEMON_DIR
    actual = {key:_digest(directory/key) for key in LEMON_LAYERS}
    if actual != LEMON_LAYERS:
        raise ValueError("Unexpected SimReady lemon layer contents")
    return directory


def _points(scene, job):
    """Validate measured collision source points independent of initial yaw."""
    observed = scene["support_vertices"]
    expected = {"/World/lemon"} | ({f"/World/lemon_{i}" for i in range(2,10)} if job != "A1" else set())
    if set(observed) != expected or set(scene["objects"]) != expected:
        raise ValueError("Unexpected orchard geometry or targets")
    for name, vertices in observed.items():
        points = np.asarray(vertices, dtype=float)
        anchor = np.asarray(scene["anchors"][name], dtype=float)
        if points.shape != (718,3) or anchor.shape != (3,) or not np.isfinite(points).all() or not np.isfinite(anchor).all():
            raise ValueError("Invalid fruit mesh")
        local = missions.rotation(scene["rotations"][name]).inv().apply(points) + anchor
        key = sha256(np.rint(local*1e9).astype("<i8").tobytes()).hexdigest()
        if key != LEMON_POINTS:
            raise ValueError("Unexpected fruit mesh or reference frame")
    return len(expected)


def evidence(folder, job, seed, identity, *, live=False):
    """Record exact saved geometry. Offline checks never dereference external paths in USD."""
    case = _read(folder/"case.json")
    if case["job"] != job or case["seed"] != seed:
        raise ValueError("Wrong trial identity")
    name = f"{job}_native_{seed}"
    if case.get("scene", name) != name:
        raise ValueError("Wrong generated scene")
    if job not in ("K1", "A1", "A2", "A3", "K2", "K3"):
        raise ValueError("Expected a kitchen or orchard scene")
    scene = _read(folder/(name+".json"))
    if not job.endswith("1") and scene != _read(folder/"scene.json"):
        raise ValueError("Scene reports disagree")
    layer = folder/(name+".usda")
    if layer.is_symlink():
        raise ValueError("Unexpected scene link")
    raw = layer.read_bytes()
    digest = sha256(raw).hexdigest()
    if not raw.startswith(b"#usda ") or scene.get("layer_sha256", digest) != digest:
        raise ValueError("Scene layer and recorded checksum disagree")
    record = dict(edition=identity, job=job, seed=seed, layer_sha256=digest,
                  case_sha256=_digest(folder/"case.json"),
                  scene_sha256=_digest(folder/(name+".json")))
    if job.startswith("A"):
        n = _points(scene, job)
        suffix = ("/"+str(LEMON_DIR)+"/lemon_01.usd@").encode()
        if raw.count(suffix) != n:
            raise ValueError("Unexpected number of fruit references")
        if live:
            uri = ("@"+str((_assets()/"lemon_01.usd").resolve(strict=True))+"@").encode()
            if raw.count(uri) != n:
                raise ValueError("Loaded fruit refers to a different asset")
        record.update(receiver="mesh_xy_v1", lemon_layers=LEMON_LAYERS,
                      local_points_nm_sha256=LEMON_POINTS, lemon_count=n)
    return record
