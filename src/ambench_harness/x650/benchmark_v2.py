"""Versioned X650 nine-task protocol with checked inertia and fruit receiver geometry.

python -m ambench_harness.x650.benchmark_v2 geometry run --jobs K1 A3 --seed 801 ...
python -m ambench_harness.x650.benchmark_v2 mask verify --input MASK_ROOT

Each simulation worker is a fresh process. Neither historical evidence nor
the shared USD files are changed. Reuse the original controller and policies.
"""
import argparse
from contextlib import contextmanager, ExitStack
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from ..unified import missions
from . import can_study, l1, mask_study, side_trial

VERSIONS = {"geometry": "x650-nine-v2", "mask": "x650-nine-mask-v2"}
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
    actual = {key:can_study._digest(directory/key) for key in LEMON_LAYERS}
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


def _evidence(folder, job, seed, method, *, live=False):
    """Record exact saved geometry. Offline checks never dereference external paths in USD."""
    case = _read(folder/"case.json")
    if case["job"] != job or case["seed"] != seed:
        raise ValueError("Wrong trial identity")
    name = f"lamp-v1-{job}-{seed}" if job in ("I2","I3") else f"{job}_native_{seed}"
    if case.get("scene", name) != name:
        raise ValueError("Wrong generated scene")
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
    record = dict(edition=VERSIONS[method], job=job, seed=seed, layer_sha256=digest,
                  case_sha256=can_study._digest(folder/"case.json"),
                  scene_sha256=can_study._digest(folder/(name+".json")))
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
    if job in can_study.JOBS:
        data = _read(folder/"physics.json")
        can_study.check_record(data, "cylinder", method, job, seed)
        record["physics_sha256"] = can_study._digest(folder/"physics.json")
    elif (folder/"physics.json").exists():
        raise ValueError("Unexpected can intervention")
    return record


def _tag_worker(original, job, method):
    @wraps(original)
    def observed(plant, model, case, state, out, *args, **kwargs):
        if case["job"] != job:
            raise ValueError("Unexpected requested job")
        result = original(plant, model, case, state, out, *args, **kwargs)
        # The can wrapper reads the live PhysX tensor on entry to original().
        # Bind that record only after the physical trial has returned.
        evidence = _evidence(out, job, case["seed"], method, live=True)
        return dict(result, edition=VERSIONS[method], edition_evidence=evidence)
    return observed


def _worker(method, argv):
    job = argv[argv.index("--job")+1]
    mod = l1 if job.endswith("1") else side_trial
    if job.startswith("A"):
        _assets()
    with ExitStack() as stack:
        stack.enter_context(missions.mesh_receiver())
        if job in can_study.JOBS:
            # This context also installs the mask arm when requested.
            stack.enter_context(can_study._installed("cylinder", method))
        elif method == "mask":
            stack.enter_context(mask_study.installed())
        stack.enter_context(patch.object(mod, "run", _tag_worker(mod.run, job, method)))
        stack.enter_context(patch.object(sys, "argv", [sys.argv[0], *argv]))
        return mod.main()


@contextmanager
def audit_context(method):
    """Bind the standard serial audit to one edition and one proposal method."""
    from scripts import x650_benchmark as batch
    if method not in VERSIONS or batch.PROTOCOL["version"] != "x650-nine-v1":
        raise ValueError("Expected a fresh geometry or mask v2 context")
    with ExitStack() as stack:
        stack.enter_context(missions.mesh_receiver())
        if method == "mask":
            stack.enter_context(mask_study.audit_context())
        command, replay = batch._command, batch._replay
        description = dict(batch.PROTOCOL, version=VERSIONS[method], can_inertia="cylinder",
                           can_sha256=can_study.ASSET_SHA256, fruit_receiver="mesh_xy_v1",
                           fruit_points_nm_sha256=LEMON_POINTS, fruit_layers=LEMON_LAYERS)

        def launch(plan, out, job, seed):
            cmd = command(plan, out, job, seed)
            cmd[cmd.index("-m")+1:cmd.index("--job")] = ["ambench_harness.x650.benchmark_v2", "_worker", method]
            return cmd

        def check(out, job, seed, video):
            raw = _read(out/"result.json")
            evidence = _evidence(out, job, seed, method)
            if raw.get("edition") != VERSIONS[method] or raw.get("edition_evidence") != evidence:
                raise ValueError("Missing or inconsistent v2 evidence")
            if method == "geometry" and "proposal_method" in raw:
                raise ValueError("Wrong geometric proposal method")
            if job in can_study.JOBS:
                if (raw.get("physics_study") != can_study._tag("cylinder",method)
                        or raw.get("physics_sha256") != evidence["physics_sha256"]):
                    raise ValueError("Wrong cabinet can model")
            elif "physics_study" in raw or "physics_sha256" in raw:
                raise ValueError("Unexpected physics intervention")
            return dict(replay(out, job, seed, video), edition_evidence=evidence)

        for key, value in (("PROTOCOL",description), ("_command",launch), ("_replay",check)):
            stack.enter_context(patch.object(batch, key, value))
        yield batch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("method", choices=VERSIONS)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="run or verify with benchmark arguments")
    args = parser.parse_args(argv)
    with audit_context(args.method) as batch:
        return batch.main(args.command)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        sys.exit(_worker(sys.argv[2], sys.argv[3:]))
    sys.exit(main())
