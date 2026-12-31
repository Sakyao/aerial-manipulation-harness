"""Matched X650 workstations, one uninterrupted run per task, no retries.

python -m ambench_harness.x650.benchmark_v3 geometry run --jobs K2 I1 --seed 1101 ...
python -m ambench_harness.x650.benchmark_v3 mask verify --input MASK_ROOT --output NEW
"""
import argparse
from contextlib import contextmanager, ExitStack
from functools import wraps
from hashlib import sha256
import sys
from unittest.mock import patch

from ..unified import missions
from . import benchmark_v2 as previous, l1, mask_study, side_trial

VERSIONS = {"geometry": "x650-nine-v3", "mask": "x650-nine-mask-v3"}
LAMPS = ("I1", "I2", "I3")
SHELVES = ("K2", "K3")
SEEDS = tuple(range(1201, 1211))


def _adapter(job):
    if job in SHELVES:
        from . import shelf_v3
        return shelf_v3
    if job in LAMPS:
        from . import lamp_v3
        return lamp_v3
    if job not in ("K1", "A1", "A2", "A3"):
        raise ValueError("Unknown v3 task")


@contextmanager
def scene(job, method):
    """Install the same case, controller and judge during a flight and its audit."""
    if method not in VERSIONS:
        raise ValueError("Unknown proposal method")
    adapter = _adapter(job)
    if adapter is None:
        yield
    else:
        with adapter.installed(method):
            yield


def _evidence(folder, job, seed, method, *, live=False):
    adapter = _adapter(job)
    if adapter is None:
        record = previous._evidence(folder, job, seed, method, live=live)
        return dict(record, edition=VERSIONS[method])
    case = previous._read(folder/"case.json")
    name = f"lamp-v3-{job}-{seed}" if job in LAMPS else f"{job}_native_{seed}"
    if (case["job"], case["seed"], case["scene"]) != (job, seed, name):
        raise ValueError("Wrong v3 workstation identity")
    if job in LAMPS and case.get("version") != "lamp-v3":
        raise ValueError("Expected the shared lamp workstation")
    layer = folder/(name+".usda")
    extra = folder/"physics.json"
    if layer.is_symlink() or extra.exists() or extra.is_symlink():
        raise ValueError("Unexpected scene link or legacy inertia intervention")
    raw = layer.read_bytes()
    digest = sha256(raw).hexdigest()
    report = previous._read(folder/(name+".json"))
    if (not raw.startswith(b"#usda ") or report.get("layer_sha256") != digest
            or report != previous._read(folder/"scene.json")):
        raise ValueError("Inconsistent workstation scene or layer digest")
    details = adapter.evidence(folder, job, seed)
    if not isinstance(details, dict) or not details:
        raise ValueError("Missing workstation evidence")
    return dict(edition=VERSIONS[method], job=job, seed=seed, layer_sha256=digest,
                case_sha256=sha256((folder/"case.json").read_bytes()).hexdigest(),
                scene_sha256=sha256((folder/(name+".json")).read_bytes()).hexdigest(),
                workstation=details)


def _worker(method, argv):
    job = argv[argv.index("--job")+1]
    mod = l1 if job in ("K1", "A1") else side_trial
    if job.startswith("A"):
        previous._assets()
    with ExitStack() as stack:
        stack.enter_context(missions.mesh_receiver())
        if method == "mask":
            stack.enter_context(mask_study.installed())
        stack.enter_context(scene(job, method))
        original = mod.run

        @wraps(original)
        def observed(plant, model, case, state, out, *args, **kwargs):
            if case["job"] != job:
                raise ValueError("Unexpected requested job")
            result = original(plant, model, case, state, out, *args, **kwargs)
            evidence = _evidence(out, job, case["seed"], method, live=True)
            return dict(result, edition=VERSIONS[method], edition_evidence=evidence)

        stack.enter_context(patch.object(mod, "run", observed))
        stack.enter_context(patch.object(sys, "argv", [sys.argv[0], *argv]))
        return mod.main()


@contextmanager
def audit_context(method):
    from scripts import x650_benchmark as batch
    if method not in VERSIONS or batch.PROTOCOL["version"] != "x650-nine-v1":
        raise ValueError("Expected a fresh geometry or mask v3 context")
    with ExitStack() as stack:
        stack.enter_context(missions.mesh_receiver())
        if method == "mask":
            stack.enter_context(mask_study.audit_context())
        command, replay = batch._command, batch._replay
        description = dict(batch.PROTOCOL, version=VERSIONS[method], require_exit=True,
                           station_jitter=list(LAMPS), kitchen="meat_can_mid_counter_v3",
                           industry="lamp_workstation_v3", fruit_receiver="mesh_xy_v1",
                           fruit_points_nm_sha256=previous.LEMON_POINTS, fruit_layers=previous.LEMON_LAYERS)

        def launch(plan, out, job, seed):
            cmd = command(plan, out, job, seed)
            cmd[cmd.index("-m")+1:cmd.index("--job")] = ["ambench_harness.x650.benchmark_v3", "_worker", method]
            return cmd

        def check(out, job, seed, video):
            with scene(job, method):
                raw = previous._read(out/"result.json")
                evidence = _evidence(out, job, seed, method)
                if raw.get("edition") != VERSIONS[method] or raw.get("edition_evidence") != evidence:
                    raise ValueError("Missing or inconsistent v3 evidence")
                if method == "geometry" and "proposal_method" in raw:
                    raise ValueError("Unexpected proposal method")
                if "physics_study" in raw or "physics_sha256" in raw:
                    raise ValueError("Unexpected physics intervention")
                return dict(replay(out, job, seed, video), edition_evidence=evidence)

        for key, value in (("LAMPS", LAMPS), ("PROTOCOL", description),
                           ("_command", launch), ("_replay", check)):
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
