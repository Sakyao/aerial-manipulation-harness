"""X650 nine-task v4. Matched workshop views and a revised shelf release.

Use geometry or mask before run/verify. The main trial never enables recovery,
changes grasp methods mid-flight, or issues a second closure for the same target.
"""
import argparse
from contextlib import contextmanager, ExitStack
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

from . import benchmark_v3 as core

LAMPS, SHELVES = core.LAMPS, core.SHELVES
VERSIONS = {"geometry": "x650-nine-v4", "mask": "x650-nine-mask-v4"}
SEEDS = tuple(range(1201, 1211))
MODULE = "ambench_harness.x650.benchmark_v4"
_read = core.previous._read
_original_evidence = core._evidence


def _adapter(job):
    # Never import USD or Isaac from the headless audit process at module import.
    if job in LAMPS:
        from . import lamp_v4
        return lamp_v4
    if job in SHELVES:
        from . import shelf_v4
        return shelf_v4
    if job not in ("K1", "A1", "A2", "A3"):
        raise ValueError("Unknown v4 task")


@contextmanager
def _bindings():
    """Scope the adapters to one serial flight/audit, preserving the archived v3 runner."""
    with (patch.object(core, "_adapter", _adapter), patch.object(core, "VERSIONS", VERSIONS),
          patch.object(core, "_evidence", _evidence)):
        yield


@contextmanager
def scene(job, method):
    with _bindings(), core.scene(job, method):
        yield


def _evidence(folder, job, seed, method, *, live=False):
    if method not in VERSIONS:
        raise ValueError("Unknown v4 method")
    folder = Path(folder)
    if job not in LAMPS:
        with _bindings():
            return _original_evidence(folder, job, seed, method, live=live)
    case = _read(folder/"case.json")
    name = f"lamp-v4-{job}-{seed}"
    if ((case["job"], case["seed"], case.get("scene"), case.get("version")) != (job,seed,name,"lamp-v4")
            or (folder/"physics.json").exists() or (folder/"physics.json").is_symlink()):
        raise ValueError("Expected the v4 lamp room")
    scene_file = folder/(name+".json")
    report = _read(scene_file)
    layer = folder/(name+".usda")
    if layer.is_symlink() or report != _read(folder/"scene.json"):
        raise ValueError("Inconsistent v4 scene reports")
    content = layer.read_bytes()
    key = sha256(content).hexdigest()
    if not content.startswith(b"#usda ") or key != report.get("layer_sha256"):
        raise ValueError("Wrong v4 workshop digest")
    details = _adapter(job).evidence(folder, job, seed)
    if not isinstance(details, dict) or not details:
        raise ValueError("No v4 workshop evidence")
    return dict(edition=VERSIONS[method], job=job, seed=seed, layer_sha256=key,
                case_sha256=sha256((folder/"case.json").read_bytes()).hexdigest(),
                scene_sha256=sha256(scene_file.read_bytes()).hexdigest(), workstation=details)


def _worker(method, argv):
    with _bindings():
        return core._worker(method, argv)


@contextmanager
def audit_context(method):
    with _bindings(), core.audit_context(method) as batch, ExitStack() as stack:
        protocol = dict(batch.PROTOCOL, kitchen="meat_can_mid_counter_v4", industry="lamp_workstation_v4")
        command = batch._command

        def launch(plan, out, job, seed):
            cmd = command(plan, out, job, seed)
            cmd[cmd.index("-m")+1] = MODULE
            return cmd

        stack.enter_context(patch.object(batch, "PROTOCOL", protocol))
        stack.enter_context(patch.object(batch, "_command", launch))
        yield batch


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("method", choices=VERSIONS)
    cli.add_argument("command", nargs=argparse.REMAINDER)
    args = cli.parse_args(argv)
    with audit_context(args.method) as batch:
        return batch.main(args.command)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        sys.exit(_worker(sys.argv[2],sys.argv[3:]))
    sys.exit(main())
