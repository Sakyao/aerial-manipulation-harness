"""Nine orders with a high industrial fixture. Expert diagnostics have separate identities."""
from contextlib import contextmanager
import sys
from unittest.mock import patch

from . import benchmark_v5 as common, high_lamp, side_trial

MODULE = "ambench_harness.x650.benchmark_high"
VERSIONS = {"geometry": "x650-nine-high-v6", "mask": "x650-nine-high-mask-v6",
            "expert": "x650-high-expert-diagnostic"}
SEEDS = tuple(range(1501, 1511))
LAMPS = common.LAMPS
SCENE, EVIDENCE = common.scene, common._evidence


def scene(job, method):
    if job in LAMPS:
        return high_lamp.installed("geometry" if method == "expert" else method)
    if method == "expert":
        raise ValueError("Expert diagnostics are only for the high fixture")
    return SCENE(job, method)


def evidence(folder, job, seed, method, *, live=False):
    if job not in LAMPS:
        return EVIDENCE(folder, job, seed, method, live=live)
    if (folder/"physics.json").exists() or (folder/"physics.json").is_symlink():
        raise ValueError("Unexpected physics modification")
    record = high_lamp.evidence(folder, job, seed)
    return dict(record, edition=VERSIONS[method], workstation=record)


@contextmanager
def bindings():
    with (patch.object(common, "MODULE", MODULE), patch.object(common, "VERSIONS", VERSIONS),
          patch.object(common, "scene", scene), patch.object(common, "_evidence", evidence)):
        yield


@contextmanager
def audit_context(method):
    if method == "expert":
        from scripts import x650_benchmark as batch
        command, replay = batch._command, batch._replay
        protocol = dict(batch.PROTOCOL, version=VERSIONS[method], require_exit=True,
                        selector="nominal", observation_policy="privileged_reference",
                        station_jitter=list(LAMPS), industry=high_lamp.VERSION)

        def launch(plan, out, job, seed):
            if job not in LAMPS:
                raise ValueError("Expected a high fixture diagnostic")
            cmd = command(plan, out, job, seed)
            cmd[cmd.index("-m")+1:cmd.index("--job")] = [MODULE, "_worker", method]
            cmd[cmd.index("--selector")+1] = "nominal"
            return cmd

        def check(out, job, seed, video):
            with scene(job, method):
                record = evidence(out, job, seed, method)
                return dict(replay(out, job, seed, video), edition_evidence=record)

        with (patch.object(batch, "PROTOCOL", protocol), patch.object(batch, "LAMPS", LAMPS),
              patch.object(batch, "_command", launch), patch.object(batch, "_replay", check)):
            yield batch
    else:
        with bindings(), common.audit_context(method) as batch:
            batch.PROTOCOL.update(industry=high_lamp.VERSION, industrial_posture="vertical")
            yield batch


def main(argv):
    worker = argv[0] == "_worker"
    method, *args = argv[1:] if worker else argv
    if method not in VERSIONS:
        raise ValueError("Unknown method")
    if not worker:
        with audit_context(method) as batch:
            return batch.main(args)
    if method == "expert":
        if args[args.index("--selector")+1] != "nominal":
            raise ValueError("Expected privileged expert")
        with scene(args[args.index("--job")+1], method), patch.object(sys, "argv", [sys.argv[0], *args]):
            return side_trial.main()
    with bindings():
        return common._worker(method, args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
