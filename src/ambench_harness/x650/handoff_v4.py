"""Compare a single later grasp in an X650 v4 episode against a fresh unchanged flight."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from ..unified.stages import digest
from . import benchmark_v4 as v4, side_handoff as study, side_handoff_audit as audit

PROTOCOL = "x650-side-handoff-v4"
MODULE = "ambench_harness.x650.handoff_v4"
TARGETS = {"A3": (2, 3), "I3": (2,)}


def _targets(job, requested, strategies):
    if job not in TARGETS or not requested or any(t not in TARGETS[job] for t in requested):
        raise ValueError("Expected A3 fruit 2/3 or the I3 replacement lamp")
    if set(strategies) != set(study.STRATEGIES):
        raise ValueError("Both a mask branch and a repeat control are required")
    return study.schedule(requested, strategies, max(TARGETS[job]))


def _worker(argv, *, backend=v4, protocol=PROTOCOL, selector="adaptive"):
    target, strategy, command = int(argv[0]), argv[1], argv[2:]
    _targets(command[command.index("--job")+1], [target], study.STRATEGIES)
    with patch.object(study, "PROTOCOL", protocol), study.installed(target, strategy, primary=selector):
        return backend._worker("geometry", command)


def _source(batch, folder):
    """Require a complete main-arm reference, including the original simulator receipt."""
    plan = batch._manifest(folder.parent)
    case = v4._read(folder/"case.json")
    job, seed = case["job"], case["seed"]
    if (job not in TARGETS or job not in plan["jobs"] or type(seed) is not int
            or seed not in plan["seeds"] or folder.name != f"{job}-{seed}"):
        raise ValueError("Reference must be a planned A3 or I3 episode")
    receipt = folder.parent/"logs"/(folder.name+".exit.json")
    code = v4._read(receipt)["returncode"]
    if type(code) is not int or code != 0:
        raise ValueError("Unsuccessful reference worker")
    hashes = dict(manifest=digest(folder.parent/"manifest.json"), exit=digest(receipt))
    return job, seed, plan, hashes


def _evidence(folder, job, seed, backend=v4):
    raw = v4._read(folder/"result.json")
    if (raw.get("edition") != backend.VERSIONS["geometry"] or
            any(k in raw for k in ("physics_study", "physics_sha256")) or
            raw.get("edition_evidence") != backend._evidence(folder, job, seed, "geometry")):
        raise ValueError("Expected the primary method with unchanged scene and physics")
    if backend is v4:
        if "proposal_method" in raw:
            raise ValueError("Expected v4 geometry")
    elif (any(raw.get(key) != value for key, value in backend._labels("geometry").items())
          or raw.get("perception") != backend.cloud_execution.PERCEPTION):
        raise ValueError("Unexpected measured handoff policy")


def _sources(backend=v4):
    # Pin the scoring and v4 adapters in addition to the standard controller and solver.
    base = Path(__file__).resolve().parent
    names = ("handoff_v4", "side_handoff_audit", "side_stages", "check_side", "workcell",
             "benchmark_v2", "benchmark_v3", "benchmark_v4", "lamp", "lamp_asset", "lamp_v3", "lamp_v4")
    if backend is not v4:
        names += ("handoff_v5", "benchmark_v5", "cloud_grasp", "cloud_execution", "grasp_safety",
                  "wrist_geometry", "flight", "evidence", "rgbd", "mpc")
    return dict({k:digest(base/(k+".py")) for k in names},
                missions=digest(base.parent/"unified"/"missions.py"))


def _joint(records):
    """Only paired entries in both arms can be used to compare the two methods."""
    by_target = {}
    for row in records:
        slot = by_target.setdefault(row["target"], {})
        if row["matched"]:
            slot[row["strategy"]] = row["branch"]
    common = [i for i, slot in by_target.items() if set(slot) == set(study.STRATEGIES)]
    out = dict(requested=len(by_target), matched=len(common), targets=common)
    for method in study.STRATEGIES:
        rows = [by_target[i][method] for i in common]
        out[method] = dict(grasps=sum(r["grasp"] for r in rows),
                           full_successes=sum(r["full_success"] for r in rows))
    return out


@contextmanager
def _context(args, *, backend=v4, protocol=PROTOCOL, module=MODULE):
    reference = args.reference.resolve()
    with backend.audit_context("geometry") as batch:
        job, seed, plan, frozen = _source(batch, reference)
        if args.command == "run":
            _targets(job, args.target, args.strategy)
            if str(args.arc_solver.resolve()) != plan["arc_solver"]:
                raise ValueError("Use the reference ARC build")
        original_read, original_verify = audit.read, audit.verify
        original_child, fingerprints = study._child_command, study._fingerprints

        def read(folder, cell=None):
            folder = Path(folder).resolve()
            if cell is None and (folder != reference or _source(batch, folder)[3] != frozen):
                raise ValueError("Reference changed during study")
            _evidence(folder, job, seed, backend)
            episode = original_read(folder, cell, expected_protocol=batch.PROTOCOL)
            if cell is None:
                episode["row"]["sha256"].update(frozen)
            return episode

        def child(*params):
            cmd = original_child(*params)
            cmd[cmd.index("-m")+1] = module
            cmd[cmd.index("--selector")+1] = batch.PROTOCOL["selector"]
            return cmd

        def implementation(build):
            return dict(fingerprints(build), adapters=_sources(backend))

        def verify(folder, root):
            saved = v4._read(root/"schedule.json")
            _targets(job, saved["targets"], saved["strategies"])
            if saved["implementation"]["adapters"] != _sources(backend):
                raise ValueError("Changed handoff implementation")
            report = original_verify(folder, root)
            seen = set()
            for row in report["records"]:
                if "branch" in row:
                    files = v4._read(root/(row["directory"]+".json"))["files"]
                    key = files["states.npz"], files["nmpc.csv"]
                    if key in seen:
                        raise ValueError("Duplicated branch evidence")
                    seen.add(key)
            return dict(report, joint=_joint(report["records"]))

        with (backend.scene(job, "geometry"), patch.object(study, "PROTOCOL", protocol),
              patch.object(study, "_child_command", child), patch.object(study, "_fingerprints", implementation),
              patch.object(audit, "read", read), patch.object(audit, "verify", verify)):
            yield


def main(argv=None, *, backend=v4, protocol=PROTOCOL, module=MODULE):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_worker"]:
        return _worker(argv[1:], backend=backend, protocol=protocol,
                       selector="adaptive" if backend is v4 else backend.SELECTORS["geometry"])
    parser = argparse.ArgumentParser(description=f"Compare a later grasp against a fresh unchanged flight ({protocol}).", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    check = commands.add_parser("verify")
    for cmd in (run, check):
        cmd.add_argument("--reference", type=Path, required=True)
    run.add_argument("--target", type=int, nargs="+", required=True)
    run.add_argument("--strategy", choices=study.STRATEGIES, nargs="+", default=list(study.STRATEGIES))
    run.add_argument("--arc-solver", type=Path, required=True)
    run.add_argument("--kit-root", type=Path)
    run.add_argument("--output", type=Path, required=True)
    check.add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)
    with _context(args, backend=backend, protocol=protocol, module=module):
        if args.command == "run":
            return study._run(args)
        report = audit.verify(args.reference, args.input)
        if report != v4._read(args.input/"handoff_summary.json"):
            raise ValueError("Stored handoff summary differs from reconstructed evidence")
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
