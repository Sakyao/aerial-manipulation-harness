"""Check one recorded v3, v4 or v5 side-entry trial, including measured handoffs and clearances.

This is an offline diagnostic. It never commands the vehicle, revises the score,
or counts an intended push against the cabinet handle as a fixture violation.
"""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src"), str(root/"benchmarks/ambench/source/ambench_learn")]

from ambench_harness.x650 import benchmark_v3 as v3, side_clearance, side_stages


def inspect(folder, method, edition="v3"):
    from ambench_harness.x650 import benchmark_v4, benchmark_v5
    protocol = {"v3":v3, "v4":benchmark_v4, "v5":benchmark_v5}[edition]
    folder = folder.resolve(strict=True)
    root = folder.parent
    with protocol.audit_context(method) as batch:
        plan = batch._manifest(root)
        case = v3.previous._read(folder/"case.json")
        job, seed = case["job"], case["seed"]
        if (job not in plan["jobs"] or seed not in plan["seeds"] or folder.name != f"{job}-{seed}"
                or batch.top_entry(job)):
            raise ValueError("Expected one recorded side-entry episode in its original batch")
        checked = batch._inspect(root, plan, job, seed)
        if not checked["verified"]:
            raise ValueError(checked["error"])
        with protocol.scene(job, method):
            stages = side_stages.extract(folder)
            clearance = side_clearance.inspect(folder)
        layer = checked["edition_evidence"]["layer_sha256"]
        if (stages["ticks"] != clearance["ticks"] or stages["outcome"] != checked["outcome"]
                or stages["success"] != checked["success"]
                or clearance["reported_usd_sha256"] != layer):
            raise ValueError("Diagnostic disagrees with the checked episode")
        return dict(protocol=batch.PROTOCOL, job=job, seed=seed,
                    edition_evidence=checked["edition_evidence"], outcome=checked["outcome"],
                    success=checked["success"], stages=stages, clearance=clearance,
                    physical_replay_performed=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--edition", choices=("v3", "v4", "v5"), default="v3")
    parser.add_argument("method", choices=v3.VERSIONS)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    report = inspect(args.input, args.method, args.edition)
    text = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(text+"\n")
    near = report["clearance"]["minimum_non_push"]
    print(report["job"], report["outcome"], "grasp_counts", report["stages"]["grasp_counts"],
          "closest_mm", round(1000*near["distance_m"], 3), "phase", near["phase"])


if __name__ == "__main__":
    main()
