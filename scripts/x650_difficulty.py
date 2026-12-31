"""Decompose complete-episode attrition in an already audited X650 report.

Read summary.json or comparison.json. Does not read simulator state, rerun the
judge, estimate an independent stage effect, or set an equivalence margin.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

if __package__:
    from . import compare_x650_benchmark as paired
else:
    import compare_x650_benchmark as paired


export = paired.export
LOSSES = ("no_first_opportunity", "first_grasp_failed", "first_held_not_all", "all_held_incomplete")
_require = export._require


def classify(row):
    """One outcome per episode, irrespective of the number of grasp opportunities."""
    _require(row["status"] == "verified" and type(row["success"]) is bool, "Expected a verified trial")
    held = paired._grips(row)
    values = list(held.values())
    _require(row["targets"] == export.TARGETS[row["job"]] and len(values) <= row["targets"]
             and [i for i, _ in held] == list(range(len(values)))
             and all(type(v) is bool for v in values) and all(values[:-1]), "Invalid grasp sequence")
    if row["success"]:
        _require(row["grasped"] == row["targets"], "Delivery without all grasps")
        return "completed"
    if not values:
        return LOSSES[0]
    if not values[0]:
        return LOSSES[1]
    if row["grasped"] < row["targets"]:
        return LOSSES[2]
    return LOSSES[3]


def _job(rows):
    n = len(rows)
    counts = Counter(classify(row) for row in rows)
    first = n-counts[LOSSES[0]]-counts[LOSSES[1]]
    return dict(verified=n, first_entered=n-counts[LOSSES[0]],
                first_grasped=first, all_grasped=first-counts[LOSSES[2]],
                completed=counts["completed"], tsr=counts["completed"]/n if n else None,
                completion_given_first=counts["completed"]/first if first else None,
                losses={key: counts[key] for key in LOSSES},
                failed_stages=dict(Counter(r["failed_stage"] for r in rows if not r["success"])))


def _arm(summary, *, allow_partial):
    _require(summary["protocol"] == export.batch.PROTOCOL, "Mismatched benchmark arm")
    partial = summary["mode"] == "进度稿"
    _require(allow_partial or not partial, "Paired comparison requires complete batches")
    records = summary["records"]
    rebuilt = export.summarize(records, partial=partial)
    for key in rebuilt:
        _require(rebuilt[key] == summary[key], f"Inconsistent report field: {key}")
    _require(all(r["status"] in ("verified", "pending", "missing", "verification_failure",
                                 "infrastructure_failure") for r in records), "Unexpected trial status")
    trials = {(r["job"], r["seed"]): r for r in records if r["status"] == "verified"}
    by_job = {job: _job([r for (j, _), r in trials.items() if j == job]) for job in export.JOBS}
    return dict(mode=summary["mode"], method=summary["protocol"]["observation_policy"], statuses=summary["statuses"],
                by_job=by_job), trials


def describe(report):
    """Use checked report counts. Deliberately leave inference to the paired tool."""
    dual = "primary" in report
    _require(report.get("audits"), "Expected the source audit digests")
    arm, left = _arm(report["primary"] if dual else report, allow_partial=not dual)
    result = dict(primary=arm, physical_replay=False, same_level_equivalence="not_established")
    if not dual:
        return result

    with paired.benchmark.audit_context("mask"):
        baseline, right = _arm(report["baseline"], allow_partial=False)
    keys = list(export.GRID)
    _require([(r["job"], r["seed"]) for r in report["matching"]] == keys, "Missing matching evidence")
    expected = [dict(job=j, seed=s, counts=paired._pair(left[j, s], right[j, s])) for j, s in keys]
    _require(report["seed_counts"] == expected, "Inconsistent paired counts")
    differences = {}
    for job in export.JOBS:
        a, b = arm["by_job"][job], baseline["by_job"][job]
        # On the common denominator, reduction in the four losses sums to
        # the observed increase in task completion. No causal interpretation.
        changes = {k: b["losses"][k]-a["losses"][k] for k in LOSSES}
        _require(sum(changes.values()) == a["completed"]-b["completed"], "Inconsistent attrition")
        # Keep discordant pairs visible even if they cancel in the marginals.
        outcomes = Counter((classify(right[job, s]), classify(left[job, s])) for s in export.SEEDS)
        differences[job] = dict(paired_episodes=a["verified"], fewer_losses=changes,
                                joint_outcomes=[dict(baseline=u, primary=v, count=n)
                                                for (u, v), n in sorted(outcomes.items())],
                                tsr_delta=sum(changes.values())/a["verified"])
    result.update(baseline=baseline, paired=differences)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="summary.json or comparison.json")
    parser.add_argument("--output", type=Path, help="New JSON file, otherwise print to stdout")
    args = parser.parse_args(argv)
    digests = {}
    data = export._load(args.input, digests)
    report = dict(source_sha256=digests[str(args.input)], **describe(data))
    text = json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            print(text, file=out)
    else:
        print(text)


if __name__ == "__main__":
    main()
