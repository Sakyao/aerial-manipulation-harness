"""Detection, diagnosis and recovery are different outcomes with different denominators."""

from collections import Counter, defaultdict
from statistics import mean

from ..unified.stages import compare
from . import PROTOCOL, SCENARIOS
from .cases import read, trace, window


def _rate(rows, predicate):
    n = len(rows)
    count = sum(bool(predicate(r)) for r in rows)
    return dict(count=count, n=n, rate=count/n if n else None)


def metrics(rows):
    nominal = [r for r in rows if r["ground_truth"] == "normal"]
    deviations = [r for r in rows if r["ground_truth"] != "normal"]
    normal_by_pair = {r["pair"]: r for r in nominal}
    matched = [r for r in deviations if r["pair"] in normal_by_pair]
    corrected = [r["recovery_s"] for r in deviations if r["recovered"]]
    extra = [r["scored_s"] - normal_by_pair[r["pair"]]["scored_s"] for r in matched
             if r["success"] and normal_by_pair[r["pair"]]["success"]]

    def detected(row):
        return row["diagnosis"] not in ("normal", "unknown")

    def changed_plan(row):
        first = next((d["action"]["skill"] for d in row["decisions"] if d["action"]["skill"] != "observe"), None)
        return first is not None and first != row["next_skill"]

    return dict(
        scored=len(rows), nominal=len(nominal), deviations=len(deviations),
        detection=_rate(deviations, detected),
        false_alarm=_rate(nominal, detected),
        nominal_intervention=_rate(nominal, changed_plan),
        deviation_intervention=_rate(deviations, changed_plan),
        abstention=_rate(rows, lambda r: r["diagnosis"] == "unknown"),
        diagnosis=_rate(deviations, lambda r: r["diagnosis"] == r["ground_truth"]),
        nominal_completion=_rate(nominal, lambda r: r["success"]),
        recovery=_rate(deviations, lambda r: r["recovered"]),
        completion_after_deviation=_rate(deviations, lambda r: r["success"]),
        detected_recovered_completed=_rate(deviations, lambda r: detected(r) and r["recovered"] and r["success"]),
        matched_both_completed=_rate(matched, lambda r: r["success"] and normal_by_pair[r["pair"]]["success"]),
        mean_recovery_s=mean(corrected) if corrected else None,
        mean_decisions=mean(len(r["decisions"]) for r in deviations) if deviations else None,
        mean_extra_sim_s=mean(extra) if extra else None)


def summarize(runs):
    """Refuse cherry-picked duplicates and nonmatching starts in paired comparisons."""
    histories, scored, skipped, seen, versions = {}, defaultdict(list), Counter(), set(), set()
    for root in runs:
        manifest = read(root / "manifest.json")
        if manifest["protocol"] != PROTOCOL:
            raise ValueError("Expected only V5 recovery episodes")
        versions.add(manifest["revision"])
        if len(versions) != 1:
            raise ValueError("Use one recovery evaluator revision per comparison")
        if manifest["agent"] != "prepare":
            scored.setdefault(manifest["agent_id"], [])
        if not (root / "score.json").exists():
            skipped["missing_result"] += 1
            continue
        row = read(root / "score.json")
        if (any(row[k] != manifest[k] for k in ("protocol", "revision", "key", "pair", "kind", "agent", "agent_id"))
                or (row["next_skill"], row["ground_truth"]) != SCENARIOS[row["kind"]]):
            raise ValueError("Inconsistent episode metadata")
        if not row["physical_start_verified"] or not row["scored"] or row["agent"] == "prepare":
            skipped[row["outcome"]] += 1
            continue
        ident = row["agent_id"], row["key"]
        if ident in seen:
            raise ValueError("Duplicate agent and start")
        seen.add(ident)
        folder = root / "episode" / "recovery"
        result = read(folder / "result.json")["grasp_trial"]
        if dict(result, agent_id=manifest["agent_id"]) != row:
            raise ValueError("Score differs from simulator result")
        data = trace(folder / "trajectory.npz", row["trajectory_sha256"])
        current = window(data, row["prefix_ticks"])
        previous = histories.setdefault(row["key"], current)
        if not compare(previous, current)["passed"]:
            raise ValueError("Different physical handoffs for a shared start")
        scored[row["agent_id"]].append(row)
    shared = set.intersection(*({r["key"] for r in group} for group in scored.values())) if scored else set()
    return dict(protocol=PROTOCOL, revision=next(iter(versions), None), excluded=dict(skipped), common_starts=len(shared),
                by_agent={agent: dict(all=metrics(rows),
                                      common=metrics([r for r in rows if r["key"] in shared]),
                                      by_kind={k: metrics([r for r in rows if r["kind"] == k])
                                               for k in SCENARIOS if any(r["kind"] == k for r in rows)})
                          for agent, rows in scored.items()})
