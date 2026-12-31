"""Live re-grasp decisions use planner and robot feedback only."""

from itertools import pairwise
import json

VIEW_OFFSET_M = (0., .03, 0.)
RETURN_LIMIT_S = 12.
ROLL_MODE = "symmetric_feasible"


def policy():
    return dict(view_offset_m=list(VIEW_OFFSET_M), return_limit_s=RETURN_LIMIT_S,
                geometry_after_missed_approach=ROLL_MODE, budget="original_target")


def may_retry(active):
    if active.initial is None or active.phase != "pick":
        return False
    if active.outcome == "empty_gripper":
        return True
    return not active.close_commanded and active.outcome in {"no_grasp", "approach_not_reached"}


def retry_config(active):
    """An unreachable approach can use the other equivalent roll of the same grasp."""
    config = active.request["config"]
    if active.method == "geometry" and active.outcome == "approach_not_reached":
        return dict(config, grasp_execution=dict(active.execution, orientation=ROLL_MODE))
    return config


def attempt(active, row, number):
    """Record the grasp separately from any subsequent delivery or return."""
    start, end = row["start_s"], row["end_s"]
    pick_end = next((start + e["time_s"] for e in row["phase_events"] if e["phase"] == "carry"), end)
    path = active.output / "attempt.json"
    path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    return dict(target=active.target, attempt=number, directory=row["directory"],
                start_s=start, end_s=end, grasp_end_s=pick_end,
                extra_s=pick_end-start+active.control_dt if number > 1 else 0.,
                outcome=row["outcome"], grasp_success=row["stages"].get("grasp") is True,
                orientation=active.execution.get("orientation", "legacy"),
                observation_sha256=row["diagnostics"].get("observation_sha256"),
                trajectory_sha256=row["trajectory_sha256"])


def totals(rows):
    """Per-target grasp denominators and per-case task denominators are distinct."""
    attempts = [a for r in rows for a in r["attempts"]]
    first = [a for a in attempts if a["attempt"] == 1]
    retries = [a for a in attempts if a["attempt"] == 2]
    retried = [r for r in rows if any(a["attempt"] == 2 for a in r["attempts"])]
    return dict(first_attempts=len(first), first_grasp_successes=sum(a["grasp_success"] for a in first),
                retries=len(retries), retry_grasp_successes=sum(a["grasp_success"] for a in retries),
                recovered_grasps=sum(a["grasp_success"] and not prev["grasp_success"]
                                     for r in rows for prev, a in pairwise(r["attempts"])
                                     if a["attempt"] == 2 and prev["target"] == a["target"]),
                extra_s=sum(a["extra_s"] for a in retries),
                cases_with_retry=len(retried), successes_with_retry=sum(r["success"] for r in retried),
                successes_without_retry=sum(r["success"] for r in rows) - sum(r["success"] for r in retried))
