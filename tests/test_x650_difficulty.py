"""Episode counts are descriptive. Never invent progress, shots or an equivalence margin."""
import json

import pytest

from scripts import x650_difficulty as d


def trial(job, seed, grips=None, success=True):
    count = d.export.TARGETS[job]
    grips = [True]*count if grips is None else grips
    return dict(job=job, seed=seed, success=success, targets=count, status="verified", entered=len(grips),
                grasped=sum(grips), stages=[["grasp", v] for v in grips], seconds=12., reframes=0,
                failed_stage="" if success else "transport", video="",
                spans=[dict(target=str(i)) for i in range(len(grips))])


def test_partition_handles_access_and_long_chains_without_independence_assumption():
    rows = [trial("A3", i, held, False) for i, held in enumerate(([], [False], [True], [True, False],
                                                                [True, True, True]))]
    rows.append(trial("A3", 5))
    result = d._job(rows)
    assert list(result["losses"].values()) == [1, 1, 2, 1]
    assert result["first_grasped"] == 4 and result["all_grasped"] == 2
    assert result["tsr"] == pytest.approx(1/6) and result["completion_given_first"] == .25
    assert d.classify(trial("K3", 0, [], False)) == "no_first_opportunity"
    assert d.classify(trial("I3", 0, [True], False)) == "first_held_not_all"
    invalid = trial("A3", 0, [True], False)
    invalid["spans"].append(dict(target="1", invalid_start=True))
    assert d.classify(invalid) == "first_held_not_all"


@pytest.mark.parametrize("grips,success", [([True], True), ([False, True], False), ([1], False)])
def test_inconsistent_chain_is_rejected(grips, success):
    with pytest.raises(ValueError):
        d.classify(trial("I3", 0, grips, success))


def test_partial_has_no_inferred_comparison_or_failure_from_missing_data(tmp_path):
    records = [dict(job=j, seed=s, status="pending") for j, s in d.export.GRID]
    records[0] = trial(*d.export.GRID[0])
    records[1]["status"] = "infrastructure_failure"
    report = dict(d.export.summarize(records, partial=True), audits={"audit.json": "0"*64})
    path = tmp_path/"summary.json"
    path.write_text(json.dumps(report))
    out = tmp_path/"losses.json"
    d.main(["--input", str(path), "--output", str(out)])
    data = json.loads(out.read_text())
    assert data["primary"]["by_job"]["K1"]["verified"] == 1
    assert data["primary"]["by_job"]["I3"]["tsr"] is None
    assert "paired" not in data and data["same_level_equivalence"] == "not_established"
    with pytest.raises(FileExistsError):
        d.main(["--input", str(path), "--output", str(out)])


def test_paired_changes_sum_to_the_tsr_gap():
    left = [trial(*k) for k in d.export.GRID]
    right = [trial(*k) for k in d.export.GRID]
    left[d.export.GRID.index(("A3", 1501))] = trial("A3", 1501, [True, True, True], False)
    right[d.export.GRID.index(("A3", 1502))] = trial("A3", 1502, [True, False], False)
    right[d.export.GRID.index(("A3", 1503))] = trial("A3", 1503, [False], False)
    with d.paired.benchmark.audit_context("mask"):
        baseline = d.export.summarize(right, partial=False)
    paired = dict(audits={"inputs": "0"*64}, primary=d.export.summarize(left, partial=False), baseline=baseline,
                  matching=[dict(job=j, seed=s) for j, s in d.export.GRID],
                  seed_counts=[dict(job=j, seed=s, counts=d.paired._pair(a, b))
                               for (j, s), a, b in zip(d.export.GRID, left, right)])
    attrition = d.describe(paired)["paired"]["A3"]
    assert list(attrition["fewer_losses"].values()) == [0, 1, 1, -1]
    assert sum(p["count"] for p in attrition["joint_outcomes"] if p["baseline"] != p["primary"]) == 3
    assert attrition["tsr_delta"] == .1
    paired["seed_counts"][0]["counts"]["tsr"][0] = -1
    with pytest.raises(ValueError, match="Inconsistent paired counts"):
        d.describe(paired)
