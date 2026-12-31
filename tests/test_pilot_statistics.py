from copy import deepcopy

import pytest

from ambench_harness.unified.missions import JOBS
from scripts.pilot_statistics import statistics, markdown


def example():
    audit = dict(methods=["geometry", "ggcnn"], seeds=list(range(10)), planned=180,
                 scored=180, summary={}, task_catalogue="example")
    rows = []
    for method in audit["methods"]:
        by_job = {}
        audit["summary"][method] = dict(by_job=by_job)
        for job in JOBS:
            success = method == "geometry"
            for s in audit["seeds"]:
                rows.append(dict(job=job, seed=s, method=method, status="scored", success=str(int(success)),
                                 outcome="delivery_success" if success else "no_grasp"))
            by_job[job] = dict(tsr=dict(successes=int(success)*10, n=10))
    return audit, rows


def test_paired_controls_use_task_as_unit():
    data = statistics(*example())
    assert len(data["pairs"]) == 9
    for row in data["pairs"]:
        assert row["left_only"] == row["n"] == 10
        assert row["right_only"] == 0
        assert row["bonferroni_p"] == pytest.approx(18/1024)
    assert not data["difficulty"]["statistical_screen_passed"]
    assert "no_grasp × 10" in markdown(data)


def test_missing_is_neither_a_loss_nor_a_completed_test():
    audit, rows = example()
    audit["scored"] -= 1
    rows[0].update(status="missing", success="")
    job = rows[0]["job"]
    audit["summary"]["geometry"]["by_job"][job]["tsr"] = dict(successes=9, n=9)
    results = statistics(audit, rows)
    assert not results["complete"]
    assert results["pairs"][0]["exact_p"] is None
    assert results["pairs"][0]["n"] == 9
    assert results["difficulty"]["missing"] == [["geometry", job]]


def test_inconsistent_audit_and_tsv_cannot_be_combined():
    audit, rows = example()
    with pytest.raises(ValueError, match="Duplicate"):
        statistics(audit, rows + [deepcopy(rows[0])])
    with pytest.raises(ValueError, match="Incomplete"):
        statistics(audit, rows[1:])
    rows[0]["success"] = "0"
    with pytest.raises(ValueError, match="disagrees"):
        statistics(audit, rows)
