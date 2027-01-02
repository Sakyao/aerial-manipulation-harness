"""Synthetic paired whole episodes only. The physical runner is never started."""
from copy import deepcopy
from hashlib import sha256

import pytest

from scripts.diagnostics import x650_paired_difficulty as d
from test_x650_difficulty import trial
from test_x650_report import archive

reports, export = d.reports, d.export


def _paired(*, opposed=False):
    """All K2 runs fail in both arms. K1/K3 all pass. Other cells are balanced."""
    seeds = list(range(111, 131, 2))
    arms = []
    with reports._grid(seeds):
        for method in ("geometry", "mask"):
            with reports.benchmark.audit_context(method) as batch:
                rows = []
                for job, seed in export.GRID:
                    passed = job in ("K1", "K3") or (job != "K2" and seeds.index(seed) < 5)
                    if opposed and job == "A1":
                        passed = False
                    row = trial(job, seed, success=passed)
                    row["edition_evidence"] = dict(edition=batch.PROTOCOL["version"], job=job, seed=seed,
                                                   layer_sha256="1"*64)
                    rows.append(row)
                report = export.summarize(rows, partial=False)
                report["attrition"] = reports.difficulty._arm(report, allow_partial=False)[0]["by_job"]
                report["audits"] = {method: "2"*64}
                arms.append(report)
        matches = [dict(job=j, seed=s, layer=dict(raw=["1"*64]*2)) for j,s in export.GRID]
        return dict(primary=arms[0], baseline=arms[1], audits={k:"2"*64 for k in ("geometry", "mask")},
                    matching=matches, physical_replay_performed=False, seeds=seeds, **d.paired.compare(*arms))


@pytest.fixture(scope="module")
def comparison():
    return _paired()


def test_end_to_end_from_the_actual_v2_writer(tmp_path, archive):
    geo, mask = archive("geo"), archive("mask", "mask")
    pair, out = tmp_path/"pairs", tmp_path/"checked"
    reports.main(["--primary", str(geo), "--baseline", str(mask), "--output", str(pair)])
    assert d.main(["--input", str(pair), "--output", str(out)]) == 0
    data = export._load(out/"difficulty.json")
    assert data["source_sha256"] == sha256((pair/"comparison.json").read_bytes()).hexdigest()
    assert data["same_level_equivalence"] == "not_established" and data["margin_pp"] is None
    assert all(v["counts"] == {"no_margin":6} for v in data["levels"].values())
    assert set(data["tasks"]) == set(export.JOBS)
    assert data["tasks"]["I3"]["tsr_pair"]["wins"] == 1
    assert data["tasks"]["I3"]["fewer_losses"]["all_held_incomplete"] == 1
    text = (out/"report.md").read_text()
    assert "未指定容差" in text and "同级等难尚未证明" in text
    assert "新灯安装" in text and "灯具撤离 1" in text
    with pytest.raises(SystemExit):
        d.main(["--input", str(pair/"comparison.json"), "--output", str(out)])


def test_tie_and_insufficient_precision_do_not_imply_equal_difficulty(comparison):
    default = d.analyze(comparison)
    checks = default["calibration"]["contrasts"]
    assert len(checks) == 30 and len(default["seeds"]) == 10
    assert default["seeds"][0] == 111 and default["seeds"][-1] == 129
    assert {c["status"] for c in checks if c["kind"]=="same_level"} == {"no_margin"}
    assert {tuple(c["pair"]):c["status"] for c in checks if c["kind"]=="easier_minus_harder"
            and c["pair"][0].startswith("K")} == {("K1","K2"):"ordered", ("K2","K3"):"reversed"}
    assert all(c["status"]=="inconclusive" for c in checks if c["kind"]=="easier_minus_harder"
               and c["pair"][0].startswith("A"))
    small = d.analyze(comparison, 5)
    assert small["calibration"]["margin"] == .05
    assert all(x["counts"] == {"inconclusive":6} for x in small["levels"].values())
    big = d.analyze(comparison, 99)
    assert big["margin_role"] == "sensitivity" and big["same_level_equivalence"]=="not_established"
    assert all(x["counts"] == {"within_margin":6} for x in big["levels"].values())
    assert not big["calibration"]["statistical_screen_passed"]


def test_outside_requires_the_whole_interval_beyond_the_margin():
    data = _paired(opposed=True)
    # Both methods have K1 at 10/10 and A1 at 0/10. The simultaneous lower bound
    # on the difference is just 3.58 percentage points with this sample size.
    assert d.analyze(data, 1)["levels"]["1"]["counts"]["outside_margin"] == 2
    assert d.analyze(data, 5)["levels"]["1"]["counts"] == {"inconclusive":6}


@pytest.mark.parametrize("fault", ["edition", "order", "missing", "layer", "denominator", "interval", "attrition"])
def test_inconsistent_report_never_reaches_calibration(comparison, fault):
    data = deepcopy(comparison)
    first = data["primary"]
    if fault == "edition":
        first["protocol"]["version"] = "x650-nine-v1"
    if fault == "order":
        data["matching"].reverse()
    if fault == "missing":
        first["records"].pop()
    if fault == "layer":
        data["matching"][0]["layer"]["raw"][0] = "3"*64
    if fault == "denominator":
        data["seed_counts"][0]["counts"]["coverage"][2] += 1
    if fault == "interval":
        data["metrics"][1]["conservative"][0] = -12.
    if fault == "attrition":
        first["attrition"]["K1"]["completed"] = 9
    original = export.SEEDS, export.GRID, export.batch.PROTOCOL
    with pytest.raises(ValueError):
        d.analyze(data)
    assert (export.SEEDS, export.GRID, export.batch.PROTOCOL) == original


@pytest.mark.parametrize("margin", [0, -5, 100, float("inf"), float("nan")])
def test_margin_must_be_finite_and_in_percentage_points(comparison, margin):
    with pytest.raises(ValueError, match="margin"):
        d.analyze(comparison, margin)
