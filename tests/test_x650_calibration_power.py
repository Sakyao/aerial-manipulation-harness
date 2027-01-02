"""Tests for planning mathematics only. No physics run is read or synthesized."""
import csv
from itertools import combinations, product
import json
from math import comb

import pytest

from ambench_harness.x650 import calibration
from scripts.diagnostics import x650_calibration_power as planner


def test_matches_frozen_calibrator_at_every_count():
    # Boolean vectors are only test inputs to the reference interval routine.
    n = 10
    low, high = planner._bounds(n)
    rows = {("g", job): {i: i < k for i in range(n)} for k, job in enumerate(calibration.missions.JOBS)}
    rows.update({("m", "K1"): {i: i < 9 for i in range(n)}, ("m", "K2"): dict.fromkeys(range(n), True)})
    report = calibration.compare_rates(rows, methods=("g", "m"), seeds=range(n))
    assert report["per_cell_confidence"] == planner.CONFIDENCE
    seen = set()
    for jobs in report["rates"].values():
        for cell in jobs.values():
            k = cell["success"]
            seen.add(k)
            assert cell["interval"] == pytest.approx([low[k], high[k]], abs=1e-13)
    assert seen == set(range(11))


def test_ten_no_strict_chain_and_only_extreme_pair_can_order():
    d = planner.enumerate_ten([10, 50, 65])
    assert d["strict_order_vectors"] == [[10, 0]]
    assert d["adjacent"] == dict(total_vectors=121, passing=1,
                                 nonsaturated_vectors=81, passing_nonsaturated=0)
    assert d["reversed"]["passing"] == 1
    assert d["inconclusive"]["passing"] == 119
    assert d["both_adjacent"] == dict(total_vectors=1331, passing=0,
                                      nonsaturated_vectors=729, passing_nonsaturated=0)
    assert d["global_screen_impossible_from_ordering"]
    assert d["two_perfect_halfwidth_pp"] == pytest.approx(48.20751483)
    tight, wide, wider = d["same_level"]
    assert tight["three_sites"]["passing"] == 0
    assert wide["three_sites"]["passing"] == 2
    assert wide["three_sites"]["passing_nonsaturated"] == 0
    assert wider["three_sites"]["passing_nonsaturated"] == 2


def test_three_sites_requires_all_pairs_including_the_outer_pair():
    low, high = planner._bounds(10)
    margins = [48, 61, 70, 85, 99]
    for row in planner.enumerate_ten(margins)["same_level"]:
        for key, size in (("pair", 2), ("three_sites", 3)):
            good = [counts for counts in product(range(11), repeat=size)
                    if all(max(high[a]-low[b], high[b]-low[a]) <= row["margin_pp"]/100
                           for a, b in combinations(counts, 2))]
            assert row[key]["passing"] == len(good)
            assert row[key]["passing_nonsaturated"] == sum(0 < min(c) and max(c) < 10 for c in good)


def test_raw_and_nonsaturated_probabilities_are_both_unconditional():
    result = planner.plan([.9, .7], [.8, .8], [10, 50], [10])
    a, b, c = result["pair_probabilities"]
    assert a["interval_probability"] == pytest.approx(.9**10 * .3**10)
    assert a["joint_nonsaturated_probability"] == 0.
    assert b["interval_probability"] == 0.
    assert c["interval_probability"] == pytest.approx(.8**20 + .2**20)
    assert c["joint_nonsaturated_probability"] == 0.
    assert result["global_power"] is None


def test_pair_probabilities_against_direct_binomial_sum():
    n = 30
    low, high = planner._bounds(n)
    rates = [.84, .66]
    result = planner.plan(rates, rates, [40], [n])

    def mass(k, p):
        return comb(n, k) * p**k * (1-p)**(n-k)

    for row in result["pair_probabilities"]:
        raw, interior = 0., 0.
        for a, b in product(range(n+1), repeat=2):
            lo, hi = low[a]-high[b], high[a]-low[b]
            accept = lo > 0 if row["event"] == "ordered" else (lo >= -.4 and hi <= .4)
            if accept:
                weight = mass(a, rates[0]) * mass(b, rates[1])
                raw += weight
                if 0 < a < n and 0 < b < n:
                    interior += weight
        assert 0 < interior < raw
        assert row["interval_probability"] == pytest.approx(raw, rel=1e-11)
        assert row["joint_nonsaturated_probability"] == pytest.approx(interior, rel=1e-11)


def test_degenerate_rates_do_not_pass_the_saturation_check():
    rows = planner.plan([1, 0], [1, 1], [50], [1, 10])["pair_probabilities"]
    assert [r["interval_probability"] for r in rows] == [0., 0., 1., 1.]
    assert all(r["joint_nonsaturated_probability"] == 0 for r in rows)


@pytest.mark.parametrize("changes", [
    dict(order_rates=[-1, 1]), dict(same_rates=[1, float("nan")]), dict(order_rates=[.8]),
    dict(same_rates=[0, True]), dict(margins_pp=[]), dict(margins_pp=[5, 5]),
    dict(margins_pp=[float("inf")]), dict(margins_pp=[0]), dict(margins_pp=[100]),
    dict(sizes=[]), dict(sizes=[10, 10]), dict(sizes=[0]), dict(sizes=[1.5]),
])
def test_rejects_invalid_design(changes):
    args = dict(order_rates=[.8, .6], same_rates=[.8, .8], margins_pp=[10], sizes=[10])
    with pytest.raises(ValueError):
        planner.plan(**dict(args, **changes))


def test_command_writes_consistent_fresh_report(tmp_path):
    dest = tmp_path / "planning"
    args = ["--order-rates", ".9", ".7", "--same-rates", ".8", ".8", "--margin-pp", "5", "10",
            "--sizes", "10", "30", "--output", str(dest)]
    assert planner.main(args) == 0
    data = json.loads((dest / "planning.json").read_text())
    assert data["observed_episodes"] == 0 and not data["physics_executed"]
    assert (dest / "report.md").read_text() == planner.document(data)
    with (dest / "pairs.tsv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == 6
    assert [float(r["interval_probability"]) for r in rows] == [
        r["interval_probability"] for r in data["pair_probabilities"]]
    (dest / "report.md").write_text("keep")
    with pytest.raises(SystemExit):
        planner.main(args)
    assert (dest / "report.md").read_text() == "keep"
