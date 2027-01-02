"""Exercise denominator and event pairing on synthetic data, without a new flight."""
from copy import deepcopy
import csv
from itertools import product
import json

import pytest

from scripts.diagnostics import x650_cross_report as report
from test_x650_cross_study import _row


@pytest.fixture
def evidence():
    cells = {(u,c):_row(u,c) for u,c in product(report.UP, report.PATH)}
    template = report.audit._group("I1", 401, cells)
    groups = []
    for job, seed in product(report.JOBS,report.SEEDS):
        g = dict(deepcopy(template), job=job, seed=seed)
        for key, row in g["cells"].items():
            u,c = key.split("-")
            row.update(file=f"{key}/{job}-{seed}", upstream=u, carry=c, stages={"grasp":True},
                       event_ticks={"transport_handoff":2099}, conflicts=[])
        groups.append(g)
    return dict(groups=groups, protocol=report.study.PROTOCOL, missing=[], complete=True,
                verifier_sha256="v"*64, schedule_sha256="a"*64)


def _remove(evidence, group, key):
    row = group["cells"].pop(key)
    group.update(complete=False, matched=False, excluded="incomplete")
    group["pairs"].pop(row["upstream"], None)
    evidence["missing"].append(row["file"])
    evidence["complete"] = False


def _refresh(g):
    for c, (left, right) in list(report.CONTRASTS.items())[:2]:
        g["between_upstream"][c] = report.audit._contrast(
            {"record":g["cells"][left]}, {"record":g["cells"][right]})


def test_full_2_by_2_and_signed_interaction(evidence):
    g = evidence["groups"][0]
    for key in ("center-standard", "feedback-bend"):
        g["cells"][key].update(success=False, outcome="dropped_in_transit")
    _refresh(g)
    result = report.build(evidence, partial=False)
    assert result["status"] == "formal" and result["verified"] == 120
    assert len(result["pairs"]) == 30 and len(result["episodes"]) == 120
    first = result["jobs"]["K1"]
    assert first["matched"]["count"] == first["shared"]["count"] == 10
    assert first["cells"]["feedback-bend"]["tsr"]["rate"] == .9
    assert first["cells"]["center-standard"]["failures"] == {"dropped_in_transit":1}
    effects = first["contrasts"]
    assert effects["standard"]["positive"] == effects["bend"]["negative"] == [401]
    assert effects["standard"]["mean"] == .1 and effects["bend"]["mean"] == -.1
    assert effects["interaction"]["mean"] == -.2
    assert result["pairs"][0]["interaction"] == -2
    assert result["jobs"]["A1"]["contrasts"]["interaction"]["mean"] == 0
    assert first["motion"]["center"]["object"]["median"] == pytest.approx(80.)


def test_paired_radii_use_same_seed_and_same_event(evidence):
    for g in evidence["groups"][:10]:
        for row in g["cells"].values():
            row["placement"]["stable"] = None
        _refresh(g)
    for g, numbers in zip(evidence["groups"][:2], ((10.,1.,15.,2.),(20.,None,35.,1.))):
        for key,radius in zip(("feedback-standard","center-standard","feedback-bend","center-bend"), numbers):
            if radius is not None:
                g["cells"][key]["placement"]["stable"] = dict(
                    radius_mm=radius,error_xy_mm=[radius,0.],tick=4400+int(radius), height_over_support_mm=32.)
        _refresh(g)
    result = report.build(evidence, partial=False)
    stats = {r["contrast"]:r for r in result["events"] if r["job"] == "K1" and r["event"] == "stable"}
    assert stats["standard"]["seeds"] == [401] and stats["standard"]["delta_mm"]["mean"] == 9.
    assert stats["standard"]["left_mm"]["mean"] == 10.
    assert stats["bend"]["seeds"] == [401,402] and stats["bend"]["delta_mm"]["mean"] == 23.5
    assert stats["interaction"]["seeds"] == [401] and stats["interaction"]["delta_mm"]["mean"] == 4.
    assert stats["interaction"]["feedback_route_mm"]["mean"] == 5.
    assert stats["interaction"]["center_route_mm"]["mean"] == 1.
    assert stats["feedback"]["delta_mm"]["mean"] == 10.
    assert stats["center"]["delta_mm"]["mean"] == 1.
    assert len(result["paired_events"]) == 150
    absent = next(x for x in result["events"] if x["event"] == "retreat_stable")
    assert absent["delta_mm"]["n"] == 0 and absent["delta_mm"]["mean"] is None


def test_missed_grasp_reset_mismatch_and_conflicts_keep_separate_counts(evidence):
    first, second, third = evidence["groups"][:3]
    first.update(matched=False, excluded="upstream_failed")
    first["cells"]["feedback-standard"].update(eligible=False, grasp=False, success=False, outcome="no_grasp",
                  refusal="no_target_depth", placement={}, stages=dict(grasp=False))
    first["pairs"]["feedback"] = dict(matched=False,reason="no_common_transport_start")
    second.update(same_reset=False, matched=False, excluded="reset_mismatch")
    third["cells"]["feedback-standard"].update(conflicts=["jaw_stop_conflict"], open_gap_ticks=7)
    result = report.build(evidence, partial=False)
    first_job = result["jobs"]["K1"]
    assert first_job["shared"]["count"] == 9 and first_job["matched"]["count"] == 8
    cell = first_job["cells"]["feedback-standard"]
    assert cell["eligible"] == 9 and cell["gsr"]["rate"] == .9 and cell["tsr"]["n"] == 10
    assert cell["conditional"]["n"] == 8 and cell["conflicts"] == 1
    assert result["pairs"][0]["same_reset"] and not result["pairs"][1]["same_reset"]
    assert "interaction" not in result["pairs"][1]
    assert len(result["conflicts"]) == 1 and result["conflicts"][0]["seed"] == 403
    assert "夹爪开度" in report._text(result)


def test_missing_never_enters_failure_denominators_or_formal_output(evidence):
    for g in evidence["groups"][:10]:
        _remove(evidence, g, "feedback-standard")
    with pytest.raises(ValueError, match="120"):
        report.build(evidence, partial=False)
    result = report.build(evidence, partial=True)
    assert result["verified"] == 110 and result["status"] == "progress"
    first = result["jobs"]["K1"]
    assert first["shared"]["rate"] is first["matched"]["rate"] is None
    assert first["cells"]["feedback-standard"]["gsr"]["n"] == 0
    assert first["cells"]["feedback-standard"]["gsr"]["rate"] is None
    assert first["cells"]["feedback-bend"]["gsr"]["rate"] == 1.
    assert first["contrasts"]["interaction"]["mean"] is None
    assert "success" not in result["episodes"][0]
    assert "进度版" in report._text(result)
    assert report.build(dict(evidence), partial=True)["missing"] == evidence["missing"]


@pytest.mark.parametrize("bad", ["duplicate","wrong_path","wrong_seed","fake_match","missing","protocol"])
def test_inconsistent_grid_refused_in_both_modes(evidence,bad):
    g = evidence["groups"][0]
    if bad == "duplicate":
        evidence["groups"][1] = g
    elif bad == "wrong_path":
        g["cells"]["center-bend"]["file"] = "feedback-standard/K1-401"
    elif bad == "wrong_seed":
        g["seed"] = 201
    elif bad == "fake_match":
        g["pairs"]["feedback"]["matched"] = False
    elif bad == "missing":
        evidence["missing"] = ["wrong"]
    else:
        evidence["protocol"] = "old"
    for partial in (True,False):
        with pytest.raises(ValueError):
            report.build(evidence, partial=partial)


def test_cli_rebuilds_from_verify_and_protects_prior_output(tmp_path,monkeypatch,evidence):
    root, output = tmp_path/"raw", tmp_path/"report"
    root.mkdir()
    schedule = dict(jobs=report.JOBS, seeds=report.SEEDS, sources=report.study._sources(), solver_files={}, video=False)
    (root/"schedule.json").write_text(json.dumps(schedule))
    evidence["schedule_sha256"] = report.digest(root/"schedule.json")
    (root/"cross_summary.json").write_text("DO NOT READ OLD SUMMARY")
    calls = []
    def verify(path, *, partial):
        calls.append((path,partial))
        return evidence
    monkeypatch.setattr(report.audit,"verify",verify)
    args = ["--input",str(root),"--output",str(output)]
    with pytest.raises(ValueError,match="Missing receipts"):
        report.main(args)
    assert not output.exists() and not calls
    report.main(args+["--partial"])
    assert calls == [(root,True)]
    assert "进度版" in (output/"report.md").read_text()
    assert json.loads((output/"report.json").read_text())["status"] == "progress"
    for name,count in (("episodes",120),("pairs",30),("paired_events",150),("rates",42),("conflicts",0)):
        with (output/f"{name}.tsv").open(encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file, delimiter="\t"))
        assert len(rows) == count and all(r["report_status"] == "progress" for r in rows)
        if name == "rates":
            assert rows[0]["n"] == "10" and rows[0]["count"] == "10"
            assert all("/" not in v for row in rows for v in row.values())
    with pytest.raises(SystemExit):
        report.main(args+["--partial"])
    assert len(calls) == 1


def test_empty_real_schedule_progress_and_corrupt_receipt(tmp_path):
    root = tmp_path/"raw"
    root.mkdir()
    plan = dict(protocol=report.study.PROTOCOL, jobs=report.JOBS, seeds=report.SEEDS,
                items=report.study.schedule(report.JOBS,report.SEEDS), solver_files={},
                sources=report.study._sources(), video=False, observation_policy=report.study.feedback_observation.POLICY,
                hz=report.study.HZ, handoff_tick=report.study.HANDOFF)
    (root/"schedule.json").write_text(json.dumps(plan))
    result = report.collect(root,partial=True)
    assert result["verified"] == 0 and len(result["missing"]) == 120
    assert all(r["status"] == "missing" for r in result["episodes"])
    assert all(v["matched"]["rate"] is None for v in result["jobs"].values())
    assert "无法估计" in report._text(result)
    first = root/plan["items"][0]["directory"]
    first.mkdir(parents=True)
    (first/"cross.json").write_text(json.dumps(dict(index=-1)))
    with pytest.raises(ValueError,match="Inconsistent H2"):
        report.collect(root,partial=True)
