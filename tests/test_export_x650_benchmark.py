"""Counterexamples for the aggregation protocol. No synthetic row is a measured flight."""
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import export_x650_benchmark as export


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def row(root, job, seed, issue="", video=True):
    name = f"{job}-{seed}"
    folder = root/name
    folder.mkdir()
    n = export.TARGETS[job]
    names = (export.high_lamp.targets({"job":job}) if job in export.batch.LAMPS else
             [f"/World/fruit{i}" for i in range(n)])
    case = dict(job=job, seed=seed, target=names[0], targets=names)
    dump(folder/"case.json", case)
    entered = {"door_not_open": 0, "old_failed": 1, "second_refused": 2}.get(issue, n)
    if issue == "detached":
        entered = 2
    score = dict(success=not issue, outcome=issue or "delivery_success")
    stages = dict.fromkeys(export.STANDARD, True)
    if export.batch.top_entry(job):
        if issue == "no_grasp":
            stages = dict.fromkeys(export.STANDARD)
            stages["grasp"] = False
            video = False
        score.update(stages=stages, audit_passed=None)
    else:
        obs = []
        phase = ["access"]*3 if job == "K3" else []
        ids = [0]*len(phase)
        cycles = []
        for i in range(entered):
            start = len(ids)
            obs.append(dict(target=names[i], tick=start))
            if issue == "second_refused" and i == 1:
                obs.append(dict(target=names[i], tick=start+1))
            phase.extend(["pick", "pick", "carry"])
            ids.extend([i]*3)
            if issue == "detached" and i == 1:
                continue
            curr = dict(success=True, target=names[i], start_tick=start, stages=stages)
            if issue == "second_refused" and i == 1:
                curr.update(success=False, stages=dict(dict.fromkeys(export.STANDARD), grasp=False),
                            detail="insufficient_bilateral_support")
            cycles.append(curr)
        np.savez(folder/"states.npz", phase=phase, cycle=ids)
        dump(folder/"observations.json", obs)
        if job in export.batch.LAMPS:
            stages = dict(new_grasp=True, insert=True, new_release=True, new_retreat=True)
            if job == "I1":
                stages = dict(old_grasp=True, recycle=True, old_release=True, old_retreat=True)
            if job == "I3":
                if issue == "old_failed":
                    stages = dict.fromkeys(stages)
                    stages.update(old_grasp=True, recycle=False, old_release=None, old_retreat=None)
                else:
                    stages.update(old_grasp=True, recycle=True, old_release=True, old_retreat=True)
            score.update(stages=stages)
        else:
            score.update(cycles=cycles, access={"opening_m": .0 if not entered else .48})
        if issue == "detached":
            score["outcome"] = "invalid_reference_already_detached"
        if issue == "second_refused":
            score["outcome"] = "no_grasp"
    (root/"logs").mkdir(exist_ok=True)
    dump(root/"logs"/(name+".exit.json"), {"returncode":0})
    raw = dict(score, job=job, seed=seed, observation_count=1, ticks=0 if issue == "no_grasp" else 120)
    dump(folder/"result.json", raw)
    return dict(job=job, seed=seed, status="verified", verified=True, directory=str(folder),
                log=str(root/"logs"/(name+".log")), video_requested=True,
                video="verified" if video else "not_recorded", success=score["success"],
                outcome=score["outcome"], score=score)


@pytest.fixture
def shard(tmp_path, monkeypatch):
    """Use real manifest/merge code. Mock only the pre-existing Isaac replayer."""
    checks = {}

    def replay(out, job, seed, video):
        return checks[out.resolve()]

    monkeypatch.setattr(export.batch, "_replay", replay)

    def make(label, jobs=export.JOBS, seeds=export.SEEDS, issues=None, stop=None):
        root = tmp_path/label
        root.mkdir()
        plan = dict(jobs=jobs, seeds=seeds, protocol=export.batch.PROTOCOL, video="all")
        dump(root/"manifest.json", plan)
        data = dict(jobs={j: [] for j in jobs}, seeds=seeds, inputs=[str(root)],
                    protocol=export.batch.PROTOCOL, planned=len(jobs)*len(seeds), checked=0,
                    errors=[], verified=False)
        for job, seed in product(jobs, seeds):
            if stop is not None and data["checked"] == stop:
                break
            r = row(root, job, seed, (issues or {}).get((job, seed), ""))
            checks[Path(r["directory"])] = {k: v for k, v in r.items() if k not in (
                "status", "verified", "video_requested", "log", "directory")}
            data["jobs"][job].append(r)
            data["checked"] += 1
        data["verified"] = data["checked"] == data["planned"]
        dump(root/"audit.json", data)
        return root

    return make


def test_full_cross_shard_export_counts_conditional_grasps_and_target_coverage(tmp_path, shard):
    first = shard("one", seeds=export.SEEDS[:5], issues={("K1", 1501): "no_grasp", ("K3", 1503): "door_not_open",
                   ("A3", 1501): "second_refused", ("I3", 1502): "old_failed"})
    last = shard("two", seeds=export.SEEDS[5:])
    dest = tmp_path/"report"
    assert export.main(["--input", str(first), str(last/"audit.json"), "--output", str(dest)]) == 0
    report = export._load(dest/"summary.json")
    assert report["mode"] == "完整批次" and len(report["audits"]) == 2
    assert report["totals"] == dict(episodes=90, successes=86, targets=120, entered=117, grasped=115)
    tasks = {t["job"]: t for t in report["tasks"]}
    assert tasks["A3"]["episodes"] == tasks["I3"]["episodes"] == 10
    assert tasks["A3"]["gsr"] == pytest.approx(28/29)
    assert tasks["A3"]["coverage"] == pytest.approx(29/30)
    assert tasks["A3"]["yield_rate"] == pytest.approx(28/30)
    assert tasks["A3"]["reframes"] == 1
    assert tasks["K3"]["gsr"] == 1. and tasks["K3"]["coverage"] == .90
    assert tasks["K1"]["gsr"] == .90 and tasks["K1"]["coverage"] == 1.
    assert tasks["I3"]["gsr"] == 1. and tasks["I3"]["yield_rate"] == .95
    assert tasks["A2"]["interval"][0] == pytest.approx(.6915029)
    assert report["macro"]["gsr"] == pytest.approx((7+.9+28/29)/9)
    assert report["macro"]["tsr"] == pytest.approx(86/90)
    assert report["macro"]["gsr"] != pytest.approx(115/117)
    refusal = next(r for r in report["records"] if r["job"] == "A3" and not r["success"])
    assert refusal["failed_cycle"] == 2 and refusal["failed_target"] == "/World/fruit1"
    stages = {(r["job"], r["stage"]): r for r in report["stages"]}
    assert stages["I3", "recycle"]["success"] == 9
    assert stages["I3", "insert"]["adjudicated"] == 9
    assert stages["K3", "access"]["rate"] == .9
    assert stages["A3", "retreat"]["adjudicated"] == 28
    for key, n in [("tasks", 9), ("evidence", 90), ("failures", 4), ("difficulty", 3), ("aggregate", 1)]:
        with (dest/(key+".tsv")).open(encoding="utf-8-sig") as file:
            body = list(csv.DictReader(file, delimiter="\t"))
            assert len(body) == n and all(r["报告状态"] == "完整批次" for r in body)
            if key == "tasks":
                assert all("/" not in v for r in body for v in r.values())
    assert "宏平均" in (dest/"report.md").read_text()


def test_no_attempt_has_undefined_gsr_but_zero_coverage(shard):
    root = shard("door", jobs=["K3"], seeds=[1501], issues={("K3", 1501):"door_not_open"})
    rows = export.collect([root], partial=True)
    task = export.summarize(rows, partial=True)["tasks"][2]
    assert task["gsr"] is None and task["coverage"] == task["yield_rate"] == 0.
    assert next(r for r in rows if r["job"] == "K3")["failed_stage"] == "access"


def test_invalid_reference_is_not_an_eligible_grasp(shard):
    root = shard("fruit", jobs=["A3"], seeds=[1501], issues={("A3", 1501): "detached"})
    a3 = next(r for r in export.collect([root], partial=True) if r["job"] == "A3")
    assert a3["entered"] == a3["grasped"] == 1
    assert a3["spans"][-1]["invalid_start"] and a3["failed_stage"] == "invalid_start"


def test_incomplete_run_never_publishes_macro(tmp_path, shard):
    root = shard("in_progress", stop=2)
    dest = tmp_path/"report"
    with pytest.raises(SystemExit):
        export.main(["--input", str(root), "--output", str(dest)])
    assert not dest.exists()
    export.main(["--input", str(root), "--output", str(dest), "--partial"])
    report = export._load(dest/"summary.json")
    assert report["statuses"] == {"verified":2, "pending":88}
    assert all(v is None for v in report["macro"].values())
    assert report["totals"]["episodes"] == 2 and report["totals"]["successes"] == 2
    assert "进度稿" in (dest/"tasks.tsv").read_text(encoding="utf-8-sig")
    assert "宏平均" not in (dest/"report.md").read_text()


def test_all_success_does_not_establish_equal_difficulty(shard):
    report = export.summarize(export.collect([shard("all")]), partial=False)
    assert all("天花板" in d["conclusion"] and "未证明" in d["conclusion"] for d in report["levels"])
    assert report["totals"]["targets"] == 120 and report["totals"]["successes"] == 90


def test_duplicate_or_overlapping_shards_rejected_even_in_progress(shard):
    one = shard("one", ["K1"], [1501, 1502])
    other = shard("other", ["K1"], [1502, 1503])
    with pytest.raises(ValueError, match="Duplicate"):
        export.collect([one, other], partial=True)


@pytest.mark.parametrize("damage", ["replay", "process", "missing", "source", "phase", "wrong_mask"])
def test_damaged_evidence_never_counted(tmp_path, shard, damage):
    root = shard("one", ["I3"], [1501])
    audit = export._load(root/"audit.json")
    target = audit["jobs"]["I3"][0]
    folder = root/"I3-1501"
    if damage == "replay":
        target["score"]["stages"]["old_grasp"] = False
    elif damage == "process":
        (root/"logs").mkdir(exist_ok=True)
        dump(root/"logs"/"I3-1501.exit.json", {"returncode":1})
    elif damage == "missing":
        (folder/"result.json").unlink()
    elif damage == "source":
        target["directory"] = str(tmp_path/"other")
    elif damage == "phase":
        np.savez(folder/"states.npz", phase=["pick","pick","carry"], cycle=[0,0,0])
    else:
        obs = export._load(folder/"observations.json")
        obs[1]["target"] = obs[0]["target"]
        dump(folder/"observations.json", obs)
    dump(root/"audit.json", audit)
    with pytest.raises(ValueError, match="I3"):
        export.collect([root])
    result = export.summarize(export.collect([root], partial=True), partial=True)
    assert result["statuses"]["verification_failure"] == 1
    assert result["totals"]["episodes"] == 0


@pytest.mark.parametrize("damage", ["missing_flag", "wrong_protocol", "duplicate", "old_seed", "empty_manifest"])
def test_incompatible_audit_rejected(shard, damage):
    root = shard("one", ["K1"], [1501, 1502])
    audit = export._load(root/"audit.json")
    if damage == "missing_flag":
        audit["verified"] = False
    if damage == "wrong_protocol":
        audit["protocol"]["retries"] = 1
    if damage == "duplicate":
        audit["jobs"]["K1"][1] = audit["jobs"]["K1"][0]
    if damage == "old_seed":
        audit["seeds"] = [101, 102]
    if damage == "empty_manifest":
        audit["inputs"] = []
    dump(root/"audit.json", audit)
    with pytest.raises(ValueError):
        export.collect([root], partial=True)


def test_mapped_roots_require_a_matching_original_path(shard):
    root = shard("mirror", ["A1"], [1501])
    alias = Path("/server/shard")
    audit = export._load(root/"audit.json")
    audit["inputs"] = [str(alias)]
    item = audit["jobs"]["A1"][0]
    for field in ("directory", "log"):
        item[field] = str(alias/Path(item[field]).relative_to(root))
    dump(root/"audit.json", audit)
    rows = export.collect([root], [(alias,root)], partial=True)
    assert sum(r["status"] == "verified" for r in rows) == 1


def test_worker_errors_not_counted_as_completed_failures(shard):
    root = shard("error", ["K1"], [1501, 1502])
    audit = export._load(root/"audit.json")
    audit.update(verified=False, errors=["K1-1502: simulator unavailable"])
    audit["jobs"]["K1"][1].update(verified=False, status="infrastructure_failure",
                                    error="simulator unavailable")
    dump(root/"audit.json", audit)
    report = export.summarize(export.collect([root], partial=True), partial=True)
    assert report["totals"]["episodes"] == report["totals"]["successes"] == 1
    assert report["statuses"]["infrastructure_failure"] == 1
