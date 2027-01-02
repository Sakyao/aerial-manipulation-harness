"""No Isaac. Check the actual launch and audit bindings of every task."""
import json

import pytest

from ambench_harness.x650 import benchmark, cloud_execution, cloud_grasp, grasp_safety
from ambench_harness.x650 import handoff, l1, side_plan, side_policy, side_trial
from scripts import x650_benchmark as batch, x650_report
from scripts.diagnostics import x650_continuity, x650_video_release


@pytest.mark.parametrize("job", batch.JOBS)
@pytest.mark.parametrize("method", benchmark.VERSIONS)
def test_real_worker_uses_same_observation_and_rule(job, method, monkeypatch, tmp_path):
    original = batch.PROTOCOL, cloud_execution.side, side_policy.cycle
    selector = benchmark.SELECTORS[method]
    top = job in ("K1", "A1")
    module = l1 if top else side_trial
    with benchmark.audit_context(method) as api:
        args = api._command(dict(kit_root="cache", arc_solver="solver", video="all"), tmp_path, job, 1301)
        desc = api.PROTOCOL
        assert x650_continuity._protocol(desc) == (desc["version"], method)
        assert x650_continuity._top(job) == top
        assert desc["observation_policy"] == cloud_grasp.POLICIES[selector]
        assert desc["retries"] == 0 and desc["safety_rule"] == grasp_safety.RULE
        assert args[3:8] == [benchmark.MODULE, "_worker", method, "--job", job]
        assert args[args.index("--observation-policy" if top else "--selector")+1] == selector
        assert ("--no-active-view" in args) == top and "--active-view" not in args
        with pytest.raises(ValueError):
            x650_continuity._protocol(dict(desc, selector="adaptive"))
        with pytest.raises(ValueError):
            x650_continuity._protocol(dict(desc, safety_rule="nominal"))
        with benchmark.scene(job, method):
            assert cloud_execution.side is original[1]
            if not top:
                case = side_trial.make_case(job, 1301)
                actors = x650_continuity._actors(case)
                assert sum(role == "target" for role in actors.values()) == {"I3": 2, "A3": 3}.get(job, 1)
    assert original == (batch.PROTOCOL, cloud_execution.side, side_policy.cycle)

    def main():
        assert cloud_execution.side is original[1]
        case = dict(job=job, seed=1301)
        if top:
            return module.run(None, None, case, None, tmp_path, True, observation_policy=selector, active_view=False)
        return module.run(None, None, case, None, tmp_path, True, selector, True)

    monkeypatch.setattr(benchmark.assets, "_assets", lambda: None)
    monkeypatch.setattr(benchmark, "evidence", lambda *a, **kw: {"job": job})
    monkeypatch.setattr(module, "main", main)
    monkeypatch.setattr(module, "run", lambda *a, **kw: dict(perception=cloud_execution.PERCEPTION))
    raw = benchmark._worker(method, args[6:])
    assert raw["edition"] == benchmark.VERSIONS[method] and raw["proposal_method"] == desc["proposal_method"]
    assert raw["safety_rule"] == grasp_safety.RULE
    wrong = "geometry" if method == "mask" else "mask"
    with pytest.raises(ValueError, match="one measured"):
        benchmark._worker(wrong, args[6:])
    monkeypatch.setattr(batch, "_check_record", lambda *a: dict(verified=True))
    with benchmark.audit_context(method) as api:
        (tmp_path/"result.json").write_text(json.dumps(raw))
        row = api._replay(tmp_path, job, 1301, True)
        assert row["verified"] and row["proposal_method"] == desc["proposal_method"]
        for field in ("edition", "safety_rule", "proposal_method", "perception", "edition_evidence"):
            (tmp_path/"result.json").write_text(json.dumps(dict(raw, **{field: "archived"})))
            with pytest.raises(ValueError):
                api._replay(tmp_path, job, 1301, True)


def test_report_and_video_use_the_same_current_protocol():
    assert x650_video_release.export.SEEDS == benchmark.SEEDS
    assert x650_report.paired.PRIMARY == benchmark._labels("geometry")["proposal_method"]
    assert x650_report.paired.BASELINE == benchmark._labels("mask")["proposal_method"]
    assert x650_video_release.SUCCESS["I1"] == "lamp_recovered"


def test_archive_keeps_refusals_but_cannot_substitute_a_different_arm(tmp_path):
    data = dict(**benchmark._labels("geometry"), edition_evidence=dict(edition=benchmark.VERSIONS["geometry"]),
                perception=cloud_execution.PERCEPTION, job="A3", seed=1301, success=False,
                engine="isaac_lab_physx", controller="arc_nmpc", nmpc=dict(interface="native"),
                fast_control=True, retries=0, outcome="no_grasp")
    file = tmp_path/"result.json"
    file.write_text(json.dumps(data))
    assert not x650_video_release._main_result(tmp_path, "A3", 1301)["success"]
    for wrong in (dict(handoff={}), dict(proposal_method=benchmark._labels("mask")["proposal_method"]),
                  dict(safety_rule="legacy")):
        file.write_text(json.dumps(dict(data, **wrong)))
        with pytest.raises(ValueError):
            x650_video_release._main_result(tmp_path, "A3", 1301)


@pytest.mark.parametrize("job,target", [("A3", 2), ("A3", 3), ("I3", 2)])
@pytest.mark.parametrize("strategy", ["repeat", "mask"])
def test_switch_only_one_exposure_without_dispatch_by_category(job, target, strategy, monkeypatch):
    calls = []
    def cycle(model, case, report, i, selector, move, observe):
        name = side_plan.targets(case)[i]
        observe(i, name, False)
        calls.append(selector)

    def run(method, argv):
        case = dict(job=job, targets=list("abc"), target="a")
        assert method == "geometry" and handoff.PROTOCOL in side_plan.VERSION
        for i in range(len(side_plan.targets(case))):
            side_policy.cycle(None, case, {}, i, "stable", None, lambda *a: ({}, {"tick": 10+i}))

    monkeypatch.setattr(side_policy, "cycle", cycle)
    monkeypatch.setattr(benchmark, "_worker", run)
    handoff.main(["_worker", str(target), strategy, "--job", job, "--selector", "stable"])
    expected = ["stable"]*(3 if job == "A3" else 2)
    if strategy == "mask":
        expected[target-1] = "midpoint"
    assert calls == expected and side_policy.cycle is cycle
    assert handoff.study.BASE == side_plan.VERSION
