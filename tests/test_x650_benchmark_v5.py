"""No Isaac. Check the actual launch and audit bindings of every v5 task."""
import json

import pytest

from ambench_harness.x650 import benchmark_v5 as v5, cloud_execution, cloud_grasp, grasp_safety
from ambench_harness.x650 import handoff_v4, handoff_v5, l1, side_plan, side_policy, side_trial, side_vision
from scripts import x650_benchmark as batch, x650_continuity, x650_video_release, x650_v5_report


@pytest.mark.parametrize("job", batch.JOBS)
@pytest.mark.parametrize("method", v5.VERSIONS)
def test_real_worker_uses_same_observation_and_rule(job, method, monkeypatch, tmp_path):
    original = batch.PROTOCOL, side_vision.evaluate, side_policy.cycle
    selector = v5.SELECTORS[method]
    top = job in ("K1", "A1")
    module = l1 if top else side_trial
    with v5.audit_context(method) as api:
        args = api._command(dict(kit_root="cache", arc_solver="solver", video="all"), tmp_path, job, 1301)
        desc = api.PROTOCOL
        assert x650_continuity._protocol(desc) == ("v5", method)
        assert x650_continuity._top(job, "v5") == top
        assert desc["observation_policy"] == cloud_grasp.POLICIES[selector]
        assert desc["retries"] == 0 and desc["safety_rule"] == grasp_safety.RULE
        assert args[3:8] == [v5.MODULE, "_worker", method, "--job", job]
        assert args[args.index("--observation-policy" if top else "--selector")+1] == selector
        assert ("--no-active-view" in args) == top and "--active-view" not in args
        with pytest.raises(ValueError):
            x650_continuity._protocol(dict(desc, selector="adaptive"))
        with pytest.raises(ValueError):
            x650_continuity._protocol(dict(desc, safety_rule="nominal"))
        with v5.scene(job, method):
            assert side_vision.evaluate is original[1]
            if not top:
                case = side_trial.make_case(job, 1301)
                actors = x650_continuity._actors(case, "v5")
                assert sum(role == "target" for role in actors.values()) == {"I3": 2, "A3": 3}.get(job, 1)
    assert original == (batch.PROTOCOL, side_vision.evaluate, side_policy.cycle)

    def main():
        assert side_vision.evaluate is original[1]
        case = dict(job=job, seed=1301)
        if top:
            return module.run(None, None, case, None, tmp_path, True, observation_policy=selector, active_view=False)
        return module.run(None, None, case, None, tmp_path, True, selector, True)

    monkeypatch.setattr(v5.assets, "_assets", lambda: None)
    monkeypatch.setattr(v5, "_evidence", lambda *a, **kw: {"job": job})
    monkeypatch.setattr(module, "main", main)
    monkeypatch.setattr(module, "run", lambda *a, **kw: dict(perception=cloud_execution.PERCEPTION))
    raw = v5._worker(method, args[6:])
    assert raw["edition"] == v5.VERSIONS[method] and raw["proposal_method"] == desc["proposal_method"]
    assert raw["safety_rule"] == grasp_safety.RULE
    wrong = "geometry" if method == "mask" else "mask"
    with pytest.raises(ValueError, match="one measured"):
        v5._worker(wrong, args[6:])
    monkeypatch.setattr(batch, "_replay", lambda *a: dict(verified=True))
    with v5.audit_context(method) as api:
        (tmp_path/"result.json").write_text(json.dumps(raw))
        row = api._replay(tmp_path, job, 1301, True)
        assert row["verified"] and row["proposal_method"] == desc["proposal_method"]
        for field in ("edition", "safety_rule", "proposal_method", "perception", "edition_evidence"):
            (tmp_path/"result.json").write_text(json.dumps(dict(raw, **{field: "archived"})))
            with pytest.raises(ValueError):
                api._replay(tmp_path, job, 1301, True)


def test_native_paths_for_report_and_video_restore_archive_versions():
    prior = batch.PROTOCOL, x650_v5_report.shared.reports.paired.PRIMARY
    with x650_video_release._protocol("v5"):
        assert batch.PROTOCOL["observation_policy"] == cloud_grasp.POLICIES["cloud"]
        assert not batch.top_entry("I1")
        assert tuple(x650_video_release.export.SEEDS) == v5.SEEDS
    with x650_v5_report.labels():
        paired = x650_v5_report.shared.reports.paired
        assert (paired.PRIMARY, paired.BASELINE) == tuple(cloud_grasp.POLICIES.values())
    assert prior == (batch.PROTOCOL, x650_v5_report.shared.reports.paired.PRIMARY)


def test_archive_keeps_refusals_but_cannot_substitute_a_different_arm(tmp_path):
    data = dict(**v5._labels("geometry"), edition_evidence=dict(edition=v5.VERSIONS["geometry"]),
                perception=cloud_execution.PERCEPTION, job="A3", seed=1301, success=False,
                engine="isaac_lab_physx", controller="arc_nmpc", nmpc=dict(interface="native"),
                fast_control=True, retries=0, outcome="no_grasp")
    file = tmp_path/"result.json"
    file.write_text(json.dumps(data))
    assert not x650_video_release._main_result(tmp_path, "A3", 1301, "v5")["success"]
    for wrong in (dict(handoff={}), dict(proposal_method=v5._labels("mask")["proposal_method"]),
                  dict(safety_rule="legacy")):
        file.write_text(json.dumps(dict(data, **wrong)))
        with pytest.raises(ValueError):
            x650_video_release._main_result(tmp_path, "A3", 1301, "v5")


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
        assert method == "geometry" and handoff_v5.PROTOCOL in side_plan.VERSION
        for i in range(len(side_plan.targets(case))):
            side_policy.cycle(None, case, {}, i, "cloud", None, lambda *a: ({}, {"tick": 10+i}))

    monkeypatch.setattr(side_policy, "cycle", cycle)
    monkeypatch.setattr(v5, "_worker", run)
    handoff_v5.main(["_worker", str(target), strategy, "--job", job, "--selector", "cloud"])
    expected = ["cloud"]*(3 if job == "A3" else 2)
    if strategy == "mask":
        expected[target-1] = "midpoint"
    assert calls == expected and side_policy.cycle is cycle
    assert handoff_v4.study.BASE == side_plan.VERSION
