"""Geometry, protocol and archive checks only. No simulated outcomes."""
import json
from itertools import product

import numpy as np
import pytest

from ambench_harness.x650 import benchmark_framing as framing, benchmark_high as high, benchmark_robust as robust
from ambench_harness.x650 import cloud_execution, cloud_grasp, cloud_strips as strips
from ambench_harness.x650 import grasp_safety as safety, l1, side_policy, side_trial
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.wrist_geometry import calibrated_hand
from scripts import x650_benchmark as batch, x650_framing_report, x650_parallel, x650_robust_report as report
from test_x650_observed_geometry import (test_side_path_no_class_dispatch_and_exactly_one_exposure as side,
                                          test_top_path_uses_real_reference_and_single_view as top,
                                          test_whitelist_and_same_evidence_same_action as whitelist)
from test_x650_side_vision import render


@pytest.fixture(scope="module")
def model():
    return X650Model("tilt")


def patch_points(begin, end, width, depth):
    z, y = np.meshgrid(np.linspace(begin, end, 151), np.linspace(-width/2, width/2, 33))
    return np.c_[np.full(y.size, depth), y.ravel(), z.ravel()]


def test_asymmetric_profile_prefers_long_parallel_band_with_both_edges(model):
    hand = calibrated_hand(model)
    points = np.vstack([patch_points(-.068, -.027, .014, .12),
                        patch_points(-.026, .038, .035, .10)])
    band = strips.parallel_band(points, .0186)
    assert band[0] == pytest.approx(.006, abs=.004)
    assert band[1] == pytest.approx(.10)
    assert strips.prefer_band(points, hand, band, free_yaw=False)
    center, cost = next(strips.proposals(points, hand, 0., band))
    assert center[1] == pytest.approx(0.) and center[2] == band[0] and cost >= 0
    for shift in ([.03, -.01, .09], [-.07, .02, -.17]):
        moved = points + shift
        offset = strips.parallel_band(moved[::-1], .0186)
        candidate, _ = next(strips.proposals(moved, hand, 0., offset))
        np.testing.assert_allclose(candidate, center+shift)


def test_no_bridge_over_unobserved_or_tapered_edges():
    a = patch_points(-.039, -.022, .04, .15)
    b = patch_points(.022, .039, .04, .15)
    assert strips.parallel_band(np.vstack((a, b)), .0186) is None
    taper = patch_points(-.05, .05, .04, .15)
    taper[:, 1] *= 1+10*taper[:, 2]
    assert strips.parallel_band(taper, .0186) is None


def test_refinement_uses_only_available_clearance_and_heading(model):
    hand = calibrated_hand(model)
    for width, expected in ((.042, False), (.058, True)):
        points = patch_points(-.05, .05, width, .2)
        band = strips.parallel_band(points, .0186)
        assert not strips.prefer_band(points, hand, band, free_yaw=False)
        assert bool(strips.prefer_band(points, hand, band, free_yaw=True)) is expected
    headings = np.array(list(strips.headings(np.pi/2, 0.)))
    assert np.max(abs(headings)) <= np.pi/2
    assert len(np.unique(np.round(headings % np.pi, 8))) == 5


def test_single_exposure_path_and_blindness_to_target_labels(model, monkeypatch):
    frame = render(model, "fruit", np.array([.44, -.009, .018]))
    with robust.installed():
        whitelist(frame, model, "stable")
        top(model, "stable")
        side(model, frame, "stable", monkeypatch)


def test_clipped_or_unknown_space_still_refused(model):
    frame = render(model, "fruit", np.array([.44, -.009, .018]))
    with robust.installed():
        for fault in ("incomplete_contour", "unknown_finger_volume"):
            obs = cloud_grasp.Observation.capture(frame)
            if fault == "incomplete_contour":
                obs.mask[0, 0] = True
            else:
                obs.depth[~obs.mask] = 0.
            with pytest.raises(safety.Refusal, match=fault):
                cloud_grasp.propose(model, obs, method="stable")


@pytest.mark.parametrize("job", batch.JOBS)
def test_worker_and_audit_one_selector_on_existing_high_suite(job, tmp_path, monkeypatch):
    original = high.MODULE, high.VERSIONS, batch.PROTOCOL, cloud_grasp.POLICIES, side_policy.SELECTORS
    with high.audit_context("geometry") as api:
        old = dict(api.PROTOCOL)
    with robust.audit_context("geometry") as api:
        cmd = api._command(dict(kit_root="k", arc_solver="s", video="all"), tmp_path, job, 1501)
        assert cmd[3:6] == [robust.MODULE, "_worker", "geometry"]
        assert api.PROTOCOL == dict(old, version=robust.VERSIONS["geometry"], selector="stable",
                                    observation_policy=strips.POLICY, proposal_method=strips.POLICY)
        assert api.PROTOCOL["retries"] == 0 and api.PROTOCOL["safety_rule"] == safety.RULE
        assert api.PROTOCOL["industry"] == "high-lamp-v6"
        assert cmd.count("stable") == 1 and "--active-view" not in cmd
        is_top = api.top_entry(job)
        assert ("--no-active-view" in cmd) == is_top
    assert original == (high.MODULE, high.VERSIONS, batch.PROTOCOL, cloud_grasp.POLICIES, side_policy.SELECTORS)
    worker = l1 if is_top else side_trial

    def main():
        case = dict(job=job, seed=1501)
        kw = dict(observation_policy="stable", active_view=False) if is_top else dict(selector="stable")
        return worker.run(None, None, case, None, tmp_path, True, **kw)

    monkeypatch.setattr(high.common.assets, "_assets", lambda: None)
    monkeypatch.setattr(high, "evidence", lambda *a, **kw: {"job": job})
    monkeypatch.setattr(worker, "main", main)
    monkeypatch.setattr(worker, "run", lambda *a, **kw: dict(perception=cloud_execution.PERCEPTION))
    raw = robust.main(cmd[4:])
    assert raw["edition"] == robust.VERSIONS["geometry"] and raw["proposal_method"] == strips.POLICY
    monkeypatch.setattr(batch, "_replay", lambda *a: dict(verified=True))
    with robust.audit_context("geometry") as api:
        path = tmp_path/"result.json"
        path.write_text(json.dumps(raw))
        assert api._replay(tmp_path, job, 1501, True)["verified"]
        path.write_text(json.dumps(dict(raw, proposal_method=old["proposal_method"])))
        with pytest.raises(ValueError, match="Unexpected policy"):
            api._replay(tmp_path, job, 1501, True)
    assert original == (high.MODULE, high.VERSIONS, batch.PROTOCOL, cloud_grasp.POLICIES, side_policy.SELECTORS)


def test_unique_schedule_report_and_method_isolation(tmp_path, capsys):
    args = ["--edition", "robust", "--gpu", "0", "--kit-roots", str(tmp_path/"kit"),
            "--arc-solver", str(tmp_path), "--output", str(tmp_path/"run"), "--dry-run",
            "--seed", *map(str, robust.SEEDS)]
    assert x650_parallel.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["versions"] == robust.VERSIONS and len(plan["cells"]) == 90
    assert set(map(tuple, plan["cells"])) == set(product(["geometry"], batch.JOBS, high.SEEDS))
    assert not list(tmp_path.iterdir())
    for method in ("mask", "expert"):
        with pytest.raises(SystemExit):
            x650_parallel.main(args+["--methods", method])
    with report.labels() as reports, robust.audit_context("geometry") as api:
        assert reports.paired.PRIMARY == api.PROTOCOL["observation_policy"] == strips.POLICY
        assert reports.export.NAMES["I3"] == "连续拆旧换新"
        assert "回归" in reports.REVISION and "接触带" in reports.paired.LABEL[strips.POLICY]
    with report.high.labels() as reports:
        assert reports.paired.PRIMARY == cloud_grasp.POLICIES["cloud"]


@pytest.mark.parametrize("job", framing.JOBS)
def test_same_optical_bias_without_an_extra_exposure(job, model, tmp_path, monkeypatch):
    initial = l1.start_position
    case = l1.workcell.make_case(1505, job)
    scene = dict(objects={case["target"]: [0., 0., 1.]})
    original = initial(model, case, scene)
    shift = framing.camera_shift(model)
    assert np.linalg.norm(shift) == pytest.approx(model.opening(l1.OPEN)/2)
    assert shift[2] == 0.
    with framing.audit_context("geometry") as api:
        assert api.PROTOCOL["initial_station"] == "optical_half_aperture"
        assert api.PROTOCOL["retries"] == 0 and api.PROTOCOL["viewpoint_mode"] == "single"
        assert api.PROTOCOL["version"] != robust.VERSIONS["geometry"]
        assert api.PROTOCOL["proposal_method"] == strips.POLICY
        np.testing.assert_allclose(l1.start_position(model, case, scene), original+shift)
        cmd = api._command(dict(kit_root="k", arc_solver="a", video="all"), tmp_path, job, 1505)
        assert cmd[3:6] == [framing.MODULE, "_worker", "geometry"]
        assert "--no-active-view" in cmd
    assert l1.start_position is initial and len(batch.JOBS) == 9

    def launch():
        np.testing.assert_allclose(l1.start_position(model, case, scene), original+shift)
        return l1.run(None, model, case, original+shift, tmp_path, True,
                      observation_policy="stable", active_view=False)

    monkeypatch.setattr(high.common.assets, "_assets", lambda: None)
    monkeypatch.setattr(high, "evidence", lambda *a, **kw: {"job": job})
    monkeypatch.setattr(l1, "main", launch)
    monkeypatch.setattr(l1, "run", lambda *a, **kw: dict(perception=cloud_execution.PERCEPTION))
    raw = framing.main(cmd[4:])
    assert raw["edition"] == framing.VERSIONS["geometry"]
    assert l1.start_position is initial
    with pytest.raises(ValueError, match="overhead"):
        framing.main(["_worker", "geometry", "--job", "I3"])


def test_framing_table_never_substitutes_a_trial(tmp_path, model, monkeypatch):
    def mock_read(root, job, seed, edition):
        bias = framing.camera_shift(model) if edition is framing else np.zeros(3)
        case = dict(seed=seed, job=job, base_init_m=list(bias))
        return case, (0, False, False, False, "no_grasp", "incomplete_contour")

    monkeypatch.setattr(x650_framing_report, "read", mock_read)
    output = tmp_path/"pairs.tsv"
    args = ["--primary", "main", "--diagnostic", "diag", "--output", str(output)]
    assert x650_framing_report.main(args) == 0
    assert len(output.read_text().splitlines()) == 21
    with pytest.raises(FileExistsError):
        x650_framing_report.main(args)
    monkeypatch.setattr(x650_framing_report, "read", lambda *a: mock_read(*a[:3], robust))
    with pytest.raises(ValueError, match="Unmatched"):
        list(x650_framing_report.paired("main", "main"))
