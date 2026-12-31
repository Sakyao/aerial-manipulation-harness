from copy import deepcopy

import pytest

from ambench_harness.x650.calibration import compare_rates, inspect_design
from ambench_harness.x650.observation import POLICY
from scripts import verify_x650_calibration as qa


def test_real_design_detects_fixed_pin_and_counts_cycles():
    d = inspect_design(range(201, 211))
    assert d["planned_episodes_per_method"] == 90
    assert d["planned_grasps_per_method"] == 120
    assert d["jobs"]["I2"]["approach_offsets"] == 1
    assert d["jobs"]["I2"]["target_poses"] == {"pin": 1, "plate": 10}
    assert d["jobs"]["I3"]["targets_per_episode"] == 2
    assert d["jobs"]["A3"]["targets_per_episode"] == 3
    assert all(d["paired_geometry_and_first_approach"].values())
    assert d["k3_initial_open_mm"] == {0: 4, 60: 3, 120: 3}


def test_three_successes_cannot_establish_equivalence():
    runs = {("geometry", j): {i: True for i in range(3)} for j in ("K1", "I1", "A1")}
    report = compare_rates(runs, methods=["geometry", "ggcnn"], seeds=range(3), margin=.1)
    assert not report["statistical_screen_passed"]
    assert len(report["missing"]) == 15
    assert len(report["contrasts"]) == 30
    assert report["contrasts"][0]["status"] == "inconclusive"
    assert report["contrasts"][0]["interval"][0] < -.8
    assert len(report["floor_or_ceiling"]) == 3


@pytest.mark.parametrize("rows", [{1: True}, {1: True, 2: None}, {1: True, 2: 0}])
def test_partial_or_invalid_denominator_rejected(rows):
    with pytest.raises(ValueError, match="Boolean"):
        compare_rates({("geometry", "I3"): rows}, methods=["geometry"], seeds=[1, 2])


def test_no_tolerance_or_saturation_never_passes():
    seeds = range(3000)
    methods = ["a", "b"]
    runs = {(m, z + str(level)): {s: s < k for s in seeds}
            for m in methods for z in "KAI" for level, k in enumerate((2400, 1500, 600), 1)}
    assert not compare_rates(runs, methods=methods, seeds=seeds)["statistical_screen_passed"]
    assert compare_rates(runs, methods=methods, seeds=seeds, margin=.1)["statistical_screen_passed"]
    runs["a", "A2"] = {s: True for s in seeds}
    report = compare_rates(runs, methods=methods, seeds=seeds, margin=.1)
    assert not report["statistical_screen_passed"]
    assert {"outside_margin", "reversed"} <= {c["status"] for c in report["contrasts"]}


def test_repeats_are_not_extra_trials_and_cannot_be_same_path():
    first = dict(config={"controller": "same"}, episodes=[dict(job="A1", seed=1, folder="a",
                 files={"case.json": "original", "grasp.json": "x"}, viewpoint_tick=None, surface_profile="curved",
                 scene_hash="scene", timing_hash="a", mass_kg=.1,
                 success=True, outcome="delivery_success", stages={"grasp": True})])
    peer = deepcopy(first)
    with pytest.raises(ValueError, match="twice"):
        qa.compare_repeats(first, peer)
    peer["episodes"][0]["folder"] = "b"
    assert qa.compare_repeats(first, peer)[0]["outcomes_match"]
    assert not qa.compare_repeats(first, peer)[0]["distinct_timing_logs"]
    peer["episodes"][0]["timing_hash"] = "b"
    peer["episodes"][0]["files"]["grasp.json"] = "changed"
    check = qa.compare_repeats(first, peer)[0]
    assert check["distinct_timing_logs"] and not check["decisions_match"]
    peer["episodes"][0]["stages"]["grasp"] = False
    assert not qa.compare_repeats(first, peer)[0]["outcomes_match"]
    peer["episodes"][0]["files"]["case.json"] = "changed"
    with pytest.raises(ValueError, match="different starting"):
        qa.compare_repeats(first, peer)
    peer["config"]["controller"] = "other"
    with pytest.raises(ValueError, match="different settings"):
        qa.compare_repeats(first, peer)


def test_same_settings_required_across_jobs(monkeypatch, tmp_path):
    def fake_check(dest, **kwargs):
        return dict(verified=True, episodes=[dict(job=dest.name, seed=1, settle_checked=True,
                    controller="linear", solver_interface="linear", observation_policy=POLICY,
                    compensation_limit_n=2 if dest.name == "A1" else 6, finger_slew_from="reference",
                    viewpoint_mode="single", audit_passed=None, success=False, outcome="no_grasp")])
    monkeypatch.setattr(qa.check_l1, "check", fake_check)
    monkeypatch.setattr(qa, "_read", lambda p: dict(platform="x650_tilt", engine="isaac_lab_physx", device="cpu", scene="test",
                        complete=True, object_mass_kg=.25,
                        method="geometry", retries=0, hz=120, perception="mask", wrist_intrinsic=[],
                        outcome="no_grasp"))
    with pytest.raises(ValueError, match="configuration mismatch"):
        qa.verify_batch(tmp_path, [1])


def test_incomplete_top_level_batch_rejected(tmp_path):
    (tmp_path/"summary.json").write_text('{"complete": false}')
    with pytest.raises(ValueError, match="interrupted batch"):
        qa.verify_batch(tmp_path, [1])


@pytest.mark.parametrize("policy, retries", [("legacy", 0), (POLICY, 1)])
def test_excludes_old_or_retried_episodes(policy, retries):
    with pytest.raises(ValueError, match="first-attempt"):
        qa.settings(dict(observation_policy=policy, settle_checked=True), dict(retries=retries))
