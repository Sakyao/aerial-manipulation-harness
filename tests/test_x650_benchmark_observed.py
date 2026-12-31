"""Offline checks only. No worker creates a physics result here."""
from itertools import product
import json

import numpy as np
import pytest

from ambench_harness.x650 import benchmark_observed as observed, benchmark_robust as robust
from ambench_harness.x650 import cloud_strips, entry_bank, expert_view, grasp_safety
from ambench_harness.x650 import l1, side_plan as plan, side_trial
from ambench_harness.x650.model import X650Model
from scripts import x650_benchmark as batch, x650_observed_report, x650_parallel


def test_full_protocol_preserves_selector_judges_and_old_runner(tmp_path, capsys):
    original = l1.start_position, plan.station, plan.access, plan.transfer, batch.PROTOCOL
    with robust.audit_context("geometry") as api:
        previous = dict(api.PROTOCOL)
    with observed.audit_context("geometry") as api:
        assert api.PROTOCOL == dict(previous, version=observed.VERSIONS["geometry"],
                                    overhead_station=expert_view.RULE, wall_station=entry_bank.VERSION,
                                    wall_sha256=observed.BANK_SHA256, wall_mode="continuous_survey")
        assert api.PROTOCOL["proposal_method"] == cloud_strips.POLICY
        assert api.PROTOCOL["safety_rule"] == grasp_safety.RULE and api.PROTOCOL["retries"] == 0
        assert api.PROTOCOL["industry"] == "high-lamp-v6"
        assert (plan.access, plan.transfer) == original[2:4]
        assert l1.start_position is expert_view.overhead_home
        for job in api.JOBS:
            cmd = api._command(dict(kit_root="k", arc_solver="s", video="all"), tmp_path, job, 1501)
            assert cmd[3:6] == [observed.MODULE, "_worker", "geometry"]
            assert cmd.count("stable") == 1 and "--active-view" not in cmd
            assert ("--no-active-view" in cmd) == api.top_entry(job)
    assert original == (l1.start_position, plan.station, plan.access, plan.transfer, batch.PROTOCOL)
    args = ["--edition", "observed", "--gpu", "0", "--kit-roots", str(tmp_path/"kit"),
            "--arc-solver", str(tmp_path), "--output", str(tmp_path/"results"), "--dry-run",
            "--seed", *map(str, observed.SEEDS)]
    assert x650_parallel.main(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["cells"]) == 90 and data["versions"] == observed.VERSIONS
    assert set(map(tuple, data["cells"])) == set(product(["geometry"], batch.JOBS, observed.SEEDS))
    assert not list(tmp_path.iterdir())
    for method in ("mask", "expert"):
        with pytest.raises(SystemExit):
            x650_parallel.main(args+["--methods", method])
    with pytest.raises(SystemExit) as help_exit:
        x650_observed_report.main(["--help"])
    assert help_exit.value.code == 0


def test_exposure_waypoints_keep_continuous_return_and_survey():
    bank = observed.calibration()
    seeds = {s["packet_sha256"]: s["seed"] for s in bank["samples"]}
    model = X650Model("tilt")
    with observed.installed():
        for job, seed in product(entry_bank.WALL_JOBS, observed.SEEDS):
            case = side_trial.make_case(job, seed)
            scene = dict(seed=seed, objects={"/World/"+k:v[:3] for k,v in case["layout"].items()})
            samples = entry_bank.assignments(bank, {(job, seed):plan.targets(case)})[f"{job}-{seed}"]
            previous = plan.start(case, scene)
            for i, sample in enumerate(samples):
                assert seeds[sample["sample_sha256"]] != seed
                goal = plan.station(case, scene, i)
                approach = plan.access(case, scene, i, previous)
                if i:
                    np.testing.assert_array_equal(approach.tcp[0], previous)
                    np.testing.assert_array_equal(approach.tcp[-1], goal)
                    assert set(approach.segments) == {"clear_bin", "next_lane", "next_view"}
                    assert len(approach) <= case["return_budget_s"] * plan.HZ
                else:
                    assert approach is None
                    np.testing.assert_array_equal(previous, goal)
                survey = plan.observation_prefix(case, goal)
                view, _ = entry_bank.position(model, case, scene, i+1, sample)
                np.testing.assert_array_equal(survey.tcp[0], goal)
                np.testing.assert_allclose(survey.tcp[-1], view, atol=1.e-10, rtol=0)
                previous = plan.transfer(case, view, scene["objects"][sample["name"]], i).tcp[-1]


def test_bank_corruption_stops_before_launch(tmp_path, monkeypatch):
    file = tmp_path/"wall.json"
    file.write_bytes(observed.BANK.read_bytes()+b" ")
    monkeypatch.setattr(observed, "BANK", file)
    with pytest.raises(ValueError, match="calibration"):
        with observed.audit_context("geometry"):
            pytest.fail("Invalid bank accepted")
