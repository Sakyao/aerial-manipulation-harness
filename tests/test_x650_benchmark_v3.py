"""Synthetic tests for protocol separation. No physics or model weights are required."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from ambench_harness.x650 import benchmark_v3 as v3, lamp_v3, side_plan, side_trial
from scripts import x650_benchmark as batch, x650_doctor as doctor, x650_video_release as film
from scripts import x650_v3_report as report


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False))


@pytest.mark.parametrize("job", batch.JOBS)
def test_standalone_v3(job, tmp_path):
    entry = Path(__file__).resolve().parents[1]/"scripts/experts/x650"/(job+".sh")
    data = subprocess.check_output(["bash", entry, "--edition", "v3", "--kit-root", "cache", "--arc-solver",
                                    "solver", "--output", "fresh", "--dry-run"], cwd=tmp_path,
                                   env=dict(os.environ, ISAACLAB_PYTHON=sys.executable))
    info = json.loads(data)
    assert info["command"][1:9] == ["-m", "ambench_harness.x650.benchmark_v3", "geometry", "run",
                                    "--jobs", job, "--seed", "1101"]
    assert info["seed"] not in v3.SEEDS and info["retries"] == 0 and not (tmp_path/"fresh").exists()


@pytest.mark.parametrize("method", v3.VERSIONS)
@pytest.mark.parametrize("job", batch.JOBS)
def test_proposals_follow_the_same_workstation(job, method, tmp_path):
    old = batch.PROTOCOL, batch.LAMPS, side_trial.make_case, side_plan.JOBS
    with v3.audit_context(method) as api:
        assert api.PROTOCOL["retries"] == 0 and api.PROTOCOL["version"] == v3.VERSIONS[method]
        assert api.PROTOCOL["require_exit"]
        cmd = api._command(dict(kit_root="cache", arc_solver="build", video="all"), tmp_path, job, 1101)
        assert cmd[3:8] == ["ambench_harness.x650.benchmark_v3", "_worker", method, "--job", job]
        assert ("--station-jitter" in cmd) == job.startswith("I")
        assert ("--active-view" in cmd) == (job in ("K1", "A1"))
        with v3.scene(job, method):
            if not api.top_entry(job):
                case = side_trial.make_case(job, 1101)
                assert len(side_plan.targets(case)) == report.export.TARGETS[job]
                if job in v3.SHELVES:
                    assert case["target"] == "/World/meat_can" and case["destination"] == [2.325, -.78, .932]
                if job.startswith("I"):
                    assert case["version"] == lamp_v3.VERSION
        with pytest.raises(ValueError):
            with v3.audit_context(method):
                pass
    assert (batch.PROTOCOL, batch.LAMPS, side_trial.make_case, side_plan.JOBS) == old


@pytest.mark.parametrize("job", v3.LAMPS)
@pytest.mark.parametrize("method", v3.VERSIONS)
def test_worker_and_replay_use_the_same_lamp_scene(job, method, tmp_path, monkeypatch):
    pytest.importorskip("pxr.Usd")
    def run(*args, **kwargs):
        return dict(success=False)

    def main():
        case = dict(side_trial.make_case(job, 1101), station_jitter=True)
        _, scene = v3._adapter(job).compose(case, tmp_path)
        write(tmp_path/"case.json", dict(case, platform="x650_tilt"))
        write(tmp_path/"scene.json", scene)
        data = side_trial.run(None, None, case, None, tmp_path, True)
        write(tmp_path/"result.json", data)
        return data

    def replay(out, requested, seed, video):
        assert side_trial.make_case(requested, seed)["version"] == "lamp-v3"
        return dict(verified=True)

    monkeypatch.setattr(side_trial, "run", run)
    monkeypatch.setattr(side_trial, "main", main)
    monkeypatch.setattr(batch, "_replay", replay)
    result = v3._worker(method, ["--job", job, "--seed", "1101"])
    assert result["edition"] == v3.VERSIONS[method]
    assert ("proposal_method" in result) == (method == "mask")
    with v3.audit_context(method):
        assert batch._replay(tmp_path, job, 1101, True)["edition_evidence"] == result["edition_evidence"]
        layer = tmp_path/f"lamp-v3-{job}-1101.usda"
        layer.write_bytes(layer.read_bytes()+b"\n")
        with pytest.raises(ValueError, match="digest"):
            batch._replay(tmp_path, job, 1101, True)
    assert "I1" not in side_plan.JOBS


def test_no_exit_receipt_does_not_resubmit_a_finished_flight(tmp_path):
    with v3.audit_context("geometry"):
        plan = dict(video="all")
        out = tmp_path/"I1-1101"
        out.mkdir()
        assert batch._inspect(tmp_path, plan, "I1", 1101)["status"] == "infrastructure_failure"
        write(out/"result.json", {"success":False})
        row = batch._trial(tmp_path, plan, "I1", 1101, None, True, before_launch=lambda:pytest.fail())
        assert row["status"] == "verification_failure" and not row["verified"]


@pytest.mark.parametrize("passed", [True, False])
def test_i1_uses_tray_not_insert(tmp_path, passed):
    folder = tmp_path/"I1-1201"
    folder.mkdir()
    case = lamp_v3.make_case("I1",1201)
    raw = dict(job="I1", seed=1201, success=passed, outcome="lamp_delivered" if passed else "missed_tray")
    score = dict(raw, stages=dict(new_grasp=True, tray=passed, new_release=passed or None, new_retreat=passed or None))
    write(folder/"case.json", case)
    write(folder/"result.json",raw)
    write(folder/"observations.json", [dict(target="/World/new_lamp", tick=0)])
    np.savez(folder/"states.npz", phase=["pick","pick","carry"], cycle=[0,0,0])
    with film._protocol("v3"):
        assert report.export.SEEDS == v3.SEEDS
        row = report.export._episode(folder, dict(raw, score=score, video_requested=False, video="not_recorded"))
        assert row["entered"] == row["grasped"] == row["targets"] == 1
        assert row["failed_stage"] == ("" if passed else "tray")
        assert ("tray", passed) in row["stages"] and "insert" not in dict(row["stages"])
        names = film._evidence(folder, "I1",1201, "v3")
        assert "lamp-v3-I1-1201.usda" in names and "states.npz" in names and "flight.csv" not in names
        assert "1201 至 1210" in film._readme([], "v3")
    assert batch.top_entry("I1") and "tray" not in report.export.STAGES


def test_asset_preflight():
    for j in v3.SHELVES:
        assert set(doctor._assets(j, "v3")) == set(doctor._assets("K1", "v3"))
        assert set(doctor._assets(j, "v3")) != set(doctor._assets(j, "v2"))
    for j in v3.LAMPS:
        assert not list(doctor._assets(j, "v3"))
