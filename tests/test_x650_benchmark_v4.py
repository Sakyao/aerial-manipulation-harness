"""Protocol integration checks independent of Isaac. No simulated outcomes."""
import json

import pytest

from ambench_harness.x650 import benchmark_v3 as archived, benchmark_v4 as v4, side_trial
from scripts import x650_benchmark as batch, x650_continuity as clock, x650_demo as demo
from scripts import x650_video_release as film, x650_v4_report as report


@pytest.mark.parametrize("job", batch.JOBS)
def test_demo_and_plan_agree(job, tmp_path, capsys):
    demo.main([job, "--edition", "v4", "--dry-run", "--kit-root", "cache", "--output", str(tmp_path/"new"),
               "--arc-solver", "build"])
    dry = json.loads(capsys.readouterr().out)
    assert dry["command"][1:9] == ["-m", v4.MODULE, "geometry", "run", "--jobs", job, "--seed", "1101"]
    assert dry["seed"] not in v4.SEEDS and dry["retries"] == 0
    prior = batch.PROTOCOL, archived._adapter, archived._evidence, side_trial.make_case
    for method, version in v4.VERSIONS.items():
        with v4.audit_context(method) as api:
            protocol = api.PROTOCOL
            assert protocol["version"] == version and protocol["retries"] == 0 and protocol["require_exit"]
            assert clock._protocol(protocol) == ("v4", method)
            with pytest.raises(ValueError):
                clock._protocol(dict(protocol, kitchen="meat_can_mid_counter_v3"))
            cmd = api._command(dict(kit_root="cache", arc_solver="build", video="all"), tmp_path, job, 1101)
            assert cmd[3:8] == [v4.MODULE, "_worker", method, "--job", job]
            assert ("--station-jitter" in cmd) == job.startswith("I")
            assert api.top_entry(job) == clock._top(job, "v4")
            with v4.scene(job, method):
                if not api.top_entry(job):
                    case = side_trial.make_case(job, 1101)
                    if job in v4.LAMPS:
                        assert "new_lamp" in clock._actors(case, "v4")
                        assert case["version"] == "lamp-v4"
                    if job in v4.SHELVES:
                        assert "meat_can" in clock._actors(case, "v4")
                        assert case["version"] == "shelf-meat-v4"
        assert (batch.PROTOCOL, archived._adapter, archived._evidence, side_trial.make_case) == prior
    with archived.audit_context("geometry") as api:
        assert api.PROTOCOL["version"] == "x650-nine-v3"


@pytest.mark.parametrize("method", v4.VERSIONS)
def test_worker_then_edition_audit(method, tmp_path, monkeypatch):
    pytest.importorskip("pxr.Usd")

    def main():
        case = dict(side_trial.make_case("I3", 1101), station_jitter=True)
        _, scene = v4._adapter("I3").compose(case, tmp_path)
        (tmp_path/"case.json").write_text(json.dumps(dict(case, platform="x650_tilt")))
        (tmp_path/"scene.json").write_text(json.dumps(scene))
        data = side_trial.run(None, None, case, None, tmp_path, True)
        (tmp_path/"result.json").write_text(json.dumps(data))
        return data

    monkeypatch.setattr(side_trial, "run", lambda *args, **kw: dict(success=False))
    monkeypatch.setattr(side_trial, "main", main)
    monkeypatch.setattr(batch, "_replay", lambda *args: dict(verified=True))
    result = v4._worker(method, ["--job", "I3", "--seed", "1101"])
    assert result["edition"] == v4.VERSIONS[method]
    assert ("proposal_method" in result) == (method == "mask")
    with archived.audit_context(method), pytest.raises(ValueError):
        batch._replay(tmp_path, "I3", 1101, True)
    with v4.audit_context(method):
        assert batch._replay(tmp_path, "I3", 1101, True)["edition_evidence"] == result["edition_evidence"]
        layer = tmp_path/"lamp-v4-I3-1101.usda"
        layer.write_bytes(layer.read_bytes()+b"\n")
        with pytest.raises(ValueError, match="digest"):
            batch._replay(tmp_path, "I3", 1101, True)


def test_release_cannot_mix_industrial_revisions(tmp_path):
    with film._protocol("v4"):
        assert report.shared.export.SEEDS == v4.SEEDS
        assert "tray" in report.shared.export.STAGES
        assert not batch.top_entry("I1")
        assert "lamp-v4-I1-1201.usda" in film._evidence(tmp_path, "I1", 1201, "v4")
        assert "x650-nine-v4" in film._readme([], "v4")
    assert batch.top_entry("I1")
