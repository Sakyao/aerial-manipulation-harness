"""Batch orchestration boundaries. No Kit, Isaac or native solve is started."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from scripts import x650_benchmark as batch


def _read(path):
    return json.loads(path.read_text())


def _arg(cmd, name):
    return cmd[cmd.index(name) + 1]


def _args(root, jobs=("K1",), seeds=(302, 301)):
    return ["run", "--physics-device", "cpu", "--jobs", *jobs, "--seed", *map(str, seeds), "--kit-root", str(root.parent / "kit"),
            "--arc-solver", str(root.parent / "build"), "--output", str(root)]


@pytest.fixture
def worker(monkeypatch):
    state = SimpleNamespace(commands=[], failures={}, checks=[])

    def launch(cmd, *, stdout, stderr, pass_fds):
        assert stderr == subprocess.STDOUT and len(pass_fds) == 1
        state.commands.append(cmd)
        out = Path(_arg(cmd, "--output"))
        failure = state.failures.get(out.name)
        if failure == "spawn":
            raise OSError("child could not start")
        out.mkdir()
        if failure == "crash":
            (out / "failure.txt").write_text("Isaac crashed")
            return subprocess.CompletedProcess(cmd, 1)
        job, seed = out.name.split("-")
        # A measured refusal has no gripper motion.
        refused = job == "K1"
        video = "--video" in cmd and not refused
        raw = dict(job=job, seed=int(seed), controller="arc_nmpc", fast_control=True, retries=0,
                   nmpc=dict(interface="native"), video="verified" if video else "not_recorded")
        raw.update(**batch.benchmark._labels("geometry"), perception=batch.benchmark.cloud_execution.PERCEPTION,
                   edition_evidence={"job":job})
        (out / "result.json").write_text(json.dumps(raw))
        return subprocess.CompletedProcess(cmd, 0)

    def check(out, video):
        state.checks.append((out.name, video))
        data = _read(out / "result.json")
        job = data["job"]
        if batch.top_entry(job):
            assert video  # Decode recorded videos even if not required by the manifest.
            return dict(data, observation_policy=batch.PROTOCOL["observation_policy"], finger_slew_from="reference",
                        compensation_limit_n=6., carry_offset_m=0., settle_checked=True,
                        solver_interface="native", viewpoint_mode="single",
                        outcome="no_grasp" if job == "K1" else "delivery_success", success=job != "K1",
                        stages=dict(grasp=job != "K1"), audit_passed=False if job == "I1" else None,
                        viewpoint_tick=None)
        return dict(data, selector="stable", station_jitter=job in batch.LAMPS, replayed_reference=True,
                    score=dict(outcome="dropped", success=False, cycles=[dict(grasp=True)]))

    monkeypatch.setattr(batch.benchmark, "evidence", lambda out, job, seed, method: {"job":job})
    monkeypatch.setattr(batch.subprocess, "run", launch)
    monkeypatch.setattr(batch.check_l1, "check_episode", check)
    monkeypatch.setattr(batch.check_side, "check", check)
    return state


@pytest.mark.parametrize("flags", [[], ["--video-first"], ["--video-all"]])
def test_nine_jobs_use_separate_fixed_protocol_processes(tmp_path, worker, flags):
    root = tmp_path / "run"
    assert batch.main(_args(root, batch.JOBS) + flags) == 0
    report = _read(root / "audit.json")
    assert report["verified"] and report["checked"] == report["planned"] == 18
    assert len(worker.commands) == len(worker.checks) == 18
    assert len({_arg(c, "--output") for c in worker.commands}) == 18
    for cmd in worker.commands:
        job, seed = _arg(cmd, "--job"), _arg(cmd, "--seed")
        name = f"{job}-{seed}"
        assert Path(_arg(cmd, "--output")) == root.resolve() / name
        assert Path(_arg(cmd, "--kit-root")) == tmp_path.resolve() / "kit"
        assert json.loads((root / "logs" / f"{name}.log").read_text()) == cmd
        assert {"--arc-native", "--fast-control"} <= set(cmd)
        assert ("--video" in cmd) == ("--video-all" in flags or seed == "302")
        assert ("--station-jitter" in cmd) == (job in batch.LAMPS)
        if batch.top_entry(job):
            assert _arg(cmd, "-m").endswith(".benchmark") and _arg(cmd, "--observation-policy") == "stable"
            assert "--selector" not in cmd
        else:
            assert _arg(cmd, "-m").endswith(".benchmark") and _arg(cmd, "--selector") == "stable"
            assert "--observation-policy" not in cmd
    assert report["jobs"]["K1"][0]["outcome"] == "no_grasp"
    assert report["jobs"]["K1"][0]["video"] == "not_recorded"
    assert report["jobs"]["I1"][0]["station_jitter"] is True
    assert report["jobs"]["A3"][0]["score"]["cycles"] == [dict(grasp=True)]
    assert not report["jobs"]["A3"][0]["success"]


def test_infrastructure_failure_does_not_stop_or_repeat_trials(tmp_path, worker):
    root = tmp_path / "run"
    args = _args(root, ["K1", "I3"])
    worker.failures.update({"K1-301": "crash", "I3-302": "spawn"})
    assert batch.main(args) == 1
    audit = _read(root / "audit.json")
    assert not audit["verified"] and len(audit["errors"]) == 2 and len(worker.commands) == 4
    assert audit["jobs"]["I3"][1]["verified"] is True
    assert batch.main(["verify", "--input", str(root)]) == 1
    assert len(worker.commands) == 4
    worker.failures.clear()
    assert batch.main(args + ["--resume"]) == 0
    assert [Path(_arg(c, "--output")).name for c in worker.commands[4:]] == ["K1-301", "I3-302"]
    assert len(list((root / "infrastructure").glob("*/*/failure.json"))) == 2
    assert next((root / "infrastructure").rglob("failure.txt")).read_text() == "Isaac crashed"
    assert batch.main(args + ["--resume"]) == 0
    assert len(worker.commands) == 6


@pytest.mark.parametrize("key,value", [("fast_control", False), ("nmpc", {"interface": "python"}),
                                      ("seed", 123), ("video", "verified"), ("retries", 1)])
def test_resume_rechecks_without_replacing_completed_evidence(tmp_path, worker, key, value):
    root = tmp_path / "run"
    args = _args(root) + ["--video-all"]
    assert batch.main(args) == 0
    path = root / "K1-301" / "result.json"
    modified = json.dumps({**_read(path), key: value})
    path.write_text(modified)
    assert batch.main(args + ["--resume"]) == 1
    assert batch.main(["verify", "--input", str(root)]) == 1
    assert len(worker.commands) == 2 and path.read_text() == modified
    assert _read(root / "audit.json")["jobs"]["K1"][1]["status"] == "verification_failure"


def test_immutable_plans_and_video_modes(tmp_path, worker):
    args = _args(tmp_path / "batch")
    assert batch.main(args) == 0
    for more in ([], ["--resume", "--video-all"], ["--resume", "--video-first", "--video-all"]):
        with pytest.raises(SystemExit, match="2"):
            batch.main(args + more)
    for jobs, seeds in ((["K1", "K1"], [1]), (["I2"], [1, 1]), (["A3"], [-1])):
        with pytest.raises(SystemExit, match="2"):
            batch.main(_args(tmp_path / "new", jobs, seeds))
    assert len(worker.commands) == 2 and not (tmp_path / "new").exists()


def test_merge_disjoint_seeds_jobs_and_missing_cells(tmp_path, worker):
    a, b, c = [tmp_path / key for key in "abc"]
    assert batch.main(_args(a, ["A1"], [304, 302])) == 0
    assert batch.main(_args(b, ["A1"], [301])) == 0
    assert batch.main(_args(c, ["I3"], [301, 302, 304])) == 0
    merge = ["verify", "--input", str(a), str(b), "--input", str(c)]
    assert batch.main(merge + ["--output", str(tmp_path / "merged")]) == 0
    report = _read(tmp_path / "merged" / "audit.json")
    assert report["planned"] == 6 and report["seeds"] == [301, 302, 304]
    assert [row["video_requested"] for row in report["jobs"]["A1"]] == [True, False, True]
    assert batch.main(merge + ["--output", str(tmp_path / "missing"), "--seed", "301", "303"]) == 1
    assert len(_read(tmp_path / "missing" / "audit.json")["errors"]) == 2
    with pytest.raises(SystemExit, match="2"):
        batch.main(merge + ["--input", str(a), "--output", str(tmp_path / "dupe")])
    assert not (tmp_path / "dupe").exists() and len(worker.commands) == 6
