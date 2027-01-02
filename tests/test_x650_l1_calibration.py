"""Exercise the batch CLI and recording contract without starting Isaac Lab."""
import json
import sys

import pytest

from scripts.diagnostics import x650_l1_calibration as batch


@pytest.fixture
def run_batch(monkeypatch, tmp_path):
    def run(*flags, first_view=None, second_video=True):
        dest = tmp_path / "batch"
        commands = []
        monkeypatch.setattr(sys, "argv", ["batch", "--output", str(dest), "--seed", "202", "201",
                                         "--arc-solver", str(tmp_path / "solver"), "--arc-native", *flags])
        monkeypatch.setattr(batch.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))

        def check(folder, *, seeds, video):
            assert seeds == [202, 201] and video
            cmd = commands[-1]
            policy = cmd[cmd.index("--observation-policy")+1]
            common = dict(job=folder.name, finger_slew_from="reference", compensation_limit_n=6.,
                          controller="arc_nmpc", solver_interface="native", surface_profile="flat",
                          observation_policy=policy+"_depth", viewpoint_mode="on_rejection",
                          fast_control="--fast-control" in cmd)
            # Verifier lists folders in sorted order. The first requested seed is 202.
            return dict(verified=True, errors=[], episodes=[
                dict(**common, seed=201, outcome="delivery_success", stages={"grasp": True},
                     success=True, viewpoint_tick=None,
                     video="verified" if "--video" in commands[-1] and second_video else "not_recorded"),
                dict(**common, seed=202, outcome="no_grasp", stages={"grasp": False},
                     success=False, viewpoint_tick=first_view, video="not_recorded")])

        monkeypatch.setattr(batch, "check", check)
        batch.main()
        return commands, json.loads((dest / "summary.json").read_text())
    return run


@pytest.mark.parametrize("flags, expected", [((), "--video-first"), (("--video-first",), "--video-first"),
                                             (("--video-all",), "--video")])
def test_video_mode_passed_to_every_job(run_batch, flags, expected):
    commands, summary = run_batch(*flags)
    assert [c[c.index("--job")+1] for c in commands] == ["K1", "I1", "A1"]
    for cmd in commands:
        assert [x for x in cmd if x.startswith("--video")] == [expected]
        assert {"--arc-native", "--arc-solver", "--active-view", "--slew-reference"} <= set(cmd)
        assert "--fast-control" not in cmd and cmd[cmd.index("--observation-policy")+1] == "surface"
    assert summary["complete"] and all(r["trials"] == 2 and r["delivery"] == 1 for r in summary["results"])


def test_conflicting_video_flags_fail_before_start(run_batch, tmp_path):
    with pytest.raises(SystemExit, match="2"):
        run_batch("--video-all", "--video-first")
    assert not (tmp_path / "batch").exists()


def test_requested_motion_must_be_recorded(run_batch):
    with pytest.raises(ValueError, match="K1-201: missing requested video"):
        run_batch("--video-all", second_video=False)


def test_failed_second_view_still_requires_approach_video(run_batch):
    with pytest.raises(ValueError, match="K1-202: missing requested video"):
        run_batch(first_view=630)


def test_fast_and_feedback_are_explicit_independent_options(run_batch):
    commands, summary = run_batch("--fast-control", "--observation-policy", "feedback")
    for cmd in commands:
        assert "--fast-control" in cmd and cmd[cmd.index("--observation-policy")+1] == "feedback"
    assert all(item["fast_control"] and item["observation_policy"] == "feedback_depth"
               for item in summary["results"])
