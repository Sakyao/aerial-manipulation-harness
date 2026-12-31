"""Independent one-proposal baseline and shared validation, with synthetic wrist frames."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from ambench_harness.x650 import check_l1, l1, mask_baseline as mask, mask_study as study
from ambench_harness.x650 import observation_v4, search, side_plan, side_vision, side_yaw
from ambench_harness.x650.model import X650Model
from scripts import x650_benchmark as batch
from test_x650_lamp_vision import render as lamp_image
from test_x650_search import render as tabletop
from test_x650_side_vision import render as side_image
from test_x650_side_yaw import pair
from test_x650_view_study import _synthetic_plant


MODEL = X650Model("tilt")


def _frame(blocker=False):
    return dict(zip(("depth", "mask", "K", "camera_to_world"),
                    tabletop(MODEL, [-.5, .2, 1.], 0., [0., 0., .4], blocker=blocker)))


def test_top_uses_only_the_frozen_depth_even_if_a_deeper_one_passes(monkeypatch):
    frame = _frame()
    hand = search.calibrated_hand(MODEL)
    assert mask.INSERTION_M == np.ceil((hand.tip_offset[0]+.005)/.005)*.005
    assert search.search(MODEL, **frame, evidence=True)["diagnostics"]["insertion_m"] > mask.INSERTION_M
    monkeypatch.setattr(search, "search", lambda *a, **kw: pytest.fail("unexpected proposal search"))
    profile, choice, refusal = mask.top(MODEL, dict(frame, seed=101, target=[-9, 8, 17]))
    assert not refusal and profile == "flat"
    assert choice["diagnostics"]["insertion_m"] == .025
    assert choice["center"][2] == pytest.approx(1.024-.025+.018, abs=1.e-6)
    assert choice["diagnostics"]["accepted_row"]["evidence"]["state"] == "observed_clear"
    delta = [1.43, .84, -.98]
    frame["camera_to_world"][:3, 3] += delta
    _, shifted, _ = mask.top(MODEL, frame)
    np.testing.assert_allclose(shifted["center"]-choice["center"], delta, atol=1.e-9)


def test_shallower_valid_row_cannot_replace_the_committed_one(monkeypatch):
    def validate(*args, **kwargs):
        args[7]["geometry_search"] = dict(candidates=[
            dict(depth_m=.020, contact_span_m=.04, evidence=dict(state="observed_clear")),
            dict(depth_m=.025, rejected="closing", evidence=dict(state="confirmed_collision"))])
        return .020
    monkeypatch.setattr(mask.geom, "search_insertion", validate)
    _, choice, reason = mask.top(MODEL, _frame())
    assert choice is None and not observation_v4.view_allowed(reason)


@pytest.mark.parametrize("bad", ["collision", "unknown", "no_target_depth"])
def test_failed_evidence_is_a_refusal(bad):
    frame = _frame(bad == "collision")
    if bad == "unknown":
        frame["depth"][~frame["mask"]] = 0.
    if bad == "no_target_depth":
        frame["depth"][frame["mask"]] = 0.
    _, choice, reason = mask.top(MODEL, frame)
    assert choice is None and bad in reason


@pytest.mark.parametrize("shape", ["can", "lamp"])
def test_front_mask_center_passes_through_original_motion_checks(shape):
    center = np.array([.44, -.009, .018])
    frame = side_image(MODEL, shape, center)
    motion = "unseat" if shape == "lamp" else None
    with study.installed():
        grasp = side_vision.evaluate(MODEL, frame, shape=shape, lamp_motion=motion)
        np.testing.assert_allclose(grasp["center"], center+[0., 0., .02 if shape == "can" else 0.], atol=.001)
        assert grasp["diagnostics"]["finger_evidence"]["unknown"] == 0
        frame["depth"][~frame["mask"]] = 0.
        with pytest.raises(ValueError, match="unknown_finger_volume"):
            side_vision.evaluate(MODEL, frame, shape=shape, lamp_motion=motion)


@pytest.mark.parametrize("missing", ["housing", "lens"])
def test_lamp_requires_both_public_shape_cues(missing):
    with pytest.raises(ValueError, match="lamp_"):
        mask.lamp(MODEL, lamp_image(**{missing: False}))


def test_one_heading_per_view_and_old_points_remain_veto_only(monkeypatch):
    original = side_yaw._candidate
    angles = []

    def count(obs, previous, hand, yaw):
        angles.append(yaw)
        return original(obs, previous, hand, yaw)

    monkeypatch.setattr(side_yaw, "_candidate", count)
    with study.installed():
        first, plan, second = pair(30., .038)
        angles.clear()
        with pytest.raises(ValueError, match="side_yaw_needs_view:"):
            side_yaw.evaluate(MODEL, first)
        decision = side_yaw.evaluate(MODEL, second, previous=first)
        assert angles == pytest.approx([0., plan["yaw"]])
        assert decision["diagnostics"]["previous_veto"] and decision["yaw"] == pytest.approx(plan["yaw"])
        second["depth"][~second["mask"]] = 0.
        with pytest.raises(ValueError, match="unknown_finger_volume"):
            side_yaw.evaluate(MODEL, second, previous=first)


def test_batch_context_isolated_and_commands_change_only_the_entrypoint(tmp_path):
    old = (batch.PROTOCOL, observation_v4.POLICY, observation_v4.evaluate, side_plan.VERSION, side_yaw._search)
    plan = dict(kit_root="kit", arc_solver="solver", video="first", seeds=[102, 101])
    commands = {j: batch._command(plan, tmp_path, j, 102) for j in batch.JOBS}
    with study.audit_context() as other:
        assert other.PROTOCOL["observation_policy"] == mask.POLICY
        assert other.PROTOCOL["route_version"] == side_plan.VERSION != old[3]
        for job, original in commands.items():
            cmd = other._command(plan, tmp_path, job, 102)
            i = cmd.index("-m")+1
            assert cmd[i:i+3] == ["ambench_harness.x650.mask_study", "_worker", original[i].split(".")[-1]]
            assert cmd[i+3:] == original[i+1:]
    assert old == (batch.PROTOCOL, observation_v4.POLICY, observation_v4.evaluate, side_plan.VERSION, side_yaw._search)


def test_serial_cli_and_replay_segregate_raw_evidence(tmp_path, monkeypatch):
    root = tmp_path / "study"

    def launch(cmd, **kwargs):
        out = Path(cmd[cmd.index("--output")+1])
        _synthetic_plant(out, monkeypatch)
        data = json.loads((out / "result.json").read_text())
        # The synthetic recorder calls _episode directly, bypassing run's marker.
        data = study._marked(lambda: data)()
        l1.save_json(out / "result.json", data)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(batch.subprocess, "run", launch)
    assert study.main(["run", "--jobs", "I1", "--seed", "101", "--output", str(root),
                       "--arc-solver", str(tmp_path / "build"), "--kit-root", str(tmp_path / "kit")]) == 0
    assert study.main(["verify", "--input", str(root)]) == 0
    record, = json.loads((root / "audit.json").read_text())["jobs"]["I1"]
    assert record["verified"] and record["proposal_method"] == mask.POLICY
    assert not record["success"] and record["outcome"] == "no_grasp"
    with pytest.raises(ValueError, match="incompatible benchmark"):
        batch._manifest(root)
    with pytest.raises(ValueError, match="observation policy"):
        check_l1.check_episode(root / "I1-101")
    path = root / "I1-101" / "result.json"
    raw = json.loads(path.read_text())
    del raw["proposal_method"]
    l1.save_json(path, raw)
    assert study.main(["verify", "--input", str(root)]) == 1
