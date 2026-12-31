"""Independent raycast pairs for the feedback curved-surface registration check."""
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import observation as surface, feedback_observation as feedback
from ambench_harness.x650.delivery import ARM
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.viewpoint import plan_view
from test_x650_viewpoint import _observe


@pytest.fixture(scope="module")
def model():
    return X650Model("tilt")


def pair(model, direction):
    center = np.zeros(3)
    home = np.array([-.045, -.01, .42]) - model.fk(arm=ARM)["gripper_tcp_link"][:3, 3]
    old = _observe(model, home, 0., center, direction, "curved")
    profile, grasp, reason = feedback.evaluate(model, old)
    assert profile == "curved" and grasp is None and reason.startswith("geometry_search_unknown")
    view = plan_view(model, old, home, ARM, reason, profile=profile)
    new = _observe(model, view["position"], view["yaw"], center, direction, "curved")
    return old, new, view


@pytest.mark.parametrize("direction", [1.25, 1.3, -1.2])
def test_ambiguous_silhouette_requires_complete_fresh_evidence(model, direction):
    old, new, view = pair(model, direction)
    before = deepcopy((old, new))
    assert surface.evaluate(model, new, previous=old)[2] == "geometry_search_unknown: inconsistent target registration"
    profile, grasp, failure = feedback.evaluate(model, new, previous=old)
    assert profile == "curved" and failure is None and not feedback.alignment_error(model, view, grasp)
    current = surface.evaluate(model, new)[1]
    np.testing.assert_array_equal(grasp["center"], current["center"])
    assert grasp["yaw"] == current["yaw"] and grasp["width"] == current["width"]
    diag = grasp["diagnostics"]
    evidence = diag["evidence"]
    assert evidence["collision_sources"] == ["current", "previous"] and not evidence["previous_free_rays"]
    assert evidence["selected"]["current"] == evidence["selected"]["samples"] > 0
    assert not evidence["selected"]["previous_only"] and not evidence["selected"]["unknown"]
    assert evidence["registration"]["pad_error_m"] <= .001
    assert diag["geometry_search"]["clearance_m"] == .001 and diag["geometry_search"]["step_m"] == .005
    json.dumps(diag, allow_nan=False)
    for frame, original in zip((old, new), before, strict=True):
        for key in original:
            np.testing.assert_array_equal(frame[key], original[key])


@pytest.mark.parametrize("fault", ["translation", "rotation", "depth_holes", "interior", "clipped"])
def test_motion_and_unresolved_measurements_still_refuse(model, fault):
    old, new, _ = pair(model, 1.25)
    if fault == "translation":
        old["camera_to_world"][0, 3] += .003
    if fault == "rotation":
        old["camera_to_world"][:3] = Rotation.from_euler("z", .08).as_matrix() @ old["camera_to_world"][:3]
    if fault == "depth_holes":
        new["depth"][~new["mask"]] = 0.
    if fault == "interior":
        y, x = [int(z.mean()) for z in np.where(new["mask"])]
        new["depth"][y-3:y+4, x-3:x+4] += .005
    if fault == "clipped":
        old["mask"][0, 192] = True
    _, candidate, error = feedback.evaluate(model, new, previous=old)
    assert candidate is None and error.startswith("geometry_search_")


def test_previous_only_obstacle_vetoes_even_a_completely_visible_candidate(model):
    old, new, _ = pair(model, 1.25)
    diag = surface.evaluate(model, new)[1]["diagnostics"]
    # Project a non-target point into one open finger, visible in the old view.
    world = np.array(diag["surface_world_m"]) - .034*np.array(diag["closing_world"]) - [0., 0., .026]
    pose = old["camera_to_world"]
    point = (world-pose[:3, 3]) @ pose[:3, :3]
    x, y = np.rint((old["K"] @ point)[:2]/point[2]).astype(int)
    assert y > 0 and not old["mask"][y, x] and point[2] < old["depth"][y, x]
    old["depth"][y, x] = point[2]
    _, candidate, reason = feedback.evaluate(model, new, previous=old)
    assert candidate is None and reason.startswith("geometry_search_confirmed_collision: previous")
    assert not feedback.view_allowed(reason)


@pytest.mark.parametrize("shape", ["flat", "lid", "curved"])
def test_single_view_decisions_do_not_change(model, shape):
    home = np.array([0., 0., .4])-model.fk(arm=ARM)["gripper_tcp_link"][:3, 3]
    frame = _observe(model, home, 0., np.zeros(3), .25, shape)
    p, old, error = surface.evaluate(model, frame)
    profile, new, failure = feedback.evaluate(model, frame)
    assert profile == p == shape and error is failure is None
    np.testing.assert_array_equal(old["center"], new["center"])
    assert old["yaw"] == new["yaw"] and old["diagnostics"] == new["diagnostics"]
    frame["depth"][frame["mask"]] = np.nan
    assert surface.evaluate(model, frame) == feedback.evaluate(model, frame)


@pytest.mark.parametrize("requested,expected", [([], "stable"), (["--observation-policy", "surface"], "surface"), (["--observation-policy", "feedback"], "feedback")])
def test_cli_propagates_policy_to_each_orchard_child(tmp_path, monkeypatch, requested, expected):
    from pathlib import Path
    from ambench_harness.x650 import l1

    children = []

    def launch(cmd, check):
        assert check
        children.append(cmd[cmd.index("--observation-policy")+1])
        folder = Path(cmd[cmd.index("--output")+1])
        folder.mkdir()
        (folder/"result.json").write_text("{}")

    monkeypatch.setattr("subprocess.run", launch)
    monkeypatch.setattr("sys.argv", ["l1", "--output", str(tmp_path/"runs"), "--job", "A1",
                                    "--seed", "301", "302", *requested])
    l1.main()
    assert children == [expected, expected]


def test_runner_and_verifier_dispatch_both_views_by_version(tmp_path, monkeypatch):
    from ambench_harness.x650 import check_l1
    from test_x650_check_l1 import _record_view

    calls = []
    evaluate = feedback.evaluate

    def tracked(model, image, *, previous=None):
        calls.append(previous is not None)
        return evaluate(model, image, previous=previous)

    monkeypatch.setattr(feedback, "evaluate", tracked)
    folder = _record_view(tmp_path/"K1-101", monkeypatch, reject_again=False, observation_policy="feedback")
    assert calls == [False, True]
    assert check_l1.check_episode(folder)["observation_policy"] == feedback.POLICY
    assert calls == [False, True, True, False]
    old = _record_view(tmp_path/"old", monkeypatch, reject_again=True)
    assert check_l1.check_episode(old)["observation_policy"] == surface.POLICY
    assert calls == [False, True, True, False]
