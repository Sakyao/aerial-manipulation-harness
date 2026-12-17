"""Regression checks for physical aperture and observed-only insertion search."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.grasp_eval import ROOT, main
from ambench_harness.tools.backends import geometry_search
from ambench_harness.tools.backends.geometry_search import SEARCH_STEP_M, search_insertion
from ambench_harness.tools.self_filter import without_current_gripper
from ambench_harness.tools.backends.grasp import cloud_from_view, plan_ranked_grasps
from ambench_harness.tools.contracts import Observation, ToolUnavailable
from ambench_harness.tools.gripper import CalibratedGripper


FRAME = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
SURFACE = np.array([0., 0., .30])


def gripper():
    closed = np.array([
        [[-.050, -.010, -.010], [0., -.001, .010]],
        [[-.050, .001, -.010], [0., .010, .010]],
    ])
    opened = closed + np.array([[[0., -.039, 0.]], [[0., .039, 0.]]])
    return CalibratedGripper(np.zeros(3), .002, .08,
                             np.array([[-.065, -.05, -.015], [-.045, .05, .015]]),
                             closed, opened, "test gripper")


def scene():
    depth = np.full((101, 101), .46)
    mask = np.zeros(depth.shape, dtype=bool)
    mask[46:55, 38:63] = True
    depth[mask] = .30
    view = SimpleNamespace(depth=depth, intrinsic=np.array([[200., 0., 50.], [0., 200., 50.], [0., 0., 1.]]),
                           origin=np.zeros(3), optical_to_local=np.eye(3))
    return view, mask


def test_width_maps_to_measurable_preshape_before_close():
    model = gripper()
    assert model.command_for_aperture(.041) == pytest.approx(0.)
    assert model.aperture_from_measurement(.041) == pytest.approx(.041)
    assert model.command_for_aperture(.11) == 1.
    assert model.command_for_aperture(0.) == -1.
    view, _ = scene()
    context = SimpleNamespace(gripper=model, observation=Observation(np.array([0, 0, 0, 1, 0, 0, 0, 1]), .08),
                              diagnostics={})
    candidate = np.r_[SURFACE, FRAME.flatten(), 1., .03]
    steps = plan_ranked_grasps([candidate], view, context, "wrist", "ggcnn", .0,
                              preshape=True, predicts_width=False)
    action = model.command_for_aperture(.03)
    assert action < 0.
    assert steps[0].phase == "preshape"
    assert not steps[0].aperture_reached(.08)
    assert steps[0].aperture_reached(.03)
    assert all(step.goal[-1] == pytest.approx(action) and step.phase != "close" for step in steps[:-1])
    assert steps[-1].phase == "close" and steps[-1].goal[-1] == -1.
    assert context.diagnostics["selected_grasp"]["pregrasp_aperture_target_m"] == pytest.approx(.03)


@pytest.mark.parametrize("mode", ["clear", "occluded", "obstacle", "single_side"])
def test_geometry_search_rejects_unknown_collisions_and_unilateral_support(mode):
    view, mask = scene()
    if mode == "occluded":
        # Both distal finger lanes lack depth returns. This cannot certify clearance.
        view.depth[:, :38] = np.nan
        view.depth[:, 63:] = np.nan
    elif mode == "obstacle":
        # A wall panel in the approach corridor outside the target mask.
        view.depth[45:55, 20:28] = .25
        view.depth[45:55, 73:81] = .25
    elif mode == "single_side":
        mask[:, 50:] = False
    points, rows, cols = cloud_from_view(view)
    diagnostics = {}
    args = (points, mask[rows, cols], view, SURFACE, FRAME, gripper(), np.array([-.065, 0, 0]), diagnostics)
    if mode == "clear":
        chosen = search_insertion(*args)
        assert chosen >= 0 and chosen / SEARCH_STEP_M == pytest.approx(round(chosen / SEARCH_STEP_M))
        candidates = diagnostics["geometry_search"]["candidates"]
        assert any("bilateral_pairs" in row for row in candidates)
        assert chosen < diagnostics["geometry_search"]["maximum_insertion_m"]
    else:
        with pytest.raises(ToolUnavailable, match="geometry_search_no_grasp"):
            search_insertion(*args)
        expected = {
            "occluded": "unobserved_insertion_volume",
            "obstacle": "approach_collision",
            "single_side": "insufficient_bilateral_support",
        }[mode]
        assert expected in diagnostics["candidate_rejections"]


def test_self_filter_uses_current_pose_and_jaw_and_preserves_target_and_depth():
    model = gripper()
    view, _ = scene()
    depth_before = view.depth.copy()
    tool = np.array([.1, -.03, .2])
    quat = np.array([2**-.5, 0., 0., 2**-.5])
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    observation = Observation(np.r_[tool, quat, 1.], .002)
    local = np.array([[-.03, -.005, 0.], [-.06, 0., 0.], [-.03, -.044, 0.],
                      [-.06, 0., 0.], [-.03, .025, 0.]])
    points = local @ rotation.T + tool
    target = np.array([False, False, False, True, False])
    keep = without_current_gripper(points, target, view, observation, model)
    np.testing.assert_array_equal(keep, [False, False, True, True, True])
    np.testing.assert_array_equal(view.depth, depth_before)


def test_deepest_feasible_insertion_does_not_prefer_more_support(monkeypatch):
    view, mask = scene()
    model = gripper()
    points, rows, cols = cloud_from_view(view)
    support = geometry_search._bilateral_support

    def fewer_pairs_as_depth_increases(inside, gap):
        fit = support(inside, gap)
        if fit is None:
            return None
        simulated_count = 100 - round(gap[1, 0] / SEARCH_STEP_M)
        return fit[0], simulated_count

    monkeypatch.setattr(geometry_search, "_bilateral_support", fewer_pairs_as_depth_increases)
    args = points, mask[rows, cols], view, SURFACE, FRAME, model, np.array([-.065, 0., 0.])
    diagnostics = {}
    depth = search_insertion(*args, diagnostics)
    candidates = diagnostics["geometry_search"]["candidates"]
    assert depth == max(c["depth_m"] for c in candidates if "rejected" not in c)
    assert depth > 0
    chosen = next(c for c in candidates if c["depth_m"] == depth)
    assert chosen["bilateral_pairs"] < candidates[0]["bilateral_pairs"]
    assert chosen["clearance_m"] >= geometry_search.CLEARANCE_M


def test_geometry_ranking_is_saved_in_paired_manifest(capsys):
    args = ["--config", str(ROOT / "configs/ambench-lemon-grasp.json"),
            "--methods", "geometry", "--case-limit", "1", "--dry-run"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["geometry_insertion_ranking"] == "deepest"


def test_geometry_backend_uses_target_mask_and_shared_grasp_motion():
    from ambench_harness.tools import ToolContext, make_episode_registry
    from ambench_harness.tools.contracts import TargetObservation
    view, mask = scene()
    context = ToolContext(
        views={}, jaw=1., holding=False,
        observation=Observation(np.array([0., 0., .235, 1., 0., 0., 0., 1.]), .08),
        gripper=gripper(), diagnostics={}, landmarks={"object": SimpleNamespace(camera="wrist")},
        target_observations={"object": TargetObservation(view, mask)},
    )
    registry = make_episode_registry({"methods": {"grasp_pose": "geometry"}, "device": "cpu"}, None, 0)
    steps = registry.plan("grasp_pose", "geometry", {"target": "object"}, context)
    assert context.diagnostics["target_depth_samples"] == mask.sum()
    assert context.diagnostics["geometry_search"]["insertion_ranking"] == "deepest"
    assert steps[-2].goal[-1] == 1.
    assert steps[-1].goal[-1] == -1.
