"""Regression checks for physical aperture and observed-only insertion search."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.grasp_eval import ROOT, main
from ambench_harness.tools.backends import geometry_search
from ambench_harness.tools.backends.geometry_search import SEARCH_STEP_M, search_insertion
from ambench_harness.tools.backends.grasp_geometry import geometry_candidates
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


def ring():
    view, _ = scene()
    y, x = np.indices(view.depth.shape) - 50
    outer = (abs(x) <= 23) & (abs(y) <= 17)
    opening = (abs(x) <= 10) & (abs(y) <= 10)
    mask = outer & ~opening
    view.depth[:] = .342
    view.depth[mask] = .300
    view.depth[mask & (abs(x) <= 11) & (abs(y) <= 11)] = .340
    return view, mask


def test_rim_uses_measured_face_instead_of_hole_wall_without_filling_depth():
    view, mask = ring()
    original = view.depth.copy()
    valid = np.isfinite(view.depth)
    old, = geometry_candidates(view, mask, valid)
    diagnostics = {}
    new, = geometry_candidates(view, mask, valid, mask=mask, diagnostics=diagnostics)
    assert diagnostics["geometry_anchor"] == "planar_rim"
    assert old[2] == pytest.approx(.34)
    np.testing.assert_allclose(new[:3], [0., 0., .30], atol=1e-7)
    axes = new[3:12].reshape(3, 3)
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-7)
    assert np.linalg.det(axes) == pytest.approx(1.)
    assert abs(axes[1, 1]) == pytest.approx(1.)
    assert not mask[50, 50]
    np.testing.assert_array_equal(view.depth, original)


def test_rim_attitude_is_relative_to_camera_and_bounded_by_pad_motion():
    view, _ = ring()
    view.optical_to_local = Rotation.from_euler("y", .48).as_matrix()
    pose = Rotation.from_matrix(view.optical_to_local @ FRAME)
    context = SimpleNamespace(gripper=gripper(), observation=SimpleNamespace(
        pose=np.r_[np.zeros(3), np.roll(pose.as_quat(), 1)]))
    for angle, eligible in ((0., False), (.06, True), (.16, False)):
        aligned = FRAME @ Rotation.from_euler("x", angle).as_matrix()
        choices = [(angle, False, aligned)]
        rolls = geometry_search.rim_orientations(choices, view, context)
        assert len(rolls) == 1 + int(eligible)
        assert rolls[-1] is choices[0]
        if eligible:
            np.testing.assert_allclose(rolls[0][2], FRAME, atol=1e-10)
            assert rolls[0][0] == 0.


@pytest.mark.parametrize("mode", ["missing", "open", "occlusion", "invalid", "surface", "sparse"])
def test_rim_requires_a_real_enclosed_opening_and_observed_plane(mode):
    view, mask = ring()
    if mode == "missing":
        view.depth[~mask] = np.nan
        mask[40:61, 40:61] = True
    elif mode == "open":
        mask[:51, 50] = False
    elif mode == "occlusion":
        view.depth[40:61, 40:61] = .24
    elif mode == "surface":
        view.depth[40:61, 40:61] = .30
    elif mode == "sparse":
        view.depth[mask] = np.nan
        view.depth[50, [28, 29, 71, 72]] = .30
    else:
        view.depth[40:61, 40:61] = np.inf
    valid = np.isfinite(view.depth)
    legacy, = geometry_candidates(view, mask & valid, valid)
    diagnostics = {}
    proposal, = geometry_candidates(view, mask & valid, valid, mask=mask, diagnostics=diagnostics)
    assert diagnostics["geometry_anchor"] == "target_pixel"
    np.testing.assert_array_equal(proposal, legacy)


def test_v5_geometry_versions_are_explicit_and_experts_stay_frozen(capsys):
    for extra, profile in (([], "observed"), (["--geometry-profile", "legacy"], "legacy"),
                           (["--geometry-profile", "rim"], "rim"), (["--expert", "A3"], "legacy")):
        assert main(["--unified", "--dry-run", *extra]) == 0
        assert json.loads(capsys.readouterr().out)["geometry_profile"] == profile
    for extra in ([], ["--unified", "--expert", "K1"], ["--unified", "--methods", "ggcnn"]):
        with pytest.raises(SystemExit):
            main([*extra, "--dry-run", "--geometry-profile", "rim"])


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
    from dataclasses import replace
    from ambench_harness.tools import ToolContext, make_episode_registry
    from ambench_harness.tools.contracts import TargetObservation
    view, mask = scene()
    context = ToolContext(
        views={}, jaw=1., holding=False,
        observation=Observation(np.array([0., 0., .235, 1., 0., 0., 0., 1.]), .08),
        gripper=replace(gripper(), wrist=np.array([[-.12, -.01, -.01], [-.08, .01, .01]])),
        diagnostics={}, landmarks={"object": SimpleNamespace(camera="wrist")},
        target_observations={"object": TargetObservation(view, mask)},
    )
    registry = make_episode_registry({"methods": {"grasp_pose": "geometry"}, "device": "cpu"}, None, 0)
    steps = registry.plan("grasp_pose", "geometry", {"target": "object"}, context)
    assert context.diagnostics["target_depth_samples"] == mask.sum()
    assert context.diagnostics["geometry_search"]["insertion_ranking"] == "deepest"
    assert steps[-2].goal[-1] == 1.
    assert steps[-1].goal[-1] == -1.


def observed_fixture(name="fixture"):
    from dataclasses import replace
    from ambench_harness.tools import ToolContext
    from ambench_harness.tools.contracts import TargetObservation
    view, mask = scene()
    hand = replace(gripper(), wrist=np.array([[-.12, -.01, -.01], [-.08, .01, .01]]))
    return ToolContext(
        views={}, jaw=1., holding=False,
        observation=Observation(np.array([0., 0., .235, 1., 0., 0., 0., 1.]), .08),
        gripper=hand, diagnostics={"geometry_anchor": name}, instruction=name,
        landmarks={name: SimpleNamespace(camera="wrist")},
        target_observations={name: TargetObservation(view, mask, name)})


def test_observed_selection_ignores_labels_and_preexisting_diagnostics():
    from ambench_harness.tools import make_episode_registry
    from ambench_harness.unified import execution
    rows = []
    for label in ("planar_rim", "unknown", "K3", "I3", "lemon"):
        context = observed_fixture(label)
        registry = make_episode_registry(dict(methods={"grasp_pose": "geometry"}, device="cpu",
                                              grasp_execution=execution("geometry")), None, 0)
        steps = registry.plan("grasp_pose", "geometry", {"target": label}, context)
        rows.append(np.array([s.goal for s in steps]))
        assert context.diagnostics["geometry_profile"] == "observed"
        assert context.diagnostics["candidate_count"] >= 2
        assert context.diagnostics["geometry_search"]["checked_wrist"]
        assert context.diagnostics["grasp_safety"]["state"] == "observed_clear"
    for row in rows[1:]:
        np.testing.assert_array_equal(row, rows[0])


@pytest.mark.parametrize("name", ["geometry", "new_detector"])
@pytest.mark.parametrize("mode,reason", [
    ("wrist", "open_gripper_collision"), ("closing", "non_target_in_closing_sweep"),
    ("unknown", "unobserved_insertion_volume"), ("no_wrist", "missing_wrist_geometry"),
])
def test_same_postcheck_for_all_registered_grasp_candidates(name, mode, reason):
    from dataclasses import replace
    from ambench_harness.tools.backends.grasp import grasp_steps, register_grasp_backend
    from ambench_harness.tools.registry import ToolRegistry

    context = observed_fixture()
    view = context.target_observations["fixture"].view
    if mode == "wrist":
        # Outside the fingers, palm and both closing lanes. The wrist extends
        # to the side and collides with a measured protrusion.
        hand = replace(context.gripper, wrist=np.array([[-.12, .01, -.01], [-.08, .025, .01]]))
        context = replace(context, gripper=hand)
        view.depth[50, 66] = .225
    if mode == "closing":
        view.depth[50, 68] = .305
    if mode == "unknown":
        view.depth[:, :38] = np.nan
    if mode == "no_wrist":
        context = replace(context, gripper=gripper())

    def fixed(args, ctx):
        return grasp_steps(SURFACE + [0., 0., .025], FRAME, ctx.target_observations["object"].view, ctx)

    registry = ToolRegistry()
    register_grasp_backend(registry, name, "fixed test pose", fixed)
    with pytest.raises(ToolUnavailable, match=reason):
        registry.plan("grasp_pose", name, {"target": "fixture"}, context)


def test_geometry_profile_rejects_hidden_parameters_and_mixed_modes():
    from ambench_harness.tools import make_episode_registry
    base = dict(methods={"grasp_pose": "geometry"}, device="cpu")
    with pytest.raises(ValueError, match="accepts only"):
        make_episode_registry(dict(base, backends={"geometry": {"radius": .02}}), None, 0)
    with pytest.raises(ValueError, match="current execution"):
        make_episode_registry(dict(base, grasp_execution={"historical": True}), None, 0)
    registry = make_episode_registry(dict(base, backends={"geometry": {"profile": "rim-nearest"}}), None, 0)
    assert registry.execution["historical"] and registry.execution["self_filter"] == "legacy"


@pytest.mark.parametrize("method", ["gpd", "new_detector"])
def test_width_uses_measured_gap_not_joint_travel(method):
    from dataclasses import replace
    context = observed_fixture()
    # The motor can travel 100 mm, yet the open fingertip gap is only 80 mm.
    context = replace(context, gripper=replace(context.gripper, open_width=.10))
    view = context.target_observations["fixture"].view
    with pytest.raises(ToolUnavailable, match="no_compatible"):
        plan_ranked_grasps([np.r_[SURFACE, FRAME.flatten(), 1., .09]], view,
                           context, "wrist", method, .0)
    assert context.diagnostics["gripper_width_limits_m"] == pytest.approx([.002, .08])


def test_recorded_approach_cannot_reuse_hidden_position_alignment(tmp_path, capsys):
    argv = ["--config", str(ROOT / "configs/air-vla.json"), "--dry-run",
            "--cases", str(ROOT / "configs/grasp-meat-can-scene-approach.json"),
            "--methods", "geometry", "--case-limit", "1"]
    assert main(argv) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest.pop("approach_alignment") == "recorded_waypoints"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit):
        main([*argv, "--references-from", str(tmp_path)])
    assert "Recorded approach alignment differs" in capsys.readouterr().err
