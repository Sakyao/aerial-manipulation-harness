"""Calibrated raycasts for the opt-in X650 geometric evidence path."""
import numpy as np
import pytest

from ambench_harness.x650.model import X650Model
from ambench_harness.x650.search import calibrated_hand, search
from test_x650_search import render


@pytest.fixture(scope="module")
def model():
    return X650Model("tilt")


def frame(model, center=(0., 0., 0.), offset=(0., 0., .4), yaw=0., **kwargs):
    depth, mask, k, pose = render(model, np.array(center), yaw, offset, **kwargs)
    return dict(depth=depth, mask=mask, K=k, camera_to_world=pose)


def plan(model, image, previous=None, **kwargs):
    return search(model, **image, previous=previous, evidence=True, **kwargs)


def crop(image, extra):
    start = np.where(image["mask"])[0].min() + extra
    k = image["K"].copy()
    k[1, 2] -= start
    return dict(image, depth=image["depth"][start:], mask=image["mask"][start:], K=k)


def test_clipped_corner_has_four_measured_edges_but_a_cut_face_needs_another_view(model):
    full = frame(model, yaw=-.35)
    corner = crop(full, 2)
    with pytest.raises(ValueError, match="geometry_search_truncated_target"):
        search(model, **corner, profile="lid")
    result = plan(model, corner, profile="lid")
    proof = result["diagnostics"]["evidence"]
    assert proof["clipped"] and min(proof["edge_support"]) >= 3
    assert proof["selected"]["state"] == "observed_clear"
    np.testing.assert_allclose(result["center"], plan(model, full, profile="lid")["center"], atol=.001)
    with pytest.raises(ValueError, match="geometry_search_unknown: clipped extent"):
        plan(model, crop(frame(model), 8), profile="lid")
    with pytest.raises(ValueError, match="geometry_search_unknown: clipped pad support"):
        plan(model, crop(full, 10), profile="lid")
    with pytest.raises(ValueError, match="geometry_search_unknown: clipped closing region"):
        plan(model, crop(full, 30), profile="lid")


def test_complementary_depth_holes_need_two_registered_views(model):
    current = frame(model)
    old = frame(model, offset=(-.01, .022, .405))
    # Hide the background beside opposite pads, in world coordinates.
    for image, side in ((current, 1), (old, -1)):
        depth, k, pose = (image[key] for key in ("depth", "K", "camera_to_world"))
        rows, cols = np.indices(depth.shape)
        rays = np.stack((cols, rows, np.ones_like(cols)), axis=2) @ np.linalg.inv(k).T
        world_y = pose[1, 3] + depth * (rays @ pose[1, :3])
        depth[~image["mask"] & (world_y * side > .010)] = 0.
        with pytest.raises(ValueError, match="^geometry_search_unknown"):
            plan(model, image)
    grasp = plan(model, current, previous=old)
    proof = grasp["diagnostics"]["evidence"]
    assert proof["sources"] == ["current", "previous"]
    samples = proof["selected"]
    assert samples["previous_only"] > 0 and samples["current"] > 0
    assert samples["previous_only"] + samples["current"] == samples["samples"]
    assert samples["unknown"] == 0
    assert grasp["diagnostics"]["insertion_m"] == pytest.approx(.035)
    with pytest.raises(ValueError, match="^geometry_search_unknown"):
        plan(model, current, previous=current)


@pytest.mark.parametrize("which", ["current", "previous"])
def test_measured_obstacle_in_either_view_vetoes_other_free_rays(model, which):
    blocked, clear = frame(model, blocker=True), frame(model)
    now, old = (blocked, clear) if which == "current" else (clear, blocked)
    with pytest.raises(ValueError, match=f"^geometry_search_confirmed_collision.*{which}"):
        plan(model, now, previous=old)
    # Legacy search consumes only its current frame.
    assert "evidence" not in search(model, **clear, previous=blocked)["diagnostics"]


@pytest.mark.parametrize("value", [np.nan, 0., .06, .08])
def test_missing_or_nearer_depth_does_not_by_itself_prove_collision(model, value):
    current = frame(model)
    current["depth"][~current["mask"]] = value
    with pytest.raises(ValueError, match="^geometry_search_unknown"):
        plan(model, current)
    if value > 0:
        # A new foreground occluder cannot be cleared by an older image.
        with pytest.raises(ValueError, match="^geometry_search_unknown"):
            plan(model, current, previous=frame(model))


def test_independent_hand_filter_preserves_depth_occlusion(model):
    previous = frame(model, offset=(0., .025, .4))
    fk = model.fk(grip=.031)
    sensor_tcp = np.linalg.inv(fk["wrist_camera_optical_link"]) @ fk["gripper_tcp_link"]
    hand = calibrated_hand(model)
    for pad in hand.fingers_open:
        pt = sensor_tcp[:3, :3] @ (pad.mean(axis=0) + hand.tip_offset) + sensor_tcp[:3, 3]
        u, v, _ = np.rint(previous["K"] @ pt / pt[2]).astype(int)
        previous["depth"][v, u] = pt[2]
    before = previous["depth"].copy()
    evidence = plan(model, frame(model), previous=previous)["diagnostics"]["evidence"]
    assert evidence["previous_hand_removed"] == 2
    np.testing.assert_array_equal(previous["depth"], before)


@pytest.mark.parametrize("available", [True, False])
def test_motion_prevents_borrowing_a_prior_observation(model, available):
    current = frame(model)
    old = frame(model, center=(0., .010, 0.), offset=(0., -.010, .4))
    if not available:
        for image in (old, current):
            image["depth"][~image["mask"]] = 0.
    with pytest.raises(ValueError, match="^geometry_search_unknown: inconsistent target"):
        plan(model, current, previous=old)


def test_invalid_previous_data_are_not_treated_as_new_evidence(model):
    current = frame(model)
    with pytest.raises(ValueError, match="geometry_search_invalid_previous_frame"):
        plan(model, current, previous={"mask": current["mask"]})
    with pytest.raises(ValueError, match="geometry_search_invalid_camera_pose"):
        plan(model, current, previous=dict(current, camera_to_world=np.zeros((4, 4))))
