"""Plan from one synthetic observation, then raycast a separate second one."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650.delivery import ARM
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.search import search
from ambench_harness.x650.viewpoint import plan_view
from test_x650_curved import _view as render_ellipsoid
from test_x650_search import render


def _observe(model, position, yaw, centre, direction, profile="lid"):
    """A target on the bench and two open fingers, in the new camera pose."""
    fk = model.fk(arm=ARM, grip=.031)
    turn = Rotation.from_euler("z", yaw).as_matrix()
    offset = (position - centre) @ turn + fk["gripper_tcp_link"][:3, 3]
    if profile == "curved":
        (depth, mask, k, pose), _ = render_ellipsoid(model, np.zeros(3), direction - yaw, offset=offset)
    else:
        size = (.101, .057, .084) if profile == "lid" else (.072, .045, .048)
        depth, mask, k, pose = render(model, np.zeros(3), direction - yaw, offset, size=size)
    row, col = np.indices(depth.shape)
    rays = np.stack((col, row, np.ones_like(row)), axis=2) @ np.linalg.inv(k).T @ pose[:3, :3].T
    eye = pose[:3, 3]
    if profile == "lid":
        p = (eye + rays * depth[:, :, None]) @ Rotation.from_euler("z", direction - yaw).as_matrix()
        panel = mask & (abs(p[:, :, 0]) < .049) & (abs(p[:, :, 1]) < .027)
        depth[panel] -= .0035 / rays[panel, 2]
    for side in (-1., 1.):
        pad = offset + [0., side * .0347, 0.]
        half = np.array([.0093, .003, .018])
        a, b = (pad - eye - half) / rays, (pad - eye + half) / rays
        near, far = np.minimum(a, b).max(axis=2), np.maximum(a, b).min(axis=2)
        hit = (near > 0) & (near < far) & (near < depth)
        assert hit.any() and not (mask & hit).any()
        depth[hit] = near[hit]
    pose[:3, :3] = turn @ pose[:3, :3]
    pose[:3, 3] = centre + turn @ eye
    return dict(depth=depth, mask=mask, K=k, camera_to_world=pose)


@pytest.mark.parametrize("direction,offset,reason", [
    (-.36, [-.028, .007, .39], "truncated_target"),
    (-.19, [-.032, .020, .42], "truncated_target"),
    (.74, [.031, -.004, .42], "shallow_insertion"),
    (1.47, [.030, .025, .42], "shallow_insertion"),
    (-1.09, [.012, .028, .38], "shallow_insertion"),
])
def test_single_view_move_reveals_both_sides(direction, offset, reason):
    model = X650Model("tilt")
    centre = np.array([.38, -.51, 1.11])
    home = centre + offset - model.fk(arm=ARM)["gripper_tcp_link"][:3, 3]
    first = _observe(model, home, 0., centre, direction)
    with pytest.raises(ValueError, match=reason) as failure:
        search(model, **first, profile="lid")
    plan = plan_view(model, first, home, ARM, str(failure.value))
    assert plan["reason"] == "geometry_search_" + reason
    assert plan["position"][2] == home[2]
    assert abs(plan["yaw"] - direction) < np.deg2rad(3.)
    second = _observe(model, plan["position"], plan["yaw"], centre, direction)
    row, col = np.where(second["mask"])
    assert min(row.min(), col.min(), 383 - row.max(), 383 - col.max()) > 16
    grasp = search(model, **second, profile="lid")
    assert grasp["diagnostics"]["insertion_m"] >= .030
    np.testing.assert_allclose(grasp["center"][:2], centre[:2], atol=.0025)


@pytest.mark.parametrize("profile", ["flat", "curved"])
@pytest.mark.parametrize("offset", [[-.050, .020, .40], [-.062, -.016, .39]])
def test_clipped_profile_plans_a_view_but_needs_new_depth(profile, offset):
    model = X650Model("tilt")
    centre = np.array([-.42, .15, .97])
    home = centre + offset - model.fk(arm=ARM)["gripper_tcp_link"][:3, 3]
    first = _observe(model, home, 0., centre, .32, profile)
    with pytest.raises(ValueError, match="truncated_target") as failure:
        search(model, **first, profile=profile)
    plan = plan_view(model, first, home, ARM, str(failure.value), profile=profile)
    assert plan["image_margin_px"] >= 16
    assert plan["projected_insertion_m"] == pytest.approx(.035)
    second = _observe(model, plan["position"], plan["yaw"], centre, .32, profile)
    assert np.where(second["mask"])[0].min() > 16
    grasp = search(model, **second, profile=profile)
    assert grasp["diagnostics"]["insertion_m"] >= .030
    np.testing.assert_allclose(grasp["center"][:2], centre[:2], atol=.001)


def test_insufficient_pad_span_and_unknown_profile_refuse_motion():
    model = X650Model("tilt")
    offset = np.array([0., 0., .4])
    home = offset - model.fk(arm=ARM)["gripper_tcp_link"][:3, 3]
    view = render(model, np.zeros(3), 0., offset, size=(.016, .014, .045))
    frame = dict(zip(("depth", "mask", "K", "camera_to_world"), view))
    for profile, error in [("flat", "insufficient_visible_span"), ("unknown", "invalid_profile")]:
        with pytest.raises(ValueError, match="geometry_search_viewpoint_" + error):
            plan_view(model, frame, home, ARM, "geometry_search_no_grasp", profile=profile)


def test_partial_curved_cap_keeps_orientation_when_silhouette_is_shortened():
    model = X650Model("tilt")
    home = np.array([-.077, -.016, .39]) - model.fk(arm=ARM)["gripper_tcp_link"][:3, 3]
    first = _observe(model, home, 0., np.zeros(3), .32, "curved")
    plan = plan_view(model, first, home, ARM, "geometry_search_truncated_target", profile="curved")
    assert abs(plan["yaw"] - .32) < np.deg2rad(3.)
    second = _observe(model, plan["position"], plan["yaw"], np.zeros(3), .32, "curved")
    grasp = search(model, **second, profile="curved")
    assert grasp["diagnostics"]["insertion_m"] >= .030


@pytest.mark.parametrize("error", ["no_target_depth", "no_visible_lid", "invalid_frame", "no_clear_framing"])
def test_no_move_without_usable_measurements(error):
    model = X650Model("tilt")
    home = np.array([-.45, 0., .85])
    first = _observe(model, home, 0., np.zeros(3), 0.)
    if error == "no_target_depth":
        first["depth"][:] = np.nan
    elif error == "no_visible_lid":
        first["depth"][first["mask"]] = .43
    elif error == "invalid_frame":
        first["K"][0, 0] = 0.
    else:
        # A narrow crop leaves the measured lid intact but no space for a pad.
        first["depth"] = first["depth"][:, 162:222]
        first["mask"] = first["mask"][:, 162:222]
        first["K"][0, 2] -= 162
    with pytest.raises(ValueError, match="geometry_search_viewpoint_" + error):
        plan_view(model, first, home, ARM, "geometry_search_truncated_target")
