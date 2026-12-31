"""Only actual raycasts can support a fruit grasp, including after a turn."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import side_vision, side_yaw
from ambench_harness.x650.model import X650Model
from test_x650_side_vision import insert, render


MODEL = X650Model("tilt")
CENTER = np.array([.45, 0., -.08])


def observe(angle, *, yaw=0., tcp=None, radius=.038, center=CENTER):
    """Render another camera position, not a rotation of the first depth array."""
    tcp = np.zeros(3) if tcp is None else tcp
    R = Rotation.from_euler("z", yaw).as_matrix()
    frame = render(MODEL, "fruit", (center-tcp) @ R, yaw=np.deg2rad(angle)-yaw,
                   radii=(radius, .025, .025))
    frame["camera_to_world"][:3] = R @ frame["camera_to_world"][:3]
    frame["camera_to_world"][:3, 3] += tcp
    return frame


def pair(angle=60., radius=.038):
    initial = observe(angle, radius=radius)
    view = side_yaw.plan_view(MODEL, initial)
    second = observe(angle, yaw=view["yaw"], tcp=view["tcp"], radius=radius)
    return initial, view, second


@pytest.mark.parametrize("angle", [-15., 0., 15.])
def test_no_extra_turn_or_capture_when_original_passes(angle):
    frame = observe(angle)
    base = side_vision.evaluate(MODEL, frame, shape="fruit")
    result = side_yaw.evaluate(MODEL, frame)
    np.testing.assert_allclose(result["center"], base["center"], atol=1.e-9)
    assert result["yaw"] == 0. and result["width"] == pytest.approx(base["width"])
    with pytest.raises(ValueError, match="view_not_needed"):
        side_yaw.plan_view(MODEL, frame)


@pytest.mark.parametrize("angle,radius", [(-60., .038), (60., .038), (60., .033), (45., .038)])
def test_second_observation_supplies_real_contacts_and_all_open_rays(angle, radius):
    initial, view, second = pair(angle, radius)
    with pytest.raises(ValueError, match="side_yaw_needs_view:"):
        side_yaw.evaluate(MODEL, initial)
    limit = 25. if abs(angle) == 45. else 40.
    assert 0. < np.sign(angle)*np.rad2deg(view["yaw"]) <= limit
    assert view["tcp"][2]-CENTER[2] == pytest.approx(.055)
    assert np.linalg.norm(view["tcp"][:2]-CENTER[:2]) == pytest.approx(.33)
    result = side_yaw.evaluate(MODEL, second, previous=initial)
    diag = result["diagnostics"]
    np.testing.assert_allclose(result["center"], CENTER, atol=1.e-8)
    assert 0. < np.sign(angle)*result["yaw"] <= np.deg2rad(40.)
    assert diag["observed_yaw_rad"] == pytest.approx(view["yaw"])
    assert diag["long_axis_deg"] == pytest.approx(angle)
    assert diag["bilateral_pairs"] >= 3 and diag["support_source"] == "measured_bilateral"
    assert diag["finger_evidence"]["unknown"] == 0
    assert diag["finger_evidence"]["current"] == diag["finger_evidence"]["samples"] == 270
    assert diag["projected_width_m"] < .0634-2*.001
    assert diag["sources"] == ["current", "previous_veto_only"]
    for key in ("old_to_new", "new_to_old"):
        assert diag[key]["common"] >= 12 and diag[key]["median_m"] <= .001
    # Every smaller integer turn towards the fitted axis was considered.
    assert sum(diag["rejected"].values()) == round(abs(np.rad2deg(result["yaw"])))
    np.testing.assert_allclose(diag["approach_world"], [np.cos(result["yaw"]), np.sin(result["yaw"]), 0.])
    assert diag["extraction_world_m"] == [-.14, 0., 0.]
    json.dumps([diag, view["diagnostics"]], allow_nan=False)


@pytest.mark.parametrize("offset,reason", [
    ([-.09, -.065, 0.], "entry_collision"),
    ([-.047, .040, 0.], "withdrawal_collision"),
])
def test_second_view_does_not_erase_first_view_obstacles(offset, reason):
    initial, _, second = pair()
    insert(initial, CENTER+offset)
    with pytest.raises(ValueError, match=reason):
        side_yaw.evaluate(MODEL, second, previous=initial)


def test_missing_rays_after_turn_remain_unknown():
    initial, _, second = pair()
    second["depth"][~second["mask"]] = 0.
    with pytest.raises(ValueError, match="side_yaw_no_candidate: .*unknown_finger_volume"):
        side_yaw.evaluate(MODEL, second, previous=initial)


@pytest.mark.parametrize("change", ["shift", "small_shift", "turn"])
def test_stationary_target_assumption_checked(change):
    initial, view, second = pair()
    if change == "shift":
        second["camera_to_world"][0, 3] += .012
    elif change == "small_shift":
        # Below the 5 mm fitted centre threshold, but contradicted by measured depth.
        second["camera_to_world"][0, 3] += .002
    else:
        second = observe(40., yaw=view["yaw"], tcp=view["tcp"])
    with pytest.raises(ValueError, match="inconsistent_centers|inconsistent_axes|surface_motion"):
        side_yaw.evaluate(MODEL, second, previous=initial)


def test_no_blind_grasp_or_view_near_transverse_orientation():
    frame = observe(90.)
    for operation in (side_yaw.evaluate, side_yaw.plan_view):
        with pytest.raises(ValueError, match="transverse_axis"):
            operation(MODEL, frame)


def test_no_opportunity_to_turn_through_a_visible_object():
    frame = observe(60.)
    insert(frame, np.array([.12, -.02, -.04]))
    with pytest.raises(ValueError, match="turn_collision"):
        side_yaw.plan_view(MODEL, frame)


def test_axis_uncertainty_measure_is_not_reported_as_ground_truth():
    frame = observe(60.)
    rng = np.random.default_rng(916)
    frame["depth"][frame["mask"]] += rng.normal(0., .0005, frame["mask"].sum())
    info = side_yaw.plan_view(MODEL, frame)["diagnostics"]
    assert abs(info["long_axis_deg"]-60.) < 3.
    assert 0. < info["axis_sensitivity_deg"] < 5.
    assert 0. < info["center_sensitivity_m"] < .005


@pytest.mark.parametrize("bias", [-.001, .001])
def test_coherent_contour_error_uses_depth_and_mask_without_losing_raw_points(bias):
    center = np.array([.49, 0., -.02])
    frame = observe(-7., center=center)
    mask = frame["mask"]
    rows, cols = np.nonzero(mask)
    rho2 = ((rows-rows.mean())/np.ptp(rows)*2)**2+((cols-cols.mean())/np.ptp(cols)*2)**2
    frame["depth"][mask] += bias*np.sin(np.pi*rho2)
    depths = frame["depth"].copy()
    result = side_yaw.evaluate(MODEL, frame)
    info = result["diagnostics"]
    fit = info["contour"]
    assert fit["corrected"] and fit["median_error_m"] < abs(fit["median_signed_error_m"])
    assert np.linalg.norm(fit["center_delta_m"]) <= .005
    initial = result["center"] - fit["center_delta_m"]
    assert np.linalg.norm(result["center"]-center) < np.linalg.norm(initial-center)
    assert info["surface_samples"] == mask.sum() and info["bilateral_pairs"] >= 3
    assert info["finger_evidence"]["current"] == 270
    np.testing.assert_array_equal(depths, frame["depth"])


def test_missing_inner_mask_cannot_be_filled_by_a_convex_hull():
    frame = observe(0.)
    r, c = np.nonzero(frame["mask"])
    missing = np.hypot(r-r.mean(), c-c.mean()) < 5.
    frame["mask"][r[missing], c[missing]] = False
    with pytest.raises(ValueError, match="occluded_outline"):
        side_yaw.evaluate(MODEL, frame)
