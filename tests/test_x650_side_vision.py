"""Raycast a calibrated open X650 hand looking along world +X."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650.model import X650Model
from ambench_harness.x650.side_vision import _wrist_shell, evaluate


@pytest.fixture(scope="module")
def model():
    return X650Model("tilt")


def render(model, shape, center, *, radii=(.033, .024, .025), yaw=0., radius=.020):
    focal = 384*19.6/20.955
    k = np.array([[focal, 0., 192.], [0., focal, 192.], [0., 0., 1.]])
    fk = model.fk(grip=.031)
    pose = np.linalg.inv(fk["gripper_tcp_link"]) @ fk["wrist_camera_optical_link"]
    y, x = np.indices((384, 384))
    rays = np.stack([x, y, np.ones_like(x)], axis=2) @ np.linalg.inv(k).T @ pose[:3, :3].T
    origin = pose[:3, 3]-center
    direction = rays
    if shape == "lamp":
        # A known spherical cap and a rectangular body. Pad contact faces
        # cannot be seen in the frontal view.
        half = np.array([.021, .022, .021])
        near, far = (-half-origin)/rays, (half-origin)/rays
        front, back = np.minimum(near, far).max(axis=2), np.maximum(near, far).min(axis=2)
        housing = np.where(front <= back, front, np.inf)
        origin = (origin + [.024, 0., 0.])/.019
        direction = rays/.019
    elif shape == "fruit":
        axes = Rotation.from_euler("z", yaw).as_matrix()
        origin = origin @ axes/radii
        direction = rays @ axes/radii
    else:
        origin = origin[:2]/radius
        direction = rays[:, :, :2]/radius
    a = np.sum(direction*direction, axis=2)
    b = direction @ origin
    disc = b*b-a*(origin @ origin-1.)
    hit = (-b-np.sqrt(np.maximum(0., disc)))/a
    mask = (disc > 0.) & (hit > 0.)
    if shape == "lamp":
        hit = np.minimum(housing, np.where(mask, hit, np.inf))
        mask = np.isfinite(hit)
    if shape == "can":
        mask &= abs(pose[2, 3]+hit*rays[:, :, 2]-center[2]) < .032
    depth = np.where(mask, hit, (.73-pose[0, 3])/rays[:, :, 0])
    return dict(depth=depth, mask=mask, K=k, camera_to_world=pose)


@pytest.mark.parametrize("shape,yaw", [("can", 0.), ("fruit", 0.), ("fruit", .25), ("fruit", -.4)])
def test_fit_uses_only_camera_measurements_and_shape(model, shape, yaw):
    center = np.array([.44, -.009, .018])
    frame = render(model, shape, center, yaw=yaw)
    assert set(frame) == {"depth", "mask", "K", "camera_to_world"}
    result = evaluate(model, frame, shape=shape)
    np.testing.assert_allclose(result["center"], center+[0., 0., .020 if shape == "can" else 0.], atol=.001)
    assert result["yaw"] == 0. and 0. < result["width"] < .0634
    detail = result["diagnostics"]
    assert detail["support_source"] == "measured_bilateral"
    assert detail["bilateral_pairs"] >= 3 and detail["finger_evidence"]["unknown"] == 0
    assert "physical_contact" in detail["unverified"]
    json.dumps(detail, allow_nan=False)


def insert(frame, point):
    pose = frame["camera_to_world"]
    optical = (point-pose[:3, 3]) @ pose[:3, :3]
    col, row = np.rint((frame["K"] @ optical)[:2]/optical[2]).astype(int)
    assert 0 <= col < 384 and 0 <= row < 384 and not frame["mask"][row, col]
    frame["depth"][row, col] = optical[2]


@pytest.mark.parametrize("fault", ["wide", "cropped", "missing", "invalid", "wrong_shape"])
def test_unobservable_or_incompatible_target_refused(model, fault):
    frame = render(model, "can", np.array([.44, 0., 0.]), radius=.034 if fault == "wide" else .020)
    if fault == "cropped":
        frame["mask"][0, 192] = True
    if fault == "missing":
        frame["depth"][~frame["mask"]] = 0.
    if fault == "invalid":
        frame["K"][0, 0] = np.nan
    with pytest.raises(ValueError, match="^side_vision_"):
        evaluate(model, frame, shape="wrong" if fault == "wrong_shape" else "can")


@pytest.mark.parametrize("fault,offset", [
    ("alignment_collision", [-.19, .034, .02]),
    ("entry_collision", [-.05, .034, .02]),
    ("closing_collision", [-.005, .026, .02]),
    ("withdrawal_collision", [-.005, .026, .055]),
])
def test_non_target_obstacle_remains_a_veto(model, fault, offset):
    center = np.array([.44, 0., 0.])
    frame = render(model, "can", center)
    insert(frame, center+offset)
    with pytest.raises(ValueError, match=fault):
        evaluate(model, frame, shape="can")


def test_lamp_width_comes_from_cad_not_visible_contact_points(model):
    center = np.array([.36, .003, .001])
    frame = render(model, "lamp", center)
    result = evaluate(model, frame, shape="lamp")
    np.testing.assert_allclose(result["center"], center, atol=.0005)
    assert result["width"] == .044
    info = result["diagnostics"]
    assert info["support_source"] == "known_lamp_cad" and info["bilateral_pairs"] is None
    assert min(info["localization"]["shoulder_samples"]) >= 4
    assert info["finger_evidence"]["state"] == "observed_clear"
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize("blocked,other,offset", [
    ("unseat", "lift", [-.030, .027, .0115]),
    ("lift", "unseat", [-.005, .027, .055]),
])
def test_lamp_checks_the_chosen_extraction_motion(model, blocked, other, offset):
    center = np.array([.36, 0., 0.])
    frame = render(model, "lamp", center)
    insert(frame, center+offset)
    with pytest.raises(ValueError, match="withdrawal_collision"):
        evaluate(model, frame, shape="lamp", lamp_motion=blocked)
    info = evaluate(model, frame, shape="lamp", lamp_motion=other)["diagnostics"]
    assert info["pregrasp_m"] == .12 and info["lamp_motion"] == other
    expected = [[0., 0., .14]] if other == "lift" else [[0., 0., .003], [-.16, 0., .003]]
    assert info["extraction_offsets_m"] == expected
    assert evaluate(model, frame, shape="lamp")["diagnostics"]["pregrasp_m"] == .14


@pytest.mark.parametrize("shape,motion", [("lamp", "invalid"), ("fruit", "lift"), ("can", "unseat")])
def test_reject_inapplicable_lamp_motion(model, shape, motion):
    with pytest.raises(ValueError, match="unsupported_lamp_motion"):
        evaluate(model, {}, shape=shape, lamp_motion=motion)


@pytest.mark.parametrize("refusal", ["entry_collision", "unknown_finger_volume", "lamp_missing_housing"])
def test_cad_is_not_a_substitute_for_observation_or_safety(model, refusal):
    center = np.array([.36, 0., 0.])
    frame = render(model, "lamp", center)
    if refusal == "entry_collision":
        insert(frame, center+[-.05, .034, 0.])
    elif refusal == "unknown_finger_volume":
        frame["depth"][~frame["mask"]] = 0.
    else:
        frame = render(model, "fruit", center-[.024, 0., 0.], radii=(.019, .019, .019))
    with pytest.raises(ValueError, match=refusal):
        evaluate(model, frame, shape="lamp")


@pytest.mark.parametrize("shape", ["can", "fruit", "lamp"])
def test_missing_half_of_target_depth_is_not_a_shorter_object(model, shape):
    frame = render(model, shape, np.array([.36, 0., 0.]))
    rows, cols = np.nonzero(frame["mask"])
    upper = rows < np.median(rows)
    frame["depth"][rows[upper], cols[upper]] = np.nan
    with pytest.raises(ValueError, match="insufficient_samples"):
        evaluate(model, frame, shape=shape)


def test_shell_filter_protects_target_and_marks_occlusion(model):
    # Point on the lower visual rim, point 2 mm below it, and a target at
    # the same location. Preserve the external obstacle and the target.
    p = np.array([-.07575, .0155, -.030])
    depth = np.ones((1, 3))
    view = SimpleNamespace(origin=np.zeros(3), optical_to_local=np.eye(3), depth=depth)
    reading = SimpleNamespace(view=view, tcp=np.eye(4), keep=np.ones(3, bool),
                              scene=np.stack([p, p-[0., 0., .002], p]),
                              target=np.array([False, False, True]),
                              hand_pixels=np.zeros_like(depth, bool))
    assert _wrist_shell(model, reading) == 1
    assert reading.keep.tolist() == [False, True, True]
    assert reading.hand_pixels.tolist() == [[True, False, False]]


@pytest.mark.parametrize("dx,dy", [(.35, -.025), (.45, 0.), (.55, .025)])
def test_high_fruit_can_require_a_higher_viewpoint(model, dx, dy):
    center = np.array([dx, dy, .060])
    # Same target before and after raising the camera 90 mm, with no leaves.
    low = render(model, "fruit", center, radii=(.027, .025, .035))
    with pytest.raises(ValueError, match="truncated_target"):
        evaluate(model, low, shape="fruit")
    delta = np.array([0., 0., .090])
    high = render(model, "fruit", center-delta, radii=(.027, .025, .035))
    high["camera_to_world"][:3, 3] += delta
    np.testing.assert_allclose(evaluate(model, high, shape="fruit")["center"], center, atol=.001)
