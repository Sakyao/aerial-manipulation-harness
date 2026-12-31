"""Depth-only profile selection and post-observation TCP speed checks."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650.delivery import ARM, HZ, VIEW_TICK, trajectory
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.observation import alignment_error, evaluate, surface_profile
from test_x650_viewpoint import _observe


@pytest.fixture(scope="module")
def model():
    return X650Model("tilt")


@pytest.mark.parametrize("shape", ["flat", "curved", "lid"])
def test_profile_and_grasp_use_only_calibrated_measurements(model, shape):
    offset = model.fk(arm=ARM)["gripper_tcp_link"][:3, 3]
    frame = _observe(model, [0., 0., .4] - offset, 0., np.zeros(3), .25, shape)
    assert set(frame) == {"depth", "mask", "K", "camera_to_world"}
    profile, grasp, error = evaluate(model, frame)
    assert profile == shape and error is None
    assert grasp["diagnostics"]["evidence"]["sources"] == ["current"]
    frame["depth"][frame["mask"]] = np.nan
    assert evaluate(model, frame) == ("unknown", None, "geometry_search_no_target_depth")


@pytest.mark.parametrize("field,value,reason", [
    ("depth", np.zeros((2, 1)), "frame"),
    ("K", np.zeros((3, 3)), "intrinsics"),
    ("K", np.eye(2), "intrinsics"),
    ("camera_to_world", np.eye(2), "camera_pose"),
    ("camera_to_world", np.diag([-1., 1., 1., 1.]), "camera_pose"),
    ("camera_to_world", np.full((4, 4), np.nan), "camera_pose"),
])
def test_calibration_validation_precedes_surface_fit(field, value, reason):
    frame = dict(depth=np.ones((8, 8)), mask=np.ones((8, 8), bool), K=np.eye(3), camera_to_world=np.eye(4))
    frame[field] = value
    with pytest.raises(ValueError, match="geometry_search_invalid_" + reason):
        surface_profile(frame)


@pytest.mark.parametrize("lateral,descent,yaw,valid", [
    (.159, .400, -89., False),  # each component alone passes, the combined speed exceeds 0.15 m/s
    (.155, .400, -89., True),
    (.159, .010, -89., True),
    (.001, .450, -89., False),
    (.001, .400, 40., False),
])
def test_alignment_matches_executed_three_dimensional_reference(model, lateral, descent, yaw, valid):
    offset = model.fk(arm=ARM)["gripper_tcp_link"][:3, 3]
    tcp = np.array([.16, -.2, 1.4])
    angle = np.deg2rad(89.)
    view = dict(position=tcp - Rotation.from_euler("z", angle).apply(offset), yaw=angle)
    grasp = dict(center=tcp + [lateral, 0., -descent], yaw=np.deg2rad(yaw))
    error = alignment_error(model, view, grasp)
    assert error == (None if valid else "geometry_search_unreachable_view_correction")
    t, _, base, _, heading, _ = trajectory(model, tcp-offset, ARM, grasp, [.1, .1, .932], view=view)
    actual = base + Rotation.from_euler("z", heading[:, None]).apply(offset)
    rows = slice(VIEW_TICK, np.searchsorted(t, 12.))
    speeds = np.diff(actual[rows], axis=0) * HZ
    angular = np.abs(np.diff(heading[rows])) * HZ
    if valid:
        assert np.linalg.norm(speeds, axis=1).max() <= .15 and angular.max() <= .60
    else:
        assert np.linalg.norm(speeds, axis=1).max() > .15 or angular.max() > .60
