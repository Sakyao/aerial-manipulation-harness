"""Stage-entry quality checks. These use kinematics and synthetic buffers only."""
from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.unified import missions
from ambench_harness.x650 import delivery, expert_view as qa, l1, rgbd, workcell
from ambench_harness.x650.model import X650Model


@pytest.fixture(scope="module")
def model():
    return X650Model("tilt")


def picture(model):
    robot = (np.array([0., 0., 1.5]), np.eye(3), np.zeros(3), np.zeros(3), delivery.ARM.copy(),
             np.full(2, .031), np.zeros(4))
    pose = rgbd.wrist_pose(model, robot)
    frame = dict(zip(qa.STATE, robot))
    mask = np.zeros(qa.SHAPE, dtype=bool)
    mask[140:246, 165:222] = True
    return dict(frame, mask=mask.copy(), instance=mask, rgb=np.repeat(mask[..., None], 3, axis=2).astype("uint8"),
                depth=np.where(mask, .35, .43).astype("float32"), K=rgbd.wrist_intrinsics(), frame=8, tick=0,
                camera_to_world=pose, landmark=pose[:3, 3]+pose[:3, 2]*.38)


def check(model, packet):
    return qa.inspect(model, packet, delivery.ARM, expected_base=np.array([0., 0., 1.5]))


def test_entire_jitter_range_inside_planning_inset(model):
    optical = model.fk(arm=delivery.ARM)["wrist_camera_optical_link"]
    tcp = model.fk(arm=delivery.ARM)["gripper_tcp_link"][:3, 3]
    for height, angle, size in product((.38, .405, .43), range(0, 180, 10),
                                        ([.102, .058, .084], [.077, .050, .051])):
        rotation = Rotation.from_euler("z", angle, degrees=True).as_matrix()
        box = abs(rotation) @ size
        shift = qa.station_correction(model, box, height)
        assert shift[2] == 0.
        for x, y in product((-.035, .035), repeat=2):
            camera = optical[:3, 3]-tcp+shift+[x, y, height]
            pts = qa.CORNERS*box/2-camera
            q = pts @ optical[:3, :3] @ rgbd.wrist_intrinsics().T
            assert np.all(q[:, 2] > .01)
            pixels = q[:, :2]/q[:, 2, None]
            assert np.minimum(pixels, 383-pixels).min() >= qa.PLAN_INSET-1.e-8


@pytest.mark.parametrize("size,height", [([1, 2], .4), ([1., np.nan, .2], .4), ([.1, .1, 1.], .2),
                                          ([.1, 10., .1], .4), ([-1., .3, .3], .4)])
def test_invalid_or_infeasible_geometry_fails_closed(model, size, height):
    with pytest.raises(ValueError):
        qa.station_correction(model, size, height)


def test_reset_retains_random_perturbation_and_original_runner(model):
    homes = []
    for name in ("K1", "A1"):
        case = workcell.make_case(1507, name)
        assert case["tool_offset_m"] == missions._start(1507, False)["tool_offset_m"]
        target = case["target"]
        report = dict(objects={target:[.2, .3, 1.]}, sizes={target:[.113, .096, .084]})
        original = l1.start_position(model, case, report)
        corrected = qa.overhead_home(model, case, report)
        assert .01 < np.linalg.norm(corrected-original) < .05
        np.testing.assert_allclose(original[1:], corrected[1:])
        np.testing.assert_array_equal(original, l1.start_position(model, case, report))
        homes.append(corrected)
    np.testing.assert_array_equal(*homes)


def test_image_and_state_pass_without_grasp_data(model):
    result = check(model, picture(model))
    assert result["rule"] == qa.RULE and result["qualified"]
    assert result["reasons"] == [] and result["connected_fraction"] == 1.
    assert result["pixels"] == result["valid_depth_pixels"] == 106*57


@pytest.mark.parametrize("row,reason", [(0,"touches_border"), (1,"insufficient_margin"),
                                        (7,"insufficient_margin"), (8,None)])
def test_full_instance_including_depth_holes(model, row, reason):
    frame = picture(model)
    frame["instance"][row:165, 175:202] = True
    frame["mask"] = frame["instance"].copy()
    assert qa.image_checks(frame)["reasons"] == ([reason] if reason else [])
    frame["depth"][row, 178] = np.nan
    frame["mask"][row, 178] = False
    issues = qa.image_checks(frame)["reasons"]
    assert "instance_mismatch" in issues and "missing_target_depth" in issues
    if reason:
        assert reason in issues


def test_requires_real_instance_image_even_for_nonempty_mask(model):
    packet = picture(model)
    del packet["instance"]
    assert qa.image_checks(packet)["reasons"] == ["missing_instance"]
    assert check(model, packet)["reasons"] == ["missing_instance"]
    assert not check(model, {})["qualified"]


@pytest.mark.parametrize("key,change,reason", [
    ("K", lambda p: p.__setitem__((0,0), 1.), "invalid_intrinsics"),
    ("camera_to_world", lambda p: p.__setitem__((0,3), 1.), "camera_fk_mismatch"),
    ("rgb", lambda p: p.fill(0), "invalid_rgb"),
    ("base_position", lambda p: p.__setitem__(0, .03), "off_station"),
    ("velocity", lambda p: p.__setitem__(1, .051), "unsettled_robot"),
    ("angular_velocity", lambda p: p.__setitem__(1, .101), "unsettled_robot"),
    ("arm", lambda p: p.__setitem__(2, 0.), "unexpected_attitude"),
    ("fingers", lambda p: p.fill(.02), "gripper_not_open"),
    ("tilt", lambda p: p.fill(np.nan), "invalid_robot_state"),
    ("landmark", lambda p: p.__setitem__(1, .2), "landmark_occluded"),
])
def test_independent_rejections(model, key, change, reason):
    frame = picture(model)
    change(frame[key])
    result = check(model, frame)
    assert not result["qualified"] and reason in result["reasons"]


def test_small_disconnected_and_occluded_silhouettes(model):
    for reason in ("insufficient_area", "fragmented_instance", "landmark_occluded", "empty_instance"):
        frame = picture(model)
        mask = frame["instance"]
        if reason == "fragmented_instance":
            mask[100:120, 125:145] = True
        elif reason == "landmark_occluded":
            mask[190:198, 190:198] = False
        else:
            mask.fill(False)
            if reason == "insufficient_area":
                mask[190:195, 190:195] = True
        frame["mask"] = mask.copy()
        assert reason in check(model, frame)["reasons"]
