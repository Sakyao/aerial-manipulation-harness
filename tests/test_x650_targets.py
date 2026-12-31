"""Check X650 target conversion against the actual pad collision boxes."""
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650.model import WORK_ARM, X650Model
from ambench_harness.x650.targets import base_for_pad_center, base_for_tool_goal, finger_travel


@pytest.mark.parametrize("variant", ["quad", "tilt"])
@pytest.mark.parametrize("arm,yaw,gap", [
    (WORK_ARM, 0., .0014),
    ([-.9, .33, -.2], -.72, .046),
    ([-np.pi / 2, 0., 0.], 1.7, .0634),
])
def test_level_target_matches_collision_faces(variant, arm, yaw, gap):
    model = X650Model(variant)
    center = np.array([.46, -.07, 1.15])
    base = base_for_pad_center(model, center, yaw=yaw, arm=arm)
    grip = finger_travel(model, gap)
    assert model.opening(grip) == pytest.approx(gap)

    # Independently locate each box's inner face in the moving finger frame.
    xml = ET.parse(model.path)
    frames = model.fk(arm, grip)
    faces = []
    for side, sign in (("left", 1.), ("right", -1.)):
        name = "gripper_finger_" + side
        pad = xml.find(f"link[@name='{name}']/collision")
        origin = pad.find("origin")
        box = np.fromstring(pad.find("geometry/box").get("size"), sep=" ")
        offset = np.fromstring(origin.get("xyz"), sep=" ")
        r = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
        inner = offset + r.apply([0., -sign * box[1] / 2, 0.])
        local = frames[name][:3] @ np.r_[inner, 1.]
        faces.append(base + Rotation.from_euler("z", yaw).apply(local))
    np.testing.assert_allclose(np.mean(faces, axis=0), center, atol=1e-12)
    np.testing.assert_allclose(faces[0] - faces[1], gap * np.array([-np.sin(yaw), np.cos(yaw), 0.]),
                               atol=1e-12)


@pytest.mark.parametrize("jaw,travel", [(-1., 0.), (0., .0155), (1., .031)])
def test_tool_offset_and_quaternion_order(jaw, travel):
    model = X650Model("tilt")
    yaw, arm = .9, [-.95, .15, -.1]
    rot = Rotation.from_euler("ZY", [yaw, -sum(arm)])
    goal = np.r_[.27, .41, 1.2, np.roll(rot.as_quat(), 1), jaw]
    offset = [.18, 0., 0.]
    base, grip = base_for_tool_goal(model, goal, source_offset_m=offset, yaw=yaw, arm=arm)
    assert grip == pytest.approx(travel)
    np.testing.assert_allclose(base, base_for_pad_center(
        model, goal[:3] + rot.apply(offset), yaw=yaw, arm=arm))


def test_reject_unreachable_or_invalid_commands():
    model = X650Model("quad")
    for gap in (0., .063401, .09, np.nan):
        with pytest.raises(ValueError, match="opening"):
            finger_travel(model, gap)
    for kw in (dict(yaw=np.inf), dict(yaw=0., arm=[0., 0., 0., 0.]),
               dict(yaw=0., arm=[.611, 0., 0.])):
        with pytest.raises(ValueError):
            base_for_pad_center(model, [0., 0., 1.2], **kw)
    for quat, jaw in (([0., 1., 0., 0.], 1.), ([0., 0., 0., 0.], 1.), ([1., 0., 0., 0.], 1.1)):
        with pytest.raises(ValueError):
            base_for_tool_goal(model, [0., 0., 1.2, *quat, jaw], source_offset_m=[0.] * 3, yaw=0.)
