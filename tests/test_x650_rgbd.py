"""Wrist geometry and Lab 3 buffer contract, independent of the RTX renderer."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import rgbd
from ambench_harness.x650.lift import ARM
from ambench_harness.x650.model import X650Model


def state(yaw=0.):
    return (np.array([-.1, .2, 1.6]), Rotation.from_euler("z", yaw).as_matrix(),
            np.zeros(3), np.zeros(3), ARM, [.031, .031], np.zeros(4))


@pytest.mark.parametrize("yaw", [0., .8, -1.6])
def test_wrist_uses_measured_base_and_urdf_optical_axes(yaw):
    model = X650Model("tilt")
    measured = state(yaw)
    base, rot = measured[:2]
    pose = rgbd.wrist_pose(model, measured)
    tcp = base + rot @ model.fk(ARM)["gripper_tcp_link"][:3, 3]
    np.testing.assert_allclose(rot.T @ (pose[:3, 3] - tcp), [.05741, 0., .06153], atol=1.e-7)
    np.testing.assert_allclose(rot.T @ pose[:3, 0], [0., -1., 0.], atol=1.e-7)
    np.testing.assert_allclose(rot.T @ pose[:3, 2],
                               [-np.sin(np.deg2rad(25.)), 0., -np.cos(np.deg2rad(25.))], atol=1.e-7)


class Sensor:
    def __init__(self):
        self.frame = np.zeros(1, dtype=int)
        self.data = SimpleNamespace(
            intrinsic_matrices=np.array([[[5., 0., 2.], [0., 5., 1.], [0., 0., 1.]]]),
            info=[{rgbd.SEGMENTATION: {"idToLabels": {
                "3": "/World/stock", 5: "/World/stock/mesh", 7: "/World/stock_two",
                "8": "/World/Stock", "9": "BACKGROUND"}}}],
            output={"rgb": np.full((1, 2, 4, 4), .5),
                    "distance_to_image_plane": np.array([[[.212, .35, .34, .32],
                                                          [np.nan, np.inf, 0., -.5]]])[..., None],
                    rgbd.SEGMENTATION: np.array([[[3, 5, 7, 8], [3, 5, 3, 3]]])[..., None]})

    def set_world_poses(self, position, quaternion, convention):
        assert convention == "ros"
        self.data.pos_w = position
        self.data.quat_w_ros = quaternion

    def set_world_poses_from_view(self, eye, focus):
        self.view = eye, focus

    def update(self, dt, force_recompute):
        assert dt == 0. and force_recompute
        self.frame += 1


class Sim:
    renders = 0

    def render(self):
        self.renders += 1


def test_expert_instance_captures_unfiltered_outline_without_new_exposure():
    model, sim, sensor = X650Model("tilt"), Sim(), Sensor()
    frame = rgbd.snapshot(sim, {"wrist": sensor}, model, state(), record_instance=True)
    assert frame["frame"] == sim.renders == 8
    np.testing.assert_array_equal(frame["instance"], [[1, 1, 0, 0], [1, 1, 1, 1]])
    np.testing.assert_array_equal(frame["mask"], [[1, 1, 0, 0], [0, 0, 0, 0]])
    original = rgbd.snapshot(sim, {"wrist": sensor}, model, state())
    assert "instance" not in original
    np.testing.assert_array_equal(original["mask"], frame["mask"])


def test_single_state_snapshot_keeps_only_target_depth_and_owns_buffers():
    model, sim, sensor = X650Model("tilt"), Sim(), Sensor()
    f = rgbd.snapshot(sim, {"wrist": sensor}, model, state(.4))
    assert f["frame"] == sim.renders == 8
    assert f["rgb"].dtype == np.uint8 and f["rgb"].shape == (2, 4, 3)
    assert f["depth"].shape == (2, 4) and f["depth"].dtype == np.float32
    np.testing.assert_allclose(f["camera_to_world"], rgbd.wrist_pose(model, state(.4)), atol=1.e-7)
    np.testing.assert_array_equal(f["mask"], [[True, True, False, False], [False] * 4])
    sensor.data.output["distance_to_image_plane"][:] = 10.
    sensor.data.intrinsic_matrices[:] = 0.
    assert f["depth"][0, 0] == pytest.approx(.212)
    assert f["K"][0, 0] == 5.


def test_alternate_target_empty_view_and_missing_metadata():
    sensor = Sensor()
    inputs = Sim(), {"wrist": sensor}, X650Model("quad"), state()
    sensor.data.info = sensor.data.info[0]
    alternate = rgbd.snapshot(*inputs, target="/World/Stock")
    assert alternate["mask"].sum() == 1 and alternate["mask"][0, 3]
    assert not rgbd.snapshot(*inputs, target="/World/other")["mask"].any()
    sensor.data.info = {}
    sensor.data.output.pop(rgbd.SEGMENTATION)
    assert "mask" not in rgbd.snapshot(*inputs, target=None)
    with pytest.raises(RuntimeError, match="path mapping"):
        rgbd.snapshot(*inputs)


def test_unexpected_camera_pose_rejected():
    sensor = Sensor()
    sensor.set_world_poses = lambda *a, **k: None
    sensor.data.quat_w_ros = np.array([[0., 0., 0., 1.]])
    sensor.data.pos_w = np.zeros((1, 3))
    with pytest.raises(RuntimeError, match="measured FK"):
        rgbd.snapshot(Sim(), {"wrist": sensor}, X650Model("tilt"), state())


def test_overview_at_original_tray_station():
    sensor, sim = Sensor(), Sim()
    scene = {"overview": sensor}
    rgbd.aim_overview(scene)
    np.testing.assert_allclose(sensor.view[0], [[-3.46, -2.36, 2.84]])
    np.testing.assert_allclose(sensor.view[1], [[-.12, .06, 1.18]])
    image = rgbd.overview_frame(sim, scene)
    assert sim.renders == 1
    assert image.flags.c_contiguous and image.dtype == np.uint8
    assert image.shape == (2, 4, 3) and np.all(image == 128)
