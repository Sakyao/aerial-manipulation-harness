"""Regression tests for target crop alignment and unmodified first-choice selection."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from ambench_harness.grasp_eval import ROOT, main
from ambench_harness.tools.backends.depth_grasp import plan_depth_grasp
from ambench_harness.tools.backends.ggcnn import official_candidates as ggcnn_candidates
from ambench_harness.tools.backends.grconvnet_v2 import official_candidates as grconv_candidates
from ambench_harness.tools.backends.grasp import nearest_antipodal_frame
from ambench_harness.tools.backends.planar_crop import CropWindow
from ambench_harness.tools.contracts import ToolUnavailable


@pytest.mark.parametrize(("point", "top_left"), [
    ((175, 302), (64, 191)), ((2, 3), (0, 0)), ((384, 505), (162, 284)),
])
def test_fixed_target_crop_clamps_position_without_changing_scale(point, top_left):
    target = np.zeros((386, 508), dtype=bool)
    target[point] = True
    window = CropWindow.create(target, 224, 224, "target_center")
    assert (window.row, window.col) == top_left
    assert window.target_center == point
    assert target[window.region].shape == (224, 224)
    assert window.scale == 1.
    assert window.source_pixel(0, 0) == top_left
    assert window.source_pixel(223, 223) == (top_left[0] + 223, top_left[1] + 223)
    assert window.input_mask(target)[point[0] - window.row, point[1] - window.col]
    control = CropWindow.create(target, 224, 224, "image_center")
    assert (control.row, control.col) == (81, 142)


@pytest.mark.parametrize("mode", ["image_center", "target_center"])
def test_ggcnn_uses_same_crop_transform_for_mask_and_depth_and_preserves_raw_z(mode, tmp_path):
    import cv2

    shape = 480, 640
    mask = np.zeros(shape, dtype=bool)
    mask[35:52, 570:590] = True
    window = CropWindow.create(mask, 400, 300, mode)
    view = make_view(shape)
    first = (33, 253)
    quality = torch.zeros((1, 1, 300, 300))
    quality[0, 0, first[0], first[1]] = 1.
    captured = []
    yaw = .31

    def network(tensor):
        captured.append(tensor[0, 0].numpy())
        return quality, torch.full_like(quality, np.cos(2 * yaw)), torch.full_like(quality, np.sin(2 * yaw)), \
            torch.full_like(quality, .4)

    diagnostics = {}
    candidates = ggcnn_candidates(view, mask, np.ones(shape, dtype=bool), network=network, device="cpu",
                                  crop_mode=mode, diagnostics=diagnostics, trace_dir=tmp_path)
    resize = cv2.resize(view.depth[window.region].astype(np.float32), (300, 300))
    np.testing.assert_allclose(captured[0], resize - resize.mean(), atol=2e-7)
    pixel = window.source_pixel(*first)
    assert diagnostics["first_image_rc"] == list(pixel)
    assert window.input_mask(mask)[first] == mask[pixel]
    assert diagnostics["predicted_width_image_px"] == pytest.approx(80.)
    path = tmp_path / diagnostics["artifacts"]
    assert (path / "crop_and_first_grasp.png").is_file()
    assert (path / "quality.png").is_file()
    np.testing.assert_array_equal(np.asarray(Image.open(path / "crop_rgb.png")), view.rgb[window.region])
    with np.load(path / "network_arrays.npz") as arrays:
        np.testing.assert_array_equal(arrays["network_input"][0], captured[0])
        np.testing.assert_array_equal(arrays["network_mask"], window.input_mask(mask))
    if mode == "image_center":
        assert candidates == []
        assert diagnostics["rejected"] == "first_candidate_off_target"
    else:
        assert window.col == 240 and window.row == 0  # flush with two image edges
        assert mask[pixel]
        assert_projection(candidates[0], view, pixel, yaw, 80., 0.)


class ArrayImage:
    """Minimal version of the upstream single-channel/RGB crop and normalization interface."""

    def __init__(self, array):
        self.img = array

    def crop(self, *, top_left, bottom_right):
        self.img = self.img[top_left[0]:bottom_right[0], top_left[1]:bottom_right[1]]

    def normalise(self):
        self.img = self.img.astype(np.float32) / 255.
        self.img -= self.img.mean()


@pytest.mark.parametrize("off_target", [False, True])
@pytest.mark.parametrize("depth_offset", [0., .04])
def test_grconvnet_keeps_aligned_rgbd_and_first_candidate_for_either_projection(off_target, depth_offset):
    shape = 310, 400
    view = make_view(shape)
    mask = np.zeros(shape, dtype=bool)
    mask[265:285, 300:322] = True
    window = CropWindow.create(mask, 224, 224, "target_center")
    on_target = (275 - window.row, 310 - window.col)
    first = (1, 1) if off_target else on_target
    yaw = .43
    captured = []
    quality = np.full((224, 224), .8)
    angle = np.full_like(quality, yaw)
    widths = np.full_like(quality, 45.)

    def predict(tensor):
        captured.append(tensor[0].numpy())
        return dict(zip(("pos", "cos", "sin", "width"), (quality, angle, None, widths)))

    def detect(*_):
        return [SimpleNamespace(center=first, angle=yaw), SimpleNamespace(center=on_target, angle=yaw)]

    diagnostics = {}
    candidates = grconv_candidates(
        view, mask, np.ones(shape, dtype=bool), network=SimpleNamespace(predict=predict), device="cpu",
        image_type=ArrayImage, post_process=lambda q, a, _, w: (q, a, w),
        detect_grasps=detect, crop_mode="target_center", diagnostics=diagnostics,
        projection_depth_offset=depth_offset,
    )
    depth, rgb = view.depth[window.region].astype(np.float32) / 255, view.rgb[window.region].astype(np.float32) / 255
    np.testing.assert_array_equal(captured[0][0], depth - depth.mean())
    np.testing.assert_array_equal(captured[0][1:], (rgb - rgb.mean()).transpose(2, 0, 1))
    assert diagnostics["first_target_owned"] is not off_target
    if off_target:
        assert candidates == []  # Do not promote the second, on-target grasp.
        assert diagnostics["rejected"] == "first_candidate_off_target"
    else:
        assert_projection(candidates[0], view, (275, 310), yaw, 45., depth_offset)


def make_view(shape):
    row, col = np.indices(shape)
    return SimpleNamespace(
        depth=.4 + .0002 * row + .0004 * col,
        intrinsic=np.array([[405., 0., 191.], [0., 333., 178.], [0., 0., 1.]]),
        rgb=np.stack((row % 256, col % 256, (row + col) % 256), axis=-1).astype(np.uint8),
    )


def assert_projection(grasp, view, pixel, yaw, width_px, offset):
    row, col = pixel
    depth = view.depth[row, col]
    z = depth - offset
    np.testing.assert_allclose(grasp[:3], [(col - 191.) * z / 405., (row - 178.) * z / 333., z])
    closing = np.array([np.cos(yaw) / 405., -np.sin(yaw) / 333., 0.])
    np.testing.assert_allclose(grasp[3:12].reshape(3, 3)[:, 1], closing / np.linalg.norm(closing), atol=1e-7)
    assert grasp[13] == pytest.approx(width_px * depth * np.linalg.norm(closing))


def test_target_mode_does_not_treat_bounding_box_as_instance_mask():
    view = make_view((260, 300))
    ctx = SimpleNamespace(target_observations={"object": SimpleNamespace(view=view, mask=None)},
                          landmarks={"object": SimpleNamespace(camera="wrist", box=(0, 0, 100, 100))},
                          diagnostics={})
    with pytest.raises(ToolUnavailable, match="target_center_requires_instance_mask"):
        plan_depth_grasp({"target": "object"}, ctx, "ggcnn", None, crop_mode="target_center")
    assert ctx.diagnostics["planar_grasp"]["target_source"] == "landmark_box"


@pytest.mark.parametrize("mode", [None, "image_center"])
def test_grasp_manifest_records_effective_crop_modes(mode, capsys):
    args = ["--config", str(ROOT / "configs/ambench-lemon-grasp.json"),
            "--methods", "ggcnn", "grconvnet_v2", "--case-limit", "1", "--dry-run"]
    if mode:
        args += ["--crop-mode", mode]
    assert main(args) == 0
    manifest = json.loads(capsys.readouterr().out)
    expected = {"crop_mode": mode or "target_center", "save_crop_artifacts": True}
    assert manifest["planar_grasp_crops"] == {"ggcnn": expected, "grconvnet_v2": expected}


def test_nearest_antipodal_roll_keeps_approach_and_grasp_axis():
    view = SimpleNamespace(optical_to_local=np.eye(3))
    source = np.diag([1., -1., -1.])
    current = np.array([1., 0., 0., 0.])
    frame, diagnostics = nearest_antipodal_frame(source, view, current)
    np.testing.assert_allclose(frame, np.eye(3))
    np.testing.assert_array_equal(frame[:, 0], source[:, 0])
    np.testing.assert_array_equal(frame[:, 1], -source[:, 1])
    assert diagnostics["original_rotation_from_current_rad"] == pytest.approx(np.pi)
    assert diagnostics["selected_rotation_from_current_rad"] == pytest.approx(0.)
    assert diagnostics["antipodal_roll_flipped"]
    unchanged, same = nearest_antipodal_frame(frame, view, current)
    np.testing.assert_array_equal(unchanged, frame)
    assert not same["antipodal_roll_flipped"]
