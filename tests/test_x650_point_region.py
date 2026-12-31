"""Independent, synthetic L1 point prompts. No archive or model inference required."""

import numpy as np
import pytest

from ambench_harness.x650.point_region import segment


def _scene():
    """Two separate objects, same colour, on a tilted tabletop."""
    rgb = np.zeros((112, 160, 3), np.uint8)
    k = np.array([[210., 0., 75.], [0., 195., 63.], [0., 0., 1.]])
    y, x = np.indices(rgb.shape[:2])
    table = 1. / (2. + .3*(x - 75.)/210. - .5*(y - 63.)/195.)
    depth = table.astype(np.float32)
    depth[35:55, 82:105] *= .9
    depth[55:66, 105:117] *= .9  # only a diagonal pixel in common
    return rgb, depth, k


def test_only_the_clicked_surface_and_no_appearance_prior():
    rgb, depth, k = _scene()
    masks = []
    for x, y in [(97, 42), (109, 60)]:
        before = [image.copy() for image in (rgb, depth, k)]
        result = segment(rgb, depth, k, np.array([x, y], dtype=np.int32))
        assert result.dtype == bool and result.shape == depth.shape and result[y, x]
        np.testing.assert_array_equal(result, segment(255-rgb, depth, k, [x, y]))
        for image, original in zip((rgb, depth, k), before):
            np.testing.assert_array_equal(image, original)
        masks.append(result)
    assert masks[0].sum() == 20*23 and masks[1].sum() == 11*12
    assert not (masks[0] & masks[1]).any()
    assert not segment(rgb, depth, k, (42, 97)).any()


@pytest.mark.parametrize("missing", [0., -1., np.nan, np.inf, -np.inf])
def test_missing_pixel_does_not_snap_to_nearest_or_bridge_missing_rays(missing):
    rgb, depth, k = _scene()
    depth[35:55, 90] = missing
    assert not segment(rgb, depth, k, (90, 45)).any()
    result = segment(rgb, depth, k, (97, 45))
    assert result.sum() == 20*14
    assert not result[:, :91].any()


def test_no_support_no_relief_or_isolated_depth_cannot_create_a_target():
    rgb, depth, k = _scene()
    for point in [(-1, 0), (160, 1), (1, 112), (83, -1)]:
        assert not segment(rgb, depth, k, point).any()
    no_support = np.zeros_like(depth)
    no_support[35:55, 82:105] = depth[35:55, 82:105]
    assert not segment(rgb, no_support, k, (97, 45)).any()
    depth.fill(.5)
    for patch in [.5, .499, .55]:
        depth[35:55, 82:105] = patch
        assert not segment(rgb, depth, k, (97, 45)).any()
    depth.fill(.5)
    depth[45, 97] = .46
    assert not segment(rgb, depth, k, (97, 45)).any()


def test_image_truncation_survives_and_an_oversized_component_is_not_cropped():
    rgb, depth, k = _scene()
    depth.fill(.5)
    depth[:20, 30:60] = .45
    clipped = segment(rgb, depth, k, (45, 7))
    assert clipped.sum() == 20*30 and clipped[0].any()
    depth[10:15, 55:] = .45
    assert not segment(rgb, depth, k, (45, 7)).any()


@pytest.mark.parametrize("bad", [
    (None, 2), (True, 3), (2, np.bool_(True)), 1., (42., 10), [1], [1, 2, 3], "12",
])
def test_requires_integer_xy(bad):
    with pytest.raises(ValueError, match="pixel_xy"):
        segment(*_scene(), bad)


def test_reject_malformed_images_and_calibration():
    rgb, depth, k = _scene()
    for image in [rgb[..., 0], rgb[:-1], rgb.astype(float), rgb.astype(bool)]:
        with pytest.raises(ValueError, match="rgb"):
            segment(image, depth, k, (97, 45))
    for z in [depth[..., None], depth.astype(int), depth.astype(complex), depth[:0]]:
        with pytest.raises(ValueError, match="depth"):
            segment(rgb, z, k, (97, 45))
    for mat in [k[:2], k.T, k.astype(str), -k, k * np.nan, np.diag([0, 1, 1])]:
        with pytest.raises(ValueError, match="K"):
            segment(rgb, depth, mat, (97, 45))


@pytest.mark.parametrize("blocker", [False, True])
def test_segment_to_feedback_keeps_non_target_obstacles(blocker):
    from ambench_harness.x650 import feedback_observation
    from ambench_harness.x650.model import X650Model
    from test_x650_search import render

    model = X650Model("tilt")
    depth, expected, k, pose = render(model, np.zeros(3), .3, [0., 0., .4], blocker=blocker)
    rgb = np.zeros((*depth.shape, 3), np.uint8)
    region = segment(rgb, depth, k, (192, 76))
    assert region.sum() > .98 * expected.sum() and not np.any(region & ~expected)
    # Only the downstream calibrated grasp planner sees camera_to_world.
    frame = dict(depth=depth, K=k, camera_to_world=pose, mask=region)
    _, proposal, reason = feedback_observation.evaluate(model, frame)
    if blocker:
        assert proposal is None and reason.startswith("geometry_search_confirmed_collision")
    else:
        assert proposal is not None and reason is None
