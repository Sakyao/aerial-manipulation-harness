"""Synthetic wrist observations of a convex target, with known test-only truth."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650.curved import curved_frame
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.search import search


def _view(model, centre, yaw, radii=(.034, .024, .025), offset=(.028, -.015, .40)):
    """Raycast only front intersections and the table behind them."""
    focal = 384 * 19.6 / 20.955
    k = np.array([[focal, 0., 192.], [0., focal, 192.], [0., 0., 1.]])
    frames = model.fk(arm=np.deg2rad([-55., 35., -70.]), grip=.031)
    pose = frames["wrist_camera_optical_link"].copy()
    pose[:3, 3] += centre + offset - frames["gripper_tcp_link"][:3, 3]
    eye = pose[:3, 3]
    row, col = np.indices((384, 384))
    rays = np.stack(((col - 192) / focal, (row - 192) / focal, np.ones_like(row)), axis=2)
    world = rays @ pose[:3, :3].T
    axes = Rotation.from_euler("z", yaw).as_matrix()
    source = (eye - centre) @ axes / radii
    direction = world @ axes / radii
    a = np.sum(direction**2, axis=2)
    b = direction @ source
    disc = b**2 - a * (source @ source - 1)
    hit = (-b - np.sqrt(np.maximum(0, disc))) / a
    table = (centre[2] - radii[2] - eye[2]) / world[:, :, 2]
    mask = (disc > 0) & (hit > 0) & (hit < table)
    depth = np.where(mask, hit, table).astype(np.float32)
    return (depth, mask, k, pose), eye + world[mask] * depth[mask, None]


@pytest.mark.parametrize("yaw", [0., .6, -1.4, 2.9])
def test_oblique_curved_cap_search(yaw):
    model = X650Model("tilt")
    centre = np.array([-.63, .28, 1.2])
    view, points = _view(model, centre, yaw)
    result = search(model, *view, profile="curved")
    surface = result["diagnostics"]["surface_world_m"]
    np.testing.assert_allclose(surface, centre + [0., 0., .025], atol=.0006)
    assert abs(np.sin(result["yaw"] - yaw)) < np.sin(np.deg2rad(2.))
    assert abs(result["yaw"]) <= np.pi / 2
    assert result["width"] == pytest.approx(.048, abs=.003)
    assert 0 < result["diagnostics"]["top_samples"] < len(points)


def test_noise_and_isolated_mask_errors():
    centre = np.array([-.8, 1.3, .87])
    yaw = -.87
    _, points = _view(X650Model("tilt"), centre, yaw, radii=(.042, .027, .026),
                      offset=(-.032, .025, .38))
    rng = np.random.default_rng(8)
    points += rng.normal(scale=.00025, size=points.shape)
    spikes = centre + rng.uniform(-.12, .12, (len(points) // 40, 3))
    surface, axes, count = curved_frame(np.vstack((spikes, points)), np.eye(4))
    assert count > len(points) // 2
    np.testing.assert_allclose(surface, centre + [0., 0., .026], atol=.001)
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1.e-10)
    assert np.linalg.det(axes) == pytest.approx(1.)
    assert axes[:, 1] @ [-np.sin(yaw), np.cos(yaw), 0.] > np.cos(np.deg2rad(3.))


def test_round_cap_preserves_heading():
    _, points = _view(X650Model("tilt"), np.array([.1, .2, .3]), .4, radii=(.022,) * 3)
    tcp = np.eye(4)
    tcp[:3, :3] = Rotation.from_euler("zy", [.92, .17]).as_matrix()
    _, axes, _ = curved_frame(points, tcp)
    np.testing.assert_allclose(axes[:, 0], [0., 0., -1.])
    np.testing.assert_allclose(axes[:2, 1], tcp[:2, 1] / np.linalg.norm(tcp[:2, 1]))
    tcp[:3, 1] = [0., 0., 1.]
    with pytest.raises(ValueError, match="geometry_search_invalid_tcp_heading"):
        curved_frame(points, tcp)


def test_unstable_surface_is_not_used_for_yaw():
    _, points = _view(X650Model("tilt"), np.zeros(3), -.5)
    points += np.random.default_rng(3).normal(scale=.003, size=points.shape)
    with pytest.raises(ValueError, match="geometry_search_unstable_curved_fit"):
        curved_frame(points, np.eye(4))


@pytest.mark.parametrize("mode,reason", [
    ("few", "insufficient"), ("inf", "invalid"), ("plane", "degenerate"),
    ("line", "degenerate"), ("half", "occluded"), ("hole", "occluded"),
])
def test_unsupported_curved_frames_fail_explicitly(mode, reason):
    _, points = _view(X650Model("tilt"), np.zeros(3), 0.)
    if mode == "few":
        points = points[:12]
    elif mode == "inf":
        points[2, 1] = np.inf
    elif mode == "plane":
        points[:, 2] = 1.
    elif mode == "line":
        points[:, 1] = 0.
    elif mode == "half":
        points = points[points[:, 0] <= 0]
    elif mode == "hole":
        points = points[np.linalg.norm(points[:, :2], axis=1) > .010]
    with pytest.raises(ValueError, match=f"geometry_search_{reason}_curved"):
        curved_frame(points, np.eye(4))


def test_observed_volume_still_required():
    model = X650Model("tilt")
    (depth, mask, k, pose), _ = _view(model, np.zeros(3), 0.)
    depth[~mask] = np.nan
    with pytest.raises(ValueError, match="unobserved_insertion_volume"):
        search(model, depth, mask, k, pose, profile="curved")
