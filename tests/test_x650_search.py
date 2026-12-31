"""Raycast a tabletop scene, including the stock's sidewalls and wrist offset."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.unified.missions import suite
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.search import calibrated_hand, search


def render(model, center, yaw, offset, *, size=(.072, .045, .048), blocker=False):
    # Same square pinhole as the X650 wrist simulation.
    focal = 384 * 19.6 / 20.955
    k = np.array([[focal, 0., 192.], [0., focal, 192.], [0., 0., 1.]])
    frames = model.fk(arm=np.deg2rad([-55., 35., -70.]), grip=.031)
    pose = frames["wrist_camera_optical_link"].copy()
    pose[:3, 3] += np.add(center, offset) - frames["gripper_tcp_link"][:3, 3]
    camera = pose[:3, 3]
    rows, cols = np.indices((384, 384))
    rays = np.stack(((cols - k[0, 2])/focal, (rows - k[1, 2])/focal, np.ones_like(rows)), axis=2)
    world = rays @ pose[:3, :3].T
    table = (center[2] - size[2]/2 - camera[2])/world[:, :, 2]
    rotation = Rotation.from_euler("z", yaw).as_matrix()

    def box(xyz, lengths):
        eye = (camera - center) @ rotation - xyz
        direction = world @ rotation
        half = np.asarray(lengths)/2
        a, b = (-half - eye)/direction, (half - eye)/direction
        near, far = np.minimum(a, b).max(axis=2), np.maximum(a, b).min(axis=2)
        return np.where((near > 0) & (near < far), near, np.inf)

    stock = box(np.zeros(3), size)
    if blocker:
        # A raised stop alongside the short edge intersects one open finger.
        table = np.minimum(table, box([0., .035, .016], [.05, .010, .08]))
    return np.minimum(stock, table).astype(np.float32), stock < table, k, pose


@pytest.mark.parametrize("variant", ["quad", "tilt"])
def test_pad_calibration(variant):
    model = X650Model(variant)
    hand = calibrated_hand(model)
    assert hand.aperture(-1.) == pytest.approx(.0014)
    assert hand.aperture(1.) == pytest.approx(.0634)
    np.testing.assert_allclose(hand.tip_offset, [.018, 0., 0.])
    np.testing.assert_allclose(hand.fingers_open[0, 0], [-.036, -.0377, -.0093])
    assert hand.wrist[1, 2] > .08  # includes the rotated wrist camera housing
    assert hand.center == pytest.approx(0.)


@pytest.mark.parametrize("seed", range(101, 111))
def test_i1_metric_pose_from_oblique_depth(seed):
    model = X650Model("tilt")
    case, = suite(dict(mission="work_order", jobs=["I1"], seeds=[seed]))
    x, y, support, degrees = case["layout"]["stock"]
    center = np.array([x, y, support + .024])
    yaw = np.deg2rad(degrees)
    depth, mask, k, pose = render(model, center, yaw, case["tool_offset_m"])
    result = search(model, depth, mask, k, pose)
    assert result["width"] == pytest.approx(.045, abs=.003)
    assert abs(result["yaw"]) <= np.pi/2
    assert abs(np.sin(result["yaw"]-yaw)) < np.sin(np.deg2rad(3.))
    np.testing.assert_allclose(result["center"][:2], center[:2], atol=.001)
    assert center[2] < result["center"][2] < center[2]+.017
    diag = result["diagnostics"]
    assert diag["geometry_search"]["insertion_ranking"] == "deepest"
    assert diag["insertion_m"] == max(p["depth_m"] for p in diag["geometry_search"]["candidates"]
                                      if "rejected" not in p)
    json.dumps(diag, allow_nan=False)


@pytest.mark.parametrize("mode", ["stop", "wide", "missing", "unobserved", "truncated"])
def test_no_fallback_on_unsafe_or_missing_depth(mode):
    model = X650Model("tilt")
    size = (.072, .068, .048) if mode == "wide" else (.072, .045, .048)
    depth, mask, k, pose = render(model, [-.5, .2, 1.], 0., [0., 0., .4], size=size,
                                  blocker=mode == "stop")
    if mode == "unobserved":
        depth[~mask] = np.nan
    if mode == "missing":
        depth[mask] = np.nan
    if mode == "truncated":
        mask[0, 180] = True
    reason = dict(stop="collision", wide="collision", missing="no_target_depth",
                  unobserved="unobserved_insertion_volume", truncated="truncated_target")
    with pytest.raises(ValueError, match=reason[mode]):
        search(model, depth, mask, k, pose)
