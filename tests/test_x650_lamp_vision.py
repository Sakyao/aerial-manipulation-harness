"""Front-facing synthetic wrist images with known sub-pixel ground truth."""
import json

import numpy as np
import pytest

from ambench_harness.x650 import lamp_vision, rgbd
from ambench_harness.x650.model import X650Model

MODEL = X650Model("tilt")
POINT = np.array([.812, .413, 1.634])


def render(target=POINT, offset=(.36, 0., 0.), *, lens=True, housing=True, noise=0.):
    """Raycast the housing, diffuser, circular rim and LED caps independently."""
    arm = np.deg2rad([-50., 70., -20.])
    base = target-offset-MODEL.fk(arm)["gripper_tcp_link"][:3, 3]
    pose = rgbd.wrist_pose(MODEL, (base, np.eye(3), None, None, arm, None, None))
    f = 384*19.6/20.955
    k = np.array([[f, 0., 192.], [0., f, 192.], [0., 0., 1.]])
    v, u = np.indices((384, 384))
    rays = np.dstack(((u-192)/f, (v-192)/f, np.ones_like(u))) @ pose[:3, :3].T
    origin = pose[:3, 3]-target
    depth = np.full(u.shape, np.inf)
    if housing:
        half = np.array([.021, .022, .021])
        a, b = (-half-origin)/rays, (half-origin)/rays
        front, back = np.minimum(a, b).max(axis=2), np.maximum(a, b).min(axis=2)
        depth = np.where(front <= back, front, depth)
    if lens:
        d = origin + [.024, 0., 0.]
        a = (rays*rays).sum(axis=2)
        b = rays@d
        discriminant = b*b-a*(d@d-.019**2)
        sphere = (-b-np.sqrt(np.maximum(discriminant, 0.)))/a
        depth = np.minimum(depth, np.where(discriminant >= 0., sphere, np.inf))
        for x, radius, n in [(-.026, .021, 1), (-.040, .0023, 8)]:
            t = (x-origin[0])/rays[:, :, 0]
            points = origin+t[:, :, None]*rays
            for theta in np.arange(n)*2*np.pi/n:
                disk = .011*np.array([np.cos(theta), np.sin(theta)]) if n > 1 else np.zeros(2)
                hit = np.linalg.norm(points[:, :, 1:]-disk, axis=2) <= radius
                depth = np.minimum(depth, np.where(hit, t, np.inf))
    mask = np.isfinite(depth)
    if noise:
        rng = np.random.default_rng(9)
        depth[mask] += rng.normal(0., noise, mask.sum())
        depth[mask & (rng.random(mask.shape) < .04)] = 0.
    return dict(depth=np.where(mask, depth, .7).astype(np.float32), mask=mask, K=k, camera_to_world=pose)


@pytest.mark.parametrize("offset", [(.36, 0., 0.), (.34, .015, -.015), (.38, -.015, .015), (.46, .02, -.01)])
@pytest.mark.parametrize("noise", [0., .0005])
def test_grip_center_without_station_coordinates(offset, noise):
    frame = render(offset=offset, noise=noise)
    estimate = lamp_vision.evaluate(MODEL, frame)
    assert np.linalg.norm(estimate["center"]-POINT) < .0005
    assert estimate["yaw"] == 0. and estimate["width"] == .044
    assert not estimate["diagnostics"]["approach_checked"]
    json.dumps(estimate["diagnostics"], allow_nan=False)


def test_only_the_calibrated_transform_changes_world_coordinates():
    frame = render()
    first = lamp_vision.evaluate(MODEL, frame)
    delta = [-2.21, .139, .017]
    frame["camera_to_world"][:3, 3] += delta
    frame.update(target="unused", seed=111, rgb=None)
    second = lamp_vision.evaluate(MODEL, frame)
    np.testing.assert_allclose(second["center"]-first["center"], delta, atol=1.e-10)
    assert first["diagnostics"] == second["diagnostics"]


@pytest.mark.parametrize("bad", ["flat", "sphere_only", "no_mask", "clipped", "half", "nan", "pose", "K"])
def test_declines_incomplete_or_wrong_geometry(bad):
    frame = render(housing=bad != "sphere_only", lens=bad != "flat")
    if bad == "no_mask":
        frame["mask"][:] = False
    if bad == "clipped":
        frame["mask"][0, 180] = True
    if bad == "half":
        frame["mask"][:, :192] = False
    if bad == "nan":
        frame["depth"][frame["mask"]] = np.nan
    if bad == "pose":
        frame["camera_to_world"][1, :3] *= -1.
    if bad == "K":
        frame["K"][1, 1] = 0.
    with pytest.raises(ValueError, match="lamp_"):
        lamp_vision.evaluate(MODEL, frame)
