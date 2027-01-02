"""Image-only tests for depth segmentation; no flight, model or judge needed."""
from hashlib import sha256

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import cloud_execution, grasp_stage, surface_region as surface
from scripts.diagnostics import x650_stage_gate as gate


def camera():
    z = np.full((192, 192), .90, np.float32)
    z[74:116, 66:124] = .55
    return dict(depth=z, rgb=np.zeros((*z.shape, 3), np.uint8),
                K=np.array([[350., 0., 96.], [0., 350., 96.], [0., 0., 1.]]),
                camera_to_world=np.eye(4))


@pytest.mark.parametrize("raw,status", [
    ("NOT_VISIBLE", "not_visible"), ("[500,-1]", "invalid"),
    ("[000,44]", "invalid"), ("[1001,500]", "invalid"), ("None", "invalid")])
def test_no_point_never_gets_a_region(raw, status):
    packet, record = surface.predict(camera(), raw, .062)
    assert record["status"] == status and record["pixel"] is None
    assert not packet["mask"].any() and record["pixels"] == 0


@pytest.mark.parametrize("field", ["seed", "actors", "mask", "job", "goal", "success", "stage"])
def test_private_fields_fail_closed(field):
    with pytest.raises(ValueError):
        surface.predict(dict(camera(), **{field: 1}), "[500,500]", .062)


def test_measured_component_preserves_edge_samples_and_invalid_rays():
    c = camera()
    z = c["depth"]
    z[78, 90] = np.nan
    z[80, 99] = 0
    z[88, 92] = np.inf
    z[74:116, 124:138] = .71
    expected = z == .55
    copy = z.copy()
    mask = surface.segment(c, [82, 91], opening=.062)
    assert np.array_equal(expected, mask) and np.array_equal(copy, z, equal_nan=True)
    assert not surface.segment(c, [99, 80], opening=.062).any()
    assert not surface.segment(c, [-1, 110], opening=.062).any()
    assert not surface.segment(c, [155, 110], opening=.062).any()


def test_depth_edge_does_not_cut_both_pixels_or_link_diagonals():
    z = np.array([[.6, .61, .9], [.9, .9, .62]])
    got = surface._component(z, np.ones(z.shape, bool), 0, 0, .02)
    assert np.array_equal(got, [[True, True, False], [False, False, False]])
    assert not surface._component(z, np.zeros(z.shape, bool), 0, 0, .02).any()


def test_click_on_an_unbounded_surface_or_broad_clipped_blob():
    c = camera()
    c["depth"][:] = .55
    assert not surface.segment(c, [53, 100], opening=.062).any()
    c["depth"][:] = .9
    c["depth"][:45, 55:119] = .55
    mask = surface.segment(c, [88, 24], opening=.062)
    assert mask[0, 88]  # keep the image border visible to the gripper check


def test_thin_bridge_is_not_part_of_a_second_body():
    c = camera()
    z = c["depth"]
    z[94:97, 124:153] = .55
    z[80:110, 153:180] = .55
    mask = surface.segment(c, [83, 94], opening=.062)
    assert mask[87:100, 75:120].all() and not mask[:, 153:].any()
    assert (z[:, 153:] == .55).any()  # neighbour remains in obstacle returns


def test_wrist_gravity_preserved_under_world_translation_and_yaw():
    c = camera()
    first, detail = surface.predict(c, "[500,500]", .062)
    assert np.array_equal(first["mask"], c["depth"] == .55)
    assert detail["region_sha256"] == sha256(first["mask"].tobytes()).hexdigest()
    c["camera_to_world"][:3, 3] = [-19.5, 51., 85.]
    c["camera_to_world"][:3, :3] = Rotation.from_euler("z", 2.7).as_matrix()
    c["rgb"][:] = 137
    second, log = surface.predict(c, "[500,500]", .062)
    assert detail == log and np.array_equal(first["mask"], second["mask"])
    c["camera_to_world"][2, 2] = -1.
    with pytest.raises(ValueError):
        surface.segment(c, [92, 91], opening=.062)


def test_isolated_stage_never_reads_target_or_retries(monkeypatch):
    class PublicOnly(dict):
        def __getitem__(self, key):
            if key not in surface.CAMERA and key != "view":
                raise AssertionError(key)
            return super().__getitem__(key)
    packet = PublicOnly(camera(), view=np.zeros(3), mask="private")
    answer = dict(rgb_sha256=sha256(packet["rgb"].tobytes()).hexdigest(), raw="[500,500]")
    seen = []
    def top(model, frame, home, method):
        assert set(frame) == surface.CAMERA | {"mask"} and method == "stable"
        seen.append(int(frame["mask"].sum()))
        return "measured", None, "rejected"
    monkeypatch.setattr(cloud_execution, "top", top)
    for altered in (None, dict(answer, seed=1), dict(answer, rgb_sha256="wrong")):
        with pytest.raises(ValueError):
            grasp_stage.execute(None, "surface", packet, {}, {}, 0, 0, None, {}, print, answer=altered)
    out = gate.choose(None, "surface", packet, {"job":"K1"}, {}, 0, False, answer)
    assert seen == [42*58] and out["refusal"] == "rejected"
    assert out["perception"]["method"] == surface.PROTOCOL
    measured = gate.surface_measure(camera(), answer["raw"], camera()["depth"] == .55)
    assert measured["hit"] and measured["iou"] == 1.
    # Swapping truth changes the offline interpretation only.
    other = gate.surface_measure(camera(), answer["raw"], camera()["depth"] != .55)
    assert other["region_sha256"] == measured["region_sha256"]
    assert not other["hit"] and other["iou"] == 0.
    assert seen == [42*58]


def test_isolated_object_with_two_depth_levels_is_not_its_own_support():
    frame = camera()
    z = frame["depth"]
    z[74:116, 104:124] = .560
    mask = z < .60
    step = .55/350
    valid = np.isfinite(z)
    before = surface._support_filter(z, valid, frame["K"], [0, 0, -1], 84, 91, .062, step)
    assert not before[95, 115]
    region = surface._separated(z, valid, 84, 91, step, .062, 4)
    assert np.array_equal(region, mask)
    z[74:116, 104:124] = .572
    assert surface._separated(z, valid, 84, 91, step, .062, 4) is None


def test_clipped_surface_does_not_bypass_the_support_check():
    z = camera()["depth"]
    z[74:116, :66] = .55
    assert surface._separated(z, np.isfinite(z), 75, 91, .001, .062, 4) is None
