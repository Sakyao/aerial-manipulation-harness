"""Recessed lids seen from the stock X650 oblique wrist camera."""

import numpy as np
import pytest

from ambench_harness.x650.model import X650Model
from ambench_harness.x650.search import search
from test_x650_search import render


def _lid(model, mode="clear"):
    width = .068 if mode == "wide" else .048
    depth, mask, k, pose = render(model, np.zeros(3), 0., [0., 0., .4],
                                  size=(.080, width, .048), blocker=mode == "stop")
    row, col = np.indices(depth.shape)
    rays = np.stack((col, row, np.ones_like(row)), axis=2) @ np.linalg.inv(k).T @ pose[:3, :3].T
    x, y, z = np.moveaxis(pose[:3, 3] + depth[:, :, None] * rays, 2, 0)
    # Keep a 1.5 mm raised lip and recess the central panel by 3 mm along Z.
    panel = mask & (z > .02399) & (abs(x) < .0385) & (abs(y) < width/2 - .0015)
    drop = .003 + .2 * (x[panel] + .04) if mode == "slope" else .003
    depth[panel] -= drop / rays[panel, 2]
    if mode == "unknown":
        depth[~mask] = np.nan
    if mode == "strip":
        depth[(y > .039) & ~mask] = np.nan
    return depth, mask, k, pose


@pytest.mark.parametrize("mode", ["clear", "strip"])
def test_lid_uses_recess_and_ranks_only_observed_insertions(mode):
    model = X650Model("tilt")
    view = _lid(model, mode)
    with pytest.raises(ValueError, match="no_horizontal_face"):
        search(model, *view)
    grasp = search(model, *view, profile="lid")
    detail = grasp["diagnostics"]
    checks = detail["lateral_search"]
    assert detail["surface_world_m"][2] == pytest.approx(.021, abs=.0001)
    # At the deepest insertion the rim lies above the pads. The visible
    # contact span is the 45 mm panel, not the 48 mm outer silhouette.
    assert grasp["width"] == pytest.approx(.045, abs=.001)
    assert grasp["center"][1] == pytest.approx(detail["lateral_shift_m"], abs=.0005)
    assert len(checks) > 1 and max(abs(c["shift_m"]) for c in checks) <= .005
    assert detail["insertion_m"] == max(c["depth_m"] for c in checks if c["depth_m"] is not None)
    assert any(c.get("bilateral_pairs", 0) >= 3 and c["depth_m"] == detail["insertion_m"]
               for c in detail["geometry_search"]["candidates"])
    if mode == "strip":
        assert checks[0]["depth_m"] is None and checks[0]["rejected"]["unobserved_insertion_volume"]
        assert detail["lateral_shift_m"] < 0.
    else:
        assert detail["lateral_shift_m"] == 0.


@pytest.mark.parametrize("mode,reason", [
    ("wide", "open_gripper_collision"), ("stop", "collision"),
    ("unknown", "unobserved_insertion_volume"), ("slope", "no_horizontal_face"),
])
def test_lid_rejects_unsafe_or_unsupported_views(mode, reason):
    model = X650Model("tilt")
    with pytest.raises(ValueError, match=reason):
        search(model, *_lid(model, mode), profile="lid")
