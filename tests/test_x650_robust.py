"""Geometry, protocol and archive checks only. No simulated outcomes."""
import json
from itertools import product

import numpy as np
import pytest

from ambench_harness.x650 import benchmark
from ambench_harness.x650 import cloud_execution, cloud_grasp, cloud_strips as strips
from ambench_harness.x650 import grasp_safety as safety, l1, side_policy, side_trial
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.wrist_geometry import calibrated_hand
from test_x650_observed_geometry import (test_side_path_no_class_dispatch_and_exactly_one_exposure as side,
                                          test_top_path_uses_real_reference_and_single_view as top,
                                          test_whitelist_and_same_evidence_same_action as whitelist)
from side_depth import render


@pytest.fixture(scope="module")
def model():
    return X650Model("tilt")


def patch_points(begin, end, width, depth):
    z, y = np.meshgrid(np.linspace(begin, end, 151), np.linspace(-width/2, width/2, 33))
    return np.c_[np.full(y.size, depth), y.ravel(), z.ravel()]


def test_asymmetric_profile_prefers_long_parallel_band_with_both_edges(model):
    hand = calibrated_hand(model)
    points = np.vstack([patch_points(-.068, -.027, .014, .12),
                        patch_points(-.026, .038, .035, .10)])
    band = strips.parallel_band(points, .0186)
    assert band[0] == pytest.approx(.006, abs=.004)
    assert band[1] == pytest.approx(.10)
    assert strips.prefer_band(points, hand, band, free_yaw=False)
    center, cost = next(strips.proposals(points, hand, 0., band))
    assert center[1] == pytest.approx(0.) and center[2] == band[0] and cost >= 0
    for shift in ([.03, -.01, .09], [-.07, .02, -.17]):
        moved = points + shift
        offset = strips.parallel_band(moved[::-1], .0186)
        candidate, _ = next(strips.proposals(moved, hand, 0., offset))
        np.testing.assert_allclose(candidate, center+shift)


def test_no_bridge_over_unobserved_or_tapered_edges():
    a = patch_points(-.039, -.022, .04, .15)
    b = patch_points(.022, .039, .04, .15)
    assert strips.parallel_band(np.vstack((a, b)), .0186) is None
    taper = patch_points(-.05, .05, .04, .15)
    taper[:, 1] *= 1+10*taper[:, 2]
    assert strips.parallel_band(taper, .0186) is None


def test_refinement_uses_only_available_clearance_and_heading(model):
    hand = calibrated_hand(model)
    for width, expected in ((.042, False), (.058, True)):
        points = patch_points(-.05, .05, width, .2)
        band = strips.parallel_band(points, .0186)
        assert not strips.prefer_band(points, hand, band, free_yaw=False)
        assert bool(strips.prefer_band(points, hand, band, free_yaw=True)) is expected
    headings = np.array(list(strips.headings(np.pi/2, 0.)))
    assert np.max(abs(headings)) <= np.pi/2
    assert len(np.unique(np.round(headings % np.pi, 8))) == 5


def test_single_exposure_path_and_blindness_to_target_labels(model, monkeypatch):
    frame = render(model, "fruit", np.array([.44, -.009, .018]))
    with benchmark.installed():
        whitelist(frame, model, "stable")
        top(model, "stable")
        side(model, frame, "stable", monkeypatch)


def test_clipped_or_unknown_space_still_refused(model):
    frame = render(model, "fruit", np.array([.44, -.009, .018]))
    with benchmark.installed():
        for fault in ("incomplete_contour", "unknown_finger_volume"):
            obs = cloud_grasp.Observation.capture(frame)
            if fault == "incomplete_contour":
                obs.mask[0, 0] = True
            else:
                obs.depth[~obs.mask] = 0.
            with pytest.raises(safety.Refusal, match=fault):
                cloud_grasp.propose(model, obs, method="stable")
