"""Rigid motion, shifted object origins and gripper thresholds for L1 diagnostics."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.unified import HZ, missions
from ambench_harness.x650.l1_diagnostics import metrics


def sample(job="A1"):
    case, = missions.suite(dict(mission="work_order", jobs=[job], seeds=[101]))
    anchor = [.03, -.02, .01]
    report = dict(seed=101, anchors={case["target"]: anchor}, objects={case["target"]: [.2, -.1, .96]})
    phases = np.repeat(["pick", "carry", "lower", "open", "retreat"], 3)
    a = np.zeros((len(phases), 17))
    a[:, 0] = np.arange(len(a))/HZ
    tool = Rotation.from_euler("y", np.linspace(0., 1., len(a))[:, None])
    obj = tool * Rotation.from_euler("z", .3)
    center = np.tile([.2, -.1, .96], (len(a), 1))
    center[1:6, 2] += .12
    a[:, 1:4] = center - obj.apply(anchor)
    a[:, 4:8] = obj.as_quat()
    a[:, 8:11] = center - tool.apply([.01, 0., .02])
    a[:, 11:15] = tool.as_quat()
    a[:, 15:] = [.023, .026]
    a[0, 15:] = a[9:, 15:] = .031
    return case, report, a, phases


@pytest.mark.parametrize("job", ["K1", "A1"])
def test_measures_center_in_moving_tcp_frame(job):
    result = metrics(*sample(job))
    np.testing.assert_allclose(result["initial_center_m"], [.2, -.1, .96])
    assert result["lift"]["samples"] == 2 and not result["lift"]["v5_open_reached"]
    assert result["phases"]["pick"]["v5_open_reached"]
    assert result["phases"]["open"]["first_v5_open_s"] == pytest.approx(9/HZ)
    assert result["transport"]["max_relative_drift_mm"] == pytest.approx(0.)
    assert result["transport"]["max_relative_turn_rad"] == pytest.approx(0.)
    assert result["transport"]["min_lift_mm"] == pytest.approx(0.)
    assert result["transport"]["max_lift_mm"] == pytest.approx(120.)
    assert result["transport"]["min_gap_mm"] == pytest.approx(50.4)
    json.dumps(result, allow_nan=False)


def test_slip_at_phase_boundary_and_rotation_around_visible_center():
    case, report, a, phases = sample()
    anchor = report["anchors"][case["target"]]
    rows = phases == "lower"
    obj = Rotation.from_quat(a[rows, 4:8])
    changed = obj * Rotation.from_euler("x", .25)
    a[rows, 1:4] += obj.apply(anchor) - changed.apply(anchor) + [0., .008, 0.]
    a[rows, 4:8] = changed.as_quat()
    result = metrics(case, report, a, phases)
    assert result["phases"]["lower"]["max_relative_drift_mm"] == pytest.approx(0.)
    assert result["transport"]["max_relative_drift_mm"] == pytest.approx(8.)
    assert result["transport"]["max_relative_turn_rad"] == pytest.approx(.25)


def test_open_thresholds_use_joint_travel_and_no_lift_is_nullable():
    case, report, a, phases = sample()
    a[:3, 1:8] = a[0, 1:8]
    a[:3, 15:] = [.028, .0295]
    result = metrics(case, report, a[:3], phases[:3])
    assert result["lift"] is result["transport"] is None
    assert result["v5_open_gap_mm"] == pytest.approx(58.4)
    assert result["v5_pick_upper_gap_mm"] == pytest.approx(61.4)
    assert result["phases"]["pick"]["v5_open_reached"]
    assert not result["phases"]["pick"]["v5_pick_upper_reached"]
    json.dumps(result, allow_nan=False)
    report["anchors"][case["target"]][0] = np.nan
    with pytest.raises(ValueError, match="anchor"):
        metrics(case, report, a, phases)
