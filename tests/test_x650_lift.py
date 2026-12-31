"""Isolated stock lift references and geometric diagnostic checks."""
import json

import numpy as np
import pytest

from ambench_harness.x650 import lift
from ambench_harness.x650.model import X650Model


@pytest.mark.parametrize("variant", ["quad", "tilt"])
def test_lift_targets(variant):
    model = X650Model(variant)
    tcp = model.fk(lift.ARM)["gripper_tcp_link"]
    np.testing.assert_allclose(tcp[:3, 0], [0., 0., -1.], atol=1.e-8)
    for t in (0., 1.):
        base, finger = lift.reference(t, model)
        np.testing.assert_allclose(base, [0., 0., 1.2])
        assert finger == .031
    for t in (3., 4.4, 4.9, 5.3, 7.5, 10.):
        base, finger = lift.reference(t, model)
        delta = .185 if t >= 7.5 else .005
        np.testing.assert_allclose(base + tcp[:3, 3], lift.CENTER + [0., 0., delta])
        assert finger == pytest.approx(.031 if t <= 4.4 else .012)
    assert lift.reference(4.65, model)[1] == pytest.approx(.0215)


def ideal_trace():
    t = np.arange(1200) / 120.
    xyz = np.tile(lift.CENTER, (len(t), 1))
    xyz[:, 2] += .18 * np.clip((t-5.3)/2.2, 0., 1.)
    tcp = xyz + [0., 0., .005]
    fingers = np.where(t < 4.8, .031, .0218)
    return np.column_stack((t, xyz, tcp, fingers, fingers))


def test_lift_full_hold():
    result = lift.score(ideal_trace())
    assert json.loads(json.dumps(result, allow_nan=False))["lift_passed"]
    assert result["lift_min_mm"] == pytest.approx(180.)
    assert result["lift_gap_min_mm"] == pytest.approx(45.)


@pytest.mark.parametrize("field,rows,column,delta", [
    ("lift_held", -61, 3, -.12),  # exactly 60 mm at boundary
    ("grip_matches_stock", -1, 7, -.01),
    ("tcp_near_stock", slice(-61, None), 4, .03),
    ("tcp_stock_stable", -30, 6, .008),
    ("stock_initially_settled", slice(None, 120), 3, .09),
])
def test_failed_lift(field, rows, column, delta):
    trace = ideal_trace()
    trace[rows, column] += delta
    result = lift.score(trace)
    assert not result[field] and not result["lift_passed"]


def test_lift_requires_continuous_samples():
    trace = ideal_trace()
    with pytest.raises(ValueError):
        lift.score(trace[:1000])
    with pytest.raises(ValueError):
        lift.score(np.delete(trace, -20, axis=0))
    trace[100, 4] = np.nan
    with pytest.raises(ValueError):
        lift.score(trace)
