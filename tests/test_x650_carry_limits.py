import numpy as np
import pytest

from ambench_harness.x650 import carry_limits as carry
from ambench_harness.x650 import delivery, recover_protocol as p, transfer_recovery
from scripts import x650_agent_trial as agent


def _plan(distance=1.114):
    t = np.arange(delivery.TICKS) / p.HZ
    phase = np.searchsorted(delivery.BOUNDS, t, side="right")
    pos = np.zeros((len(t), 3))
    pos[:, 2] = 1.1 - .12*delivery._blend(t, 32.25, 34.5)
    pos[:, 1] = distance * delivery._blend(t, delivery.BOUNDS[0], 31.75)
    return t, phase, pos, np.gradient(pos, 1/p.HZ, axis=0), t*.01, t*0


@pytest.mark.parametrize("job,condition,change", [
    ("K1", "short", [0., -.26]), ("I1", "lateral", [.26, 0.]),
    ("A1", "lateral", [.26, 0.]), ("K1", "nominal", [0., 0.]),
    ("A1", "nominal", [0., 0.]), ("I1", "nominal", [0., 0.])])
def test_same_integrated_carry_clock(job, condition, change):
    plan = _plan()
    original = p.path(plan, "nominal")
    delta = np.array([-.24, .18])
    with agent._context(job):
        actual = agent.runner.protocol.path(plan, condition, delta)
        base = agent.runner.protocol.path(plan, condition)
    assert p.path is carry._base_path
    for i, v in enumerate(actual):
        np.testing.assert_array_equal(v[:p.START], original[i][:p.START])
        if i in (0, 1, 4, 5):
            np.testing.assert_array_equal(v, original[i])
    np.testing.assert_array_equal(actual[2][:p.HANDOFF+1], base[2][:p.HANDOFF+1])
    np.testing.assert_allclose(actual[2][p.HANDOFF, :2], original[2][p.HANDOFF, :2] + change)
    after = slice(p.HANDOFF+p.EXTRA, None)
    np.testing.assert_allclose(actual[2][after], original[2][after] + np.r_[change+delta, 0.])
    window = slice(p.START, p.HANDOFF+p.EXTRA)
    np.testing.assert_allclose(actual[3][window], np.gradient(actual[2], 1/p.HZ, axis=0)[window])
    assert np.max(np.linalg.norm(actual[3][window], axis=1)) <= .15


def test_overrun_and_invalid_inputs_stay_rejected():
    with pytest.raises(ValueError, match="150 mm/s"):
        transfer_recovery.path(_plan(), "lateral")
    with pytest.raises(ValueError, match="150 mm/s"):
        carry.path(_plan(1.7), "nominal")
    with pytest.raises(ValueError):
        carry.path(_plan(), "nominal", [.301, 0.])
    with pytest.raises(ValueError):
        carry.path(_plan(), "unknown")


def test_position_ramp_is_monotone_symmetric_and_stops():
    u = np.linspace(0., 1., 4097)
    value = carry._progress(u)
    assert value[0] == 0 and value[-1] == 1 and np.all(np.diff(value) > 0)
    np.testing.assert_allclose(value + value[::-1], 1.)
    speed = np.gradient(value, u)
    assert max(speed[0], speed[-1]) < 2e-6 and speed.max() <= 4/3 + 1e-10
