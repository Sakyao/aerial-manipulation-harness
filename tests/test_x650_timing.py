from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.x650 import timing
from ambench_harness.x650.flight import FlightControl, HOME, WORK_ARM
from ambench_harness.x650.model import X650Model


def test_controller_probe_does_not_change_commands(tmp_path):
    model = X650Model("tilt")
    plant = SimpleNamespace(step=lambda *args: None)
    baseline, measured = FlightControl(plant, model), FlightControl(plant, model)
    timer = timing.StepTiming()
    for axis in (measured.controller.position, measured.controller.attitude):
        axis.timer = timer
    state = HOME, np.eye(3), np.zeros(3), np.zeros(3), WORK_ARM, [.02, .02], np.zeros(4)
    args = state, HOME + [.02, .04, .03], .02, WORK_ARM, .02
    for _ in range(4):
        a = baseline.step(*args)
        timer.reset()
        b = measured.step(*args, timer=timer)
        timer.finish()
        np.testing.assert_array_equal(a.thrust, b.thrust)
        np.testing.assert_array_equal(a.tilt, b.tilt)
    report = timer.save(tmp_path, 120, ros=False, video=False)
    rows = np.genfromtxt(tmp_path / "timing.csv", delimiter=",", names=True)
    assert len(rows) == 4 and (rows["ros_exchange_ns"] == 0).all()
    assert (rows["axis_calls_ns"] > 0).all()
    assert (rows["mpc_wrench_ns"] >= rows["axis_calls_ns"]).all()
    assert (rows["control_ns"] >= rows["mpc_wrench_ns"] + rows["allocation_ns"]).all()
    assert (rows["tick_ns"] >= rows["control_ns"] + rows["plant_step_ns"]).all()
    assert report["real_time_factor"] == pytest.approx(4 / 120 / report["wall_s"])


def test_wall_clock_not_simulation_clock(tmp_path, monkeypatch):
    times = iter([0, 1, 2, 5_000_002, 10_000_001, 11_000_001, 13_000_001])
    monkeypatch.setattr(timing, "perf_counter_ns", lambda: next(times))
    t = timing.StepTiming()
    t.reset()
    assert t.call("ros_exchange", lambda: 3) == 3
    t.finish()
    t.reset()
    t.finish()
    report = t.save(tmp_path, 120, ros=True, video=False)
    assert report["ms"]["tick"]["over_period"] == 1
    assert report["ms"]["tick"]["p50"] == pytest.approx(6.)
    assert report["ms"]["ros_exchange"]["mean"] == pytest.approx(2.5)
