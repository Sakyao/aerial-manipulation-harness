"""End-to-end empty-scene diagnostics, separate from any benchmark score."""
from pathlib import Path
import runpy

import numpy as np
import pytest

from ambench_harness.x650.flight import DT, HZ, HOME, STEP, FlightControl, fly
from ambench_harness.x650.model import X650Model


def test_reference_ramp_can_load_an_arrested_finger_without_a_step_change():
    model = X650Model("tilt")
    contact = .028
    control = FlightControl(None, model, slew_reference=True)
    baseline = FlightControl(None, model)
    period = DT * .20
    for _ in range(25):
        assert baseline.finger_target(contact, 0.) == pytest.approx(contact - period)
    closed = [control.finger_target(contact, 0.) for _ in range(25)]
    opened = [control.finger_target(contact, .031) for _ in range(25)]
    assert np.abs(np.diff([contact, *closed, *opened])).max() <= period + 1e-12
    assert closed[-1] == 0. and opened[-1] == .031


@pytest.mark.parametrize("variant", ["tilt", "quad"])
def test_free_flight(variant):
    pytest.importorskip("mujoco")
    from ambench_harness.x650.mujoco_plant import MujocoPlant

    model = X650Model(variant)
    plant = MujocoPlant(model, DT)
    trace, result = fly(plant, model, 6.)
    assert trace.shape == (6 * HZ, 30)
    np.testing.assert_allclose(np.diff(trace[:, 0]), DT)
    np.testing.assert_allclose(result["final_target_m"], HOME + STEP)
    assert np.max(np.linalg.norm(np.diff(trace[:, 1:4], axis=0), axis=1)) < .01
    assert result["hover_max_error_mm"] < 1
    assert result["tail_max_error_mm"] < 15
    assert result["max_roll_pitch_deg"] < 4
    assert result["final_arm_max_error_deg"] < 1
    assert result["final_finger_error_mm"] < .5


def test_watchdog_cannot_hide_failed_command(monkeypatch):
    class Stationary:
        def state(self):
            return HOME, np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3), [.01, .01], None

        def step(self, *args):
            pass

        def send_state(self, **kwargs):
            pass

        def poll_reference(self, t):
            if t < .25:
                return dict(position=HOME + STEP, velocity=np.zeros(3), yaw=0.)

    monkeypatch.setattr("ambench_harness.x650.flight.time.sleep", lambda _: None)
    _, result = fly(Stationary(), X650Model("quad"), .5, Stationary())
    assert result["ros_reference_ticks"] == 30
    assert result["hold_ticks_after_command"] == 30
    assert result["final_error_mm"] == 0.
    assert result["last_tracking_error_mm"] == pytest.approx(1000*np.linalg.norm(STEP))
    assert result["final_to_command_mm"] == pytest.approx(1000*np.linalg.norm(STEP))


def test_ros_lift_plan_uses_only_references(tmp_path):
    probe = Path(__file__).resolve().parents[1] / "scripts" / "x650_ros_probe.py"
    read = runpy.run_path(str(probe))["lift_plan"]
    header = "t,ref_x,ref_y,ref_z,ref_yaw,ref_j1,ref_j2,ref_j3,ref_finger,x,y,z\n"
    rows = [f"{i/120},0,0,1.2,0,-.4363,.4363,-1.5708,.031,10,20,30\n" for i in range(1200)]
    plan = tmp_path / "flight.csv"
    plan.write_text(header + "".join(rows))
    assert read(plan)[0] == [0., 0., 0., 1.2, 0., -.4363, .4363, -1.5708, .031]
    rows[80] = rows[81]
    plan.write_text(header + "".join(rows))
    with pytest.raises(ValueError):
        read(plan)


def test_stock_in_ros_mode_never_runs_local_trajectory(monkeypatch):
    from ambench_harness.x650 import lift

    class NoMessages:
        def state(self):
            return HOME, np.eye(3), np.zeros(3), np.zeros(3), lift.ARM, [.031, .031], np.zeros(4)

        def stock_position(self):
            return lift.CENTER

        def step(self, command, arm_target, grip):
            np.testing.assert_allclose(arm_target, lift.ARM)
            assert grip == pytest.approx(.031)

        def send_state(self, **kwargs):
            pass

        def poll_reference(self, t):
            return None

    monkeypatch.setattr("ambench_harness.x650.flight.time.sleep", lambda _: None)
    monkeypatch.setattr(lift, "reference", lambda *_: pytest.fail("unexpected local commands"))
    a, summary = fly(NoMessages(), X650Model("tilt"), 1.1, NoMessages(), lift_trace=[])
    assert summary["ros_reference_ticks"] == 0
    assert np.all(a[:, 4:7] == HOME)
