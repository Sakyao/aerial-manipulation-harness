"""Geometry checks only. Nothing here exercises the simulator or scores a mission."""
import json

import numpy as np
import pytest

from ambench_harness.unified import missions
from ambench_harness.x650 import side_reach as reach
from ambench_harness.x650.model import X650Model


@pytest.mark.parametrize("variant", ["tilt", "quad"])
def test_horizontal_ik_roundtrip_and_failures(variant):
    model = X650Model(variant)
    q = np.deg2rad([[-50., 70., -20.], [-65., 95., -30.], [-30., 60., -30.]])
    points = np.array([model.fk(arm=v)["gripper_tcp_link"][:3, 3] for v in q])
    np.testing.assert_allclose(reach.solve(model, points), q, atol=1.e-12)
    with pytest.raises(ValueError, match="radial reach"):
        reach.solve(model, [.78, 0., 0.])
    with pytest.raises(ValueError, match="limits"):
        reach.solve(model, [.32, 0., -.0336])
    for point in ([.50, .01, .03], [np.nan, 0., 0.], [1., 2.]):
        with pytest.raises(ValueError, match="XZ plane"):
            reach.solve(model, point)
    with pytest.raises(ValueError, match="speed"):
        reach._segment(model, points[0], points[2], np.zeros(3), .05)


def test_repeatable_lamp_and_all_fruit_centres():
    report = reach.calibrate(["lamp", "A2", "A3"], 101)
    json.dumps(report, allow_nan=False)
    assert report["evidence"] == "offline_kinematics_only"
    lamp = report["jobs"]["lamp"]
    assert lamp["base_m"] == pytest.approx([-.66821632, 0., 2.54767856])
    assert lamp["insert"]["samples"] == 241 and lamp["withdraw"]["samples"] == 361
    assert lamp["insert"]["delta_m"] == pytest.approx([.05, 0., 0.])
    assert lamp["withdraw"]["delta_m"] == pytest.approx([-.12, 0., 0.])
    assert lamp["insert"]["end_deg"] == pytest.approx([-36.13841, 43.87394, -7.73553])
    assert lamp["withdraw"]["end_deg"] == pytest.approx([-65.26752, 95.88778, -30.62026])
    assert lamp["finger_to_plane_m"] == pytest.approx(.012)
    assert lamp["rotor_to_plane_m"] == pytest.approx(.23199616)
    first, triple = (report["jobs"][job]["fruits"] for job in ("A2", "A3"))
    assert first == triple[:1] and len(triple) == 3
    assert len({tuple(row["base_m"]) for row in triple}) == 3
    for fruit in triple:
        segment = fruit["extract"]
        assert segment["delta_m"] == pytest.approx([-.14, 0., 0.])
        assert segment["base_delta_m"] == [0., 0., 0.]
        assert segment["start_deg"] == pytest.approx(lamp["insert"]["end_deg"])
        assert segment["max_fk_error_m"] < 1.e-12
        assert fruit["nearest_other_center_y_m"] >= .15
    assert reach.calibrate(["A2"], 102)["jobs"]["A2"]["fruits"][0]["center_m"] != first[0]["center_m"]


def test_kitchen_uses_real_cabinet_and_correct_exit_waypoint():
    pytest.importorskip("pxr")
    jobs = reach.calibrate(["K2", "K3"], 101)["jobs"]
    json.dumps(jobs, allow_nan=False)
    assert jobs["K2"]["initial_door_screen"] is None
    assert jobs["K3"]["initial_door_screen"]["possible_overlap"]
    assert jobs["K3"]["initial_door_screen"]["fixture"] == "Panel"
    assert jobs["K3"]["assumed_open_m"] == missions.MIN_OPEN
    for row in jobs.values():
        assert row["can_height_m"] == pytest.approx(.064)
        assert row["front_depth_m"] == pytest.approx(.065)
        assert row["withdrawal_m"] == pytest.approx(.383)
        assert row["aisle_tcp_m"][0] + row["tip_offset_m"] == pytest.approx(missions.SHELF_FRONT-.30)
        assert "radial reach" in row["fixed_base_aisle_error"]
        seg = row["segments"]
        assert seg["lift"]["delta_m"] == pytest.approx([0., 0., .14])
        assert seg["retract"]["delta_m"] == pytest.approx([-.14, 0., 0.])
        assert seg["back_away"]["base_delta_m"] == pytest.approx([-.243, 0., 0.])
        for a, b in zip(list(seg.values())[:-1], list(seg.values())[1:]):
            assert a["end_deg"] == pytest.approx(b["start_deg"])
        assert all(not r["screen"]["possible_overlap"] for r in seg.values())
    assert jobs["K2"]["segments"]["enter"]["screen"]["min_axis_gap_m"] == pytest.approx(.0031)
    assert jobs["K3"]["segments"]["enter"]["screen"]["fixture"] == "Pull"


@pytest.mark.parametrize("seed,initial", [(102, .06), (107, .12)])
def test_door_initial_position_and_shifted_reach(seed, initial):
    pytest.importorskip("pxr")
    row = reach.calibrate(["K3"], seed, shelf_raise_mm=10., shelf_back_mm=15.)["jobs"]["K3"]
    assert row["initial_open_m"] == initial and row["initial_door_screen"]["possible_overlap"]
    assert row["grasp_tcp_m"][2] - row["center_m"][2] == pytest.approx(.010)
    assert row["fixed_base_aisle_error"]
    assert min(r["screen"]["min_axis_gap_m"] for r in row["segments"].values()) > .01


def test_reject_invalid_inputs():
    for jobs, seed in [(["I2"], 101), (["lamp"], -1), (["lamp", "lamp"], 101)]:
        with pytest.raises(ValueError):
            reach.calibrate(jobs, seed)
    pytest.importorskip("pxr")
    with pytest.raises(ValueError, match="can height"):
        reach.calibrate(["K2"], 101, shelf_raise_mm=24.)
