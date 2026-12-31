"""Reference-only and replay checks for the open-hand exit. No physics scores."""
from dataclasses import replace

import numpy as np
import pytest

from ambench_harness.x650 import benchmark_v4, check_side, shelf_v3, shelf_v4
from ambench_harness.x650 import side_plan as plan, side_policy, side_trial, side_vision
from ambench_harness.x650.model import X650Model
from test_x650_shelf_v3 import _fixture, exposure


def _route(job, seed):
    case, report = _fixture(job, seed)
    point = plan.nominal_pick(case, report, 0)
    return case, plan.transfer(case, plan.station(case, report, 0), point)


@pytest.mark.parametrize("job", shelf_v4.JOBS)
@pytest.mark.parametrize("method", ["geometry", "mask"])
def test_single_release_same_time_and_clear_vertical_exit(job, method):
    original = shelf_v3.VERSION, plan.transfer, side_trial.make_case
    hand = side_vision.calibrated_hand(X650Model("tilt"))
    for seed in range(1101, 1111):
        with shelf_v3.installed(method):
            old_case, old = _route(job, seed)
        with benchmark_v4.scene(job, method):
            case, route = _route(job, seed)
        assert (shelf_v3.VERSION, plan.transfer, side_trial.make_case) == original
        assert case == dict(old_case, version="shelf-meat-v4") and old_case["version"] == "shelf-meat-v3"
        np.testing.assert_array_equal(route.phases, old.phases)
        np.testing.assert_array_equal(route.grip, old.grip)
        np.testing.assert_array_equal(route.heading, old.heading)
        np.testing.assert_array_equal(route.tcp[:, :2], old.tcp[:, :2])
        opened = np.flatnonzero(route.phases == "open")
        i = np.flatnonzero(route.segments == "clear_lid")[0]
        assert i == opened[0]+plan.HZ//2
        assert len(opened) == 5.75*plan.HZ and np.all(route.grip[i:] == plan.OPEN)
        np.testing.assert_array_equal(route.tcp[:i+1], old.tcp[:i+1])
        np.testing.assert_array_equal(route.velocity[:i], old.velocity[:i])
        assert np.all(np.diff(route.tcp[opened, 2]) >= 0.)
        assert np.linalg.norm(route.velocity[opened], axis=1).max() < .10001
        back = route.phases == "retreat"
        np.testing.assert_allclose(route.tcp[back, 2]-old.tcp[back, 2], .085)
        bottom = min(hand.palm[0, 2], hand.fingers_open[:, 0, 2].min(), hand.wrist[0, 2])
        top = case["destination"][2]+shelf_v3.SIZE[2]
        assert route.tcp[back, 2].min()+bottom-top > .03
        assert np.count_nonzero(route.phases != "pick") < case["carry_budget_s"]*plan.HZ


def test_does_not_raise_if_the_hand_reference_closes_again():
    with shelf_v3.installed("geometry"):
        _, route = _route("K2", 1101)
    grip = route.grip.copy()
    grip[-1] = plan.CLOSE
    with pytest.raises(ValueError, match="full release"):
        shelf_v4._clear_lid(replace(route, grip=grip))


def test_route_audit_requires_the_clearance_motion(tmp_path):
    model = X650Model("tilt")
    offset, arm = plan.posture(model)
    with benchmark_v4.scene("K2", "geometry"):
        case, report = _fixture("K2")
        view = plan.start(case, report)
        frame = exposure(model, report["objects"][shelf_v3.TARGET]-view-[0., 0., .002])
        frame["camera_to_world"][:3, 3] += view
        np.savez(tmp_path/"wrist_1.npz", **frame, frame=1)
        record = dict(tick=0, target=case["target"], mask_pixels=int(frame["mask"].sum()))
        paths = []
        _, refusal = side_policy.cycle(model, case, report, 0, "adaptive", paths.append,
                                       lambda *_: (frame, record))
        assert refusal is None
        path, = paths
        side_trial.save_json(tmp_path/"observations.json", [record])
        n = len(path)
        data = dict(cycle=np.zeros(n, int), phase=path.phases, segment=path.segments,
                    reference=np.column_stack((path.tcp, path.grip)), velocity=path.velocity,
                    heading=path.heading, base_velocity=path.base(offset)[1],
                    base=np.tile(np.r_[view-offset, 0., 0., 0., 1.], (n, 1)), arm=np.tile(arm, (n, 1)))
        args = (model, case, report, data, tmp_path, "adaptive", True)
        _, refusal = check_side._verify_route(*args)
        assert refusal is None
        data["reference"][path.phases == "retreat", 2] -= shelf_v4.LIFT_M
        with pytest.raises(ValueError, match="TCP references"):
            check_side._verify_route(*args)
