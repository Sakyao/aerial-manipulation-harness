"""Synthetic depth and numerical reference checks. No physics or simulator."""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import cloud_grasp as g, cloud_execution as execution, grasp_safety as gate
from ambench_harness.x650 import delivery, side_plan, side_policy, side_vision, side_yaw, lamp_vision
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.targets import base_for_pad_center
from test_x650_search import render as overhead
from test_x650_side_vision import render as lateral


@pytest.fixture(scope="module")
def model():
    return X650Model("tilt")


@pytest.fixture(scope="module")
def frame(model):
    return lateral(model, "fruit", np.array([.44, -.009, .018]))


def same(first, second):
    np.testing.assert_allclose(first["center"], second["center"], atol=1.e-9)
    assert first["yaw"] == pytest.approx(second["yaw"])
    assert first["width"] == pytest.approx(second["width"])
    assert first["diagnostics"] == second["diagnostics"]


@pytest.mark.parametrize("strategy", g.POLICIES)
def test_whitelist_and_same_evidence_same_action(frame, model, strategy):
    class Trap(dict):
        def __getitem__(self, key):
            assert key in g.INPUTS
            return super().__getitem__(key)

        def get(self, *args):
            pytest.fail("No optional hints")

    def pick(**extra):
        return g.propose(model, g.Observation.capture(Trap(frame, **extra)), method=strategy)

    a = pick(job="K1", target="can", shape="flat", seed=1, center=[93, 51, -102], success=False)
    b = pick(job="I3", target="old_lamp", operation="unseat", width=.044, rgb=None, success=True)
    same(a, b)
    assert a["diagnostics"]["support_source"] == "measured_bilateral"
    assert a["diagnostics"]["rule"] == gate.RULE


def test_organized_or_unordered_points_and_nearest_depth(model, frame):
    obs = g.Observation.capture(frame)
    y, x = np.indices(obs.depth.shape)
    rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(obs.K).T
    xyz = obs.depth[..., None]*rays
    flat = xyz.reshape(-1, 3)[::-1]
    for points in (xyz, np.vstack((2*flat, flat, [0, 0, -1], [np.nan, 2, 1]))):
        z = g.Observation.from_points(points, obs.mask, obs.K, obs.camera_to_world)
        np.testing.assert_array_equal(z.depth, obs.depth)
        same(g.propose(model, obs), g.propose(model, z))


@pytest.mark.parametrize("fault,reason", [("empty","no_target"), ("mask", "binary"),
    ("intrinsic","intrinsics"), ("pose","camera_pose"), ("holes","insufficient_target_depth"),
    ("edge","incomplete_contour"), ("unseen","unknown_finger_volume")])
def test_invalid_or_unobserved_never_falls_back_to_expert(model, frame, fault, reason):
    a = g.Observation.capture(frame)
    if fault == "empty":
        a.mask[:] = False
    elif fault == "mask":
        a = replace(a, mask=a.mask.astype(float)*.4)
    elif fault == "intrinsic":
        a.K[0,0] = 0
    elif fault == "pose":
        a.camera_to_world[2, :3] *= -1
    elif fault == "holes":
        a.depth[a.mask] = np.nan
    elif fault == "edge":
        a.mask[0, 0] = True
    else:
        a.depth[~a.mask] = 0
    for strategy in g.POLICIES:
        with pytest.raises(ValueError, match=reason):
            g.propose(model, a, method=strategy)


def test_single_side_or_missing_patch_rejected(model, frame):
    scene = g.measure(model, g.Observation.capture(frame))
    gap = gate.capture_region(scene.hand)
    band = np.c_[np.linspace(-.005, .005, 20), np.full(20, .018), np.zeros(20)]
    for pts in (band, np.vstack((band, band[:1] * -1))):
        with pytest.raises(gate.Refusal, match="no_opposing_support"):
            gate._support(pts, gap, scene.hand)


@pytest.mark.parametrize("strategy", g.POLICIES)
def test_obstacle_in_closure_or_between_steps(model, frame, strategy):
    scene = g.measure(model, g.Observation.capture(frame))
    grasp = next(g.candidates(scene, method=strategy, reference_yaw=0.))
    point = grasp["center"]
    with pytest.raises(gate.Refusal, match="obstacle_in_closure"):
        gate.check_pose(scene, point, np.eye(3), scene.target-point, np.array([[.0,.01,0.]]))
    # Both end poses miss this point. The moving finger intersects it.
    path = np.array([[.0,0.,0.],[.25,0.,0.]])
    obstacle = np.array([[.125,.035,0.]])
    boxes = gate.tool_boxes(scene.hand)
    assert all(not gate._hits(obstacle-p, boxes) for p in path)
    with pytest.raises(gate.Refusal, match="obstacle_in_sweep"):
        gate.validate_motion(replace(scene, obstacles=obstacle), path, np.stack([np.eye(3)]*2), 2)


def test_turning_wrist_and_changed_contact_cannot_skip_gate(model, frame):
    scene = g.measure(model, g.Observation.capture(frame))
    pose = np.zeros((2,3))
    r = Rotation.from_euler("z", [[0.], [np.pi/2]]).as_matrix()
    contact = np.array([[.0, .035, .0]]) @ Rotation.from_euler("z", np.pi/4).as_matrix().T
    with pytest.raises(gate.Refusal, match="obstacle_in_sweep"):
        gate.validate_motion(replace(scene, obstacles=contact), pose, r, 2)
    with pytest.raises(gate.Refusal, match="command_changed_grasp"):
        gate.validate_motion(scene, pose, r, 1, contact_center=np.ones(3), contact_axes=r[1])


@pytest.mark.parametrize("strategy", g.POLICIES)
def test_top_path_uses_real_reference_and_single_view(model, strategy):
    center = np.array([0., 0., .96])
    delta = np.array([-.01, .01, .38])
    view = dict(zip(g.INPUTS, overhead(model, center, .2, delta)))
    home = base_for_pad_center(model, center+delta, arm=delivery.ARM, yaw=0.)
    policy = execution.TopPolicy(home, strategy)
    profile, decision, error = policy.evaluate(model, view)
    assert error is None and profile == "measured"
    path = decision["diagnostics"]["path"]
    assert path["checked_segments"] == delivery.HZ * delivery.BOUNDS[0]
    assert path["checked"] == ["alignment", "entry", "closure", "extraction"]
    with pytest.raises(ValueError, match="one exposure"):
        policy.evaluate(model, view, previous=view)


@pytest.mark.parametrize("strategy", g.POLICIES)
def test_side_path_no_class_dispatch_and_exactly_one_exposure(model, frame, strategy, monkeypatch):
    for mod, key in [(side_vision, "evaluate"), (side_yaw, "evaluate"), (lamp_vision, "evaluate"),
                     (side_plan, "nominal_pick")]:
        monkeypatch.setattr(mod, key, Mock(side_effect=AssertionError("legacy path")))
    # A synthetic station and target with no class, role or work-order ID.
    monkeypatch.setattr(side_plan, "station", lambda *args: np.zeros(3))
    monkeypatch.setattr(side_plan, "targets", lambda *args: ["unlabelled"])

    def reference(case, view, point, index, *, yaw, pickup):
        return pickup.finish()

    monkeypatch.setattr(side_plan, "transfer", reference)
    for bad in (False, True):
        record, moves = {}, []
        obs = dict(frame, mask=np.zeros_like(frame["mask"])) if bad else frame
        capture = Mock(return_value=(obs, record))
        _, reason = side_policy.cycle(model, {"axis": [-1., 0., 0.]}, {}, 0, strategy, moves.append, capture)
        capture.assert_called_once_with(0, "unlabelled", False)
        assert len(moves) == 1
        if bad:
            assert "no_target" in reason and "decision" not in record
            assert np.all(moves[0].grip == side_plan.OPEN)
        else:
            assert reason is None and record["decision"]["diagnostics"]["path"]["rule"] == gate.RULE
            assert (moves[0].grip == side_plan.CLOSE).any()


def test_pickup_prefix_cannot_depend_on_lamp_or_shelf_scripts(monkeypatch):
    from ambench_harness.x650 import benchmark_v5 as v5, side_trial
    for entry in ("_historical_side_pick", "_historical_lamp_pick", "nominal_pick"):
        monkeypatch.setattr(side_plan, entry, Mock(side_effect=AssertionError(entry)))
    # Two work orders can ask for the same physical motion in unrelated scenes.
    # Give each pair the identical reference start and measured contact pose.
    for jobs, xyz, axis in (
        ([("K2", 0), ("K3", 0), ("I1", 0), ("I2", 0), ("I3", 1)],
         [2.31, -1.33, 1.46], [0., 0., 1.]),
        ([("A2", 0), ("A3", 0), ("A3", 1), ("A3", 2), ("I3", 0)],
         [1.50, -.18, 1.3], [-1., 0., 0.]),
    ):
        point = np.array(xyz)
        view = point - [.36, 0., 0.]
        decision = dict(center=point, yaw=0.)
        expected = execution.side_pickup(view, decision, axis).finish()
        for job, index in jobs:
            with v5.scene(job, "geometry"):
                case = side_trial.make_case(job, 1301)
                outward = side_plan.withdrawal_direction(case, index)
                np.testing.assert_array_equal(outward, axis)
                prefix = execution.side_pickup(view, decision, outward)
                actual = side_plan.transfer(case, view, point, index, pickup=prefix)
                pick = actual.phases == "pick"
                for key in ("tcp", "heading", "grip", "segments"):
                    np.testing.assert_array_equal(getattr(actual, key)[pick], getattr(expected, key))
                assert "unload" not in actual.segments


@pytest.mark.parametrize("axis", [[0., 0., 2.], [0., 0., 0.], [np.nan, 0., 0.]])
def test_withdrawal_command_is_a_direction_not_an_overridable_distance(axis):
    with pytest.raises(ValueError, match="unit withdrawal"):
        execution.side_pickup(np.zeros(3), dict(center=np.ones(3), yaw=0.), axis)
