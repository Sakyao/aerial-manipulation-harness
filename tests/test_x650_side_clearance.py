"""Measured FK and primitive-distance checks. No simulated task claims."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import high_lamp, side_clearance as audit
from ambench_harness.x650.model import X650Model


def _states(n=3):
    return dict(t=np.arange(n)/120, base=np.tile([0., 0., 0., 0., 0., 0., 1.], (n, 1)),
                arm=np.zeros((n, 3)), tilt=np.zeros((n, 4)), fingers=np.zeros((n, 2)),
                phase=np.repeat("pick", n), segment=np.repeat("align", n), cycle=np.zeros(n, int))


def _box(name, group, xyz, half=(.01, .01, .01), angle=0.):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", angle).as_matrix()
    T[:3, 3] = xyz
    return audit.Shape(name, group, "box", np.array(half), T)


def test_batched_fk_keeps_both_finger_encoders_tilt_and_floating_base():
    model = X650Model("tilt")
    a = _states()
    a["base"][1] = np.r_[[.36, .17, 1.12], Rotation.from_euler("xyz", [.2, .1, .4]).as_quat()]
    a["tilt"][1] = [.20, -.25, .15, -.17]
    a["arm"][1] = [-.4, .7, -.3]
    a["fingers"][1] = [.021, .008]
    frames = audit._links(model, a)
    root = audit._pose(a, "base")[1]
    for link, actual in frames.items():
        travel = .008 if link == "gripper_finger_right" else .021
        expected = model.fk(a["arm"][1], grip=travel, tilt=a["tilt"][1])[link]
        np.testing.assert_allclose(actual[1], root @ expected, atol=1.e-12)
    parts = list(audit._robot(model, frames))
    assert len(parts) == 21
    assert sum(p.group == "rotor" for p in parts) == 4


def test_cylinder_bound_tracks_tilt():
    T = np.stack([np.eye(4), np.eye(4)])
    T[1, :3, :3] = Rotation.from_euler("y", np.pi/2).as_matrix()
    rotor = audit.Shape("rotor", "rotor", "cylinder", np.array([.1905, .004]), T)
    _, half = rotor.bounds()
    np.testing.assert_allclose(half, [[.1905, .1905, .004], [.004, .1905, .1905]], atol=1.e-10)


def test_obb_narrow_phase_clears_overlapping_bounds():
    pytest.importorskip("mujoco")
    a = _box("a", "finger", [0., 0., 0.], [.10, .01, .01], np.pi/4)
    b = _box("b", "static", [-.03, .03, 0.], [.10, .01, .01], np.pi/4)
    assert np.max(np.abs(a.bounds()[0]-b.bounds()[0])-a.bounds()[1]-b.bounds()[1]) < 0.
    assert audit._query([a, b])(0, 1, 0) == pytest.approx(.03*np.sqrt(2)-.02, abs=1.e-8)


def test_cylinder_is_not_replaced_with_sphere_or_capsule():
    pytest.importorskip("mujoco")
    rotor = audit.Shape("rotor", "rotor", "cylinder", np.array([.1905, .004]), np.eye(4))
    above = _box("top", "static", [0., 0., .024])
    beside = _box("side", "static", [.2055, 0., 0.])
    d = audit._query([rotor, above, beside])
    assert d(0, 1, 0) == pytest.approx(.010, abs=1.e-7)
    assert d(0, 2, 0) == pytest.approx(.005, abs=1.e-7)


def test_only_left_finger_push_against_handle_is_expected():
    pytest.importorskip("mujoco")
    a = _states()
    a.update(phase=np.array(["access"]*3), segment=np.array(["push", "clear_door", "clear_door"]))
    left = _box("gripper_finger_left", "finger", [0., 0., 0.])
    left.pose = np.tile(left.pose, (3, 1, 1))
    pull = _box(audit.PULL, "door", [.018, 0., 0.])
    pull.pose = np.tile(pull.pose, (3, 1, 1))
    pull.pose[:, 0, 3] = [.018, .023, .019]
    report = audit._scan([left], [pull], a)
    assert report["minima"]["intended_push"]["distance_m"] == pytest.approx(-.002)
    assert report["minimum_non_push"]["distance_m"] == pytest.approx(-.001)
    assert report["minimum_non_push"]["tick"] == 2
    assert len(report["nonpositive_pairs"]) == 2
    for name, path in [("gripper_finger_right", audit.PULL), ("gripper_finger_left", audit.DOOR+"/Panel")]:
        left.name, pull.name = name, path
        assert "intended_push" not in audit._scan([left], [pull], a)["minima"]


def test_door_uses_measured_panel_pose_even_when_initial_opening_differs():
    pytest.importorskip("pxr")
    from ambench_harness.x650.side_trial import make_case
    case = dict(make_case("K3", 101), platform="x650_tilt")
    report = dict(seed=101, receiver=case["receiver"], family=case["family"],
                  destination=case["destination"], objects={case["target"]: case["layout"]["cabinet_can"][:3]})
    a = _states(2)
    a["SlidingDoor"] = a["base"].copy()
    a["SlidingDoor"][:, :3] = [[2.2, -1.3, 1.6], [2.2, -.9, 1.6]]
    a["SlidingDoor"][1, 3:] = Rotation.from_euler("z", np.pi/2).as_quat()
    fixtures = list(audit._fixtures(audit._stage(case, report), case, a))
    pull = next(p for p in fixtures if p.name == audit.PULL)
    np.testing.assert_allclose(pull.pose[:, :3, 3], [[2.145, -1.475, 1.6], [2.375, -.955, 1.6]])


def test_fruit_obb_uses_anchor_and_nominal_to_current_rotation():
    name = "/World/lemon_4"
    report = dict(objects={name: [0., 0., 0.]}, anchors={name: [.01, 0., .02]},
                  rotations={name: [np.sqrt(.5), 0., 0., np.sqrt(.5)]},
                  support_vertices={name: [[0., 0., 0.], [.06, 0., 0.], [0., .02, 0.], [0., 0., .04]]})
    a = _states(2)
    a["lemon_4"] = a["base"].copy()
    case = dict(job="A3", targets=[], protected_fruit=[name])
    fruit, = audit._protected(case, report, a)
    center, half = fruit.bounds()
    np.testing.assert_allclose(center[0], [.02, -.03, .04])
    np.testing.assert_allclose(half[0], [.01, .03, .02])


def test_broad_phase_retains_nearest_and_every_intersection():
    pytest.importorskip("mujoco")
    a = _states(90)
    rng = np.random.default_rng(55)
    parts = []
    for i in range(7):
        part = _box(str(i), "arm" if i < 2 else "static", rng.normal(0, .08, 3), [.025, .02, .017])
        if i < 2:
            part.pose = np.tile(part.pose, (90, 1, 1))
            part.pose[:, :3, :3] = Rotation.random(90, random_state=rng).as_matrix()
            part.pose[:, :3, 3] = rng.normal(0, .07, (90, 3))
        parts.append(part)
    parts[0].kind, parts[0].size = "cylinder", np.array([.02, .045])
    distance = audit._query(parts)
    all_distances = [distance(i, j, t) for i in range(2) for j in range(2, 7) for t in range(90)]
    summary = audit._scan(parts[:2], parts[2:], a)
    assert summary["minimum_non_push"]["distance_m"] == pytest.approx(min(all_distances))
    assert sum(row["samples"] for row in summary["nonpositive_pairs"]) == sum(d <= 0. for d in all_distances)
    assert summary["distance_queries"] < len(all_distances)


@pytest.mark.parametrize("issue", ["none", "bad_fk", "nan_tilt", "wrong_scene", "duplicate_time", "short"])
def test_log_validation_and_no_success_inference(tmp_path, issue):
    pytest.importorskip("pxr")
    pytest.importorskip("mujoco")
    case = high_lamp.make_case("I2", 101)
    (tmp_path/"case.json").write_text(json.dumps(dict(case, platform="x650_tilt")))
    _, report = high_lamp.compose(case, tmp_path)
    (tmp_path/"scene.json").write_text(json.dumps(dict(report, seed=102 if issue == "wrong_scene" else 101)))
    a = _states()
    T = X650Model("tilt").fk(arm=np.zeros(3))["gripper_tcp_link"]
    a["tcp"] = np.tile(np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()], (3, 1))
    if issue == "bad_fk":
        a["tcp"][1, 1] += .01
    if issue == "nan_tilt":
        a["tilt"][1, 1] = np.nan
    if issue == "duplicate_time":
        a["t"][2] = a["t"][1]
    (tmp_path/"result.json").write_text(json.dumps(dict(job="I2", seed=101, hz=120,
                                                       ticks=4 if issue == "short" else 3, success=False)))
    np.savez(tmp_path/"states.npz", **a)
    if issue == "none":
        summary = audit.inspect(tmp_path)
        assert "success" not in summary and summary["run_length_checked"]
        json.dumps(summary, allow_nan=False)
    else:
        with pytest.raises(ValueError):
            audit.inspect(tmp_path)
