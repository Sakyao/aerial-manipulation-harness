"""H1 policy isolation, physical timeline wiring and paired accounting, without Isaac."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import delivery, l1, rgbd, view_study as study, viewpoint, workcell
from ambench_harness.x650.arc_nmpc import ArcNMPC
from ambench_harness.x650.model import X650Model


def test_fixed_plan_ignores_the_frame_and_turns_about_the_tool():
    model, arm = X650Model("tilt"), delivery.ARM
    home = np.array([.34, -.56, 1.83])
    plan = study._fixed_callback(model, object(), home, arm, object(), profile=object())
    shifted = study.fixed_view(model, home+[1, 2, 3], arm)
    np.testing.assert_allclose(shifted["position"]-plan["position"], [1, 2, 3])
    np.testing.assert_allclose(plan["position"]-home, [.11804840, -.34620724, 0.], atol=1.e-7)
    t, _, base, velocity, yaw, grip = delivery.trajectory(model, home, arm, None, None, view=plan)
    tcp = base + Rotation.from_euler("z", yaw[:, None]).apply(model.fk(arm)["gripper_tcp_link"][:3, 3])
    np.testing.assert_allclose(tcp[delivery.VIEW_TICK]-tcp[0], [-.015, -.025, 0.], atol=1.e-12)
    assert yaw[delivery.VIEW_TICK] == pytest.approx(np.pi/4)
    assert t[delivery.VIEW_TICK] == 5.25 and np.all(grip == l1.OPEN)
    assert np.linalg.norm(velocity, axis=1).max() <= .15
    assert np.linalg.norm(np.diff(tcp, axis=0), axis=1).max() * delivery.HZ <= .15
    assert np.abs(np.diff(yaw)).max() * delivery.HZ <= .60
    with pytest.raises(ValueError):
        study.fixed_view(model, home, arm + .01)


def _synthetic_plant(out, monkeypatch):
    """Real L1 episode/CSV/vision code with ideal tracking and an empty target mask."""
    out.mkdir(parents=True)
    model = X650Model("tilt")
    case = workcell.make_case(101, "I1")
    target = case["target"]
    x, y, z, heading = case["layout"]["stock"]
    quat = Rotation.from_euler("z", heading, degrees=True).as_quat()
    stock = np.array([x, y, z+.026])
    report = dict(seed=101, receiver=case["receiver"], destination=case["destination"],
                  objects={target: stock}, anchors={target: [0.]*3}, rotations={target: np.roll(quat, 1)})
    home = l1.start_position(model, case, report)
    case.update(platform="x650_tilt", arm_init_deg=np.rad2deg(delivery.ARM), reset_link="gripper_tcp_link",
                base_init_m=home, finger_init_m=l1.OPEN)
    l1.save_json(out / "case.json", case)
    l1.save_json(out / (case["scene"]+".json"), report)
    samples = []
    state = (home, np.eye(3), None, None, delivery.ARM, np.full(2, l1.OPEN), np.zeros(4))

    def step(previous, position, yaw, arm, finger, velocity=None):
        nonlocal state
        assert finger == l1.OPEN
        samples.append((len(samples), 0, 100_000))
        state = (position, Rotation.from_euler("z", yaw).as_matrix(), None, None,
                 arm, np.full(2, finger), np.zeros(4))
        return SimpleNamespace(thrust=np.zeros(4))

    def snapshot(sim, scene, robot, measured, *, target):
        return dict(frame=len(samples), K=np.eye(3), camera_to_world=rgbd.wrist_pose(robot, measured),
                    rgb=np.zeros((8, 8, 3), np.uint8), depth=np.ones((8, 8)), mask=np.zeros((8, 8), bool))

    monkeypatch.setattr(rgbd, "snapshot", snapshot)
    plant = SimpleNamespace(sim=None, scene=None, report=report, state=lambda: state,
                            stock_pose=lambda: np.r_[stock, quat])
    control = SimpleNamespace(model=model, step=step, nonlinear=True, slew_reference=True,
                              compensation=SimpleNamespace(limits=[6], bias=np.zeros(3)))
    result = l1._episode(plant, model, case, home, out, False, control, False, False, True, 0., "feedback")
    stats = ArcNMPC.save(SimpleNamespace(samples=samples, actuation=[], native=True), out)
    l1.save_json(out / "result.json", dict(result, nmpc=stats, fast_control=True))


@pytest.fixture
def study_root(tmp_path, monkeypatch):
    active, fixed = tmp_path / "active", tmp_path / "study"
    _synthetic_plant(active / "I1-101", monkeypatch)
    original = viewpoint.plan_view
    calls = []

    def launch(out, job, seed, video, plan, lock):
        assert (job, seed, video) == ("I1", 101, False)
        calls.append(out)
        with study._fixed_planner():
            _synthetic_plant(out, monkeypatch)
        (fixed / "logs" / "I1-101.exit").write_text("0\n")

    monkeypatch.setattr(study, "_launch", launch)
    rc = study.main(["run", "--input", str(active), "--output", str(fixed), "--jobs", "I1", "--seed", "101",
                     "--kit-root", str(tmp_path / "kit"), "--arc-solver", str(tmp_path / "build")])
    assert rc == 0 and calls == [fixed / "fixed" / "I1-101"]
    assert viewpoint.plan_view is original
    return fixed


def test_fixed_uses_630_steps_and_preserves_first_frame_stop(study_root):
    assert study.main(["verify", "--input", str(study_root)]) == 0
    result = json.loads((study_root / "verification.json").read_text())
    assert result == json.loads((study_root / "study.json").read_text())
    pair, = result["pairs"]
    assert pair["single"]["source"] == "deterministic_first_stop" and pair["single"]["ticks"] == 0
    assert pair["active"]["ticks"] == 0  # Active could not plan a target-free view.
    assert pair["fixed"]["ticks"] == 630 and pair["fixed"]["outcome"] == "no_grasp"
    assert pair["independent_motion"]["actual_yaw_rad"] == pytest.approx(np.pi/4)
    assert result["matched_evidence"] == dict(active_physical_references=1, fixed_physical_trials=1,
        distinct_physical_episodes=2, with_action_ticks=1, deterministic_first_stops=1, shared_group_entries=0)
    assert "macro_delta_gsr" not in result  # Only one job.


@pytest.mark.parametrize("change", ["depth", "plan", "native", "exit"])
def test_unmatched_or_inconsistent_episode_invalidates_pair(study_root, change):
    out = study_root / "fixed" / "I1-101"
    if change == "depth":
        frame = study._first(out)
        frame["depth"][0, 0] += 1.e-7
        np.savez(out / "wrist_initial.npz", **frame)
    elif change == "plan":
        data = study._json(out / "viewpoint.json")
        data["plan"]["position"][0] += .001
        l1.save_json(out / "viewpoint.json", data)
    elif change == "native":
        data = study._json(out / "result.json")
        data["fast_control"] = False
        l1.save_json(out / "result.json", data)
    else:
        (study_root / "logs" / "I1-101.exit").write_text("1\n")
    original = viewpoint.plan_view
    assert study.main(["verify", "--input", str(study_root)]) == 1
    audit = study._json(study_root / "verification.json")
    assert not audit["verified"] and audit["matched"] == 0 and "by_job" not in audit
    if change == "depth":
        assert "'depth': 1" in audit["errors"][0]["error"]
    assert viewpoint.plan_view is original


@pytest.mark.parametrize("refusal", [None, "geometry_search_confirmed_collision: finger"])
def test_ordinary_or_ineligible_first_view_never_forks(monkeypatch, tmp_path, refusal):
    (tmp_path / "A1-202").mkdir()
    reference = dict(grasp=False, success=False, source="physical_active", reobserved=False,
                     outcome="grasp_failed" if not refusal else "no_grasp", ticks=5040 if not refusal else 0,
                     seconds=42. if not refusal else 0.)
    monkeypatch.setattr(study, "_replay", lambda *a, **kw: reference)
    monkeypatch.setattr(study, "_first", lambda *a: {})
    monkeypatch.setattr(study.feedback_observation, "evaluate", lambda *a: ("curved", None, refusal))
    monkeypatch.setattr(study, "_launch", lambda *a: pytest.fail("unexpected physical branch"))
    row = study._pair(tmp_path, dict(references=[str(tmp_path)]), "A1", 202, object())
    assert row["fixed"]["source"] == "shared_active"
    assert row["single"]["source"] == ("deterministic_first_stop" if refusal else "shared_active")
    assert study._summary([row])["groups"]["fixed"]["gsr"] == 0.
