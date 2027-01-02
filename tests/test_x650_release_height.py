"""Offline reference checks, synthetic paired streams and archive guards, no Isaac sessions."""
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650.model import X650Model
from ambench_harness.x650 import workcell
from scripts.diagnostics import x650_release_height as x


def _ref(carry="standard", view=None):
    return x.delivery.trajectory(X650Model("tilt"), np.array([.2, 0., 1.5]), x.delivery.ARM,
                                 dict(center=[-.5, -.55, .995], yaw=.28), [-.51, .53, .932],
                                 view=view, carry_offset_m=x.h2.CARRY[carry])


@pytest.mark.parametrize("carry", x.h2.CARRY)
@pytest.mark.parametrize("view", [None, dict(position=[.15, .05, 1.45], yaw=.1)])
def test_reference_preserves_route_and_deadlines_under_speed_budget(carry, view):
    old = _ref(carry, view)
    saved = deepcopy(old)
    with x.lowered():
        trial = _ref(carry, view)
    for k in range(6):
        assert np.array_equal(saved[k], old[k])
        assert np.array_equal(trial[k][:x.START], old[k][:x.START])
        assert np.array_equal(trial[k][x.END+1:], old[k][x.END+1:])
        if k in (2, 3):
            assert np.array_equal(trial[k][:, :2], old[k][:, :2])
        else:
            assert np.array_equal(trial[k], old[k])
    t, _, pos, vel, _, _ = trial
    assert np.array_equal(pos[x.END:], old[2][x.END:])
    assert np.allclose(vel, np.gradient(pos, 1./x.HZ, axis=0), rtol=0., atol=1.e-12)
    assert np.allclose((pos-old[2])[(t >= 34.5) & (t <= 37.25), 2], -.010, rtol=0., atol=1.e-12)
    assert np.all(np.diff(pos[x.START:x.OPEN, 2]) <= 0.)
    assert np.all(np.diff(pos[x.RETREAT:, 2]) >= -1.e-12)
    assert np.max(np.linalg.norm(vel[x.START:], axis=1)) <= .1
    assert np.max(abs(vel[x.START:x.OPEN, 2])) == pytest.approx(.09908014635, abs=1.e-10)
    assert np.max(abs(vel[x.RETREAT:, 2])) == pytest.approx(.09939347711, abs=1.e-10)
    assert .123*1.875/2.25 > .10 and .170*1.875/3.1 > .10
    assert .123*29/16/2.25 < .10 and .170*29/16/3.1 < .10
    with pytest.raises(ValueError, match="profile"):
        x.lower_reference(trial)


def test_immutable_uncommitted_view_and_corrupt_plan():
    def provisional():
        return x.delivery.trajectory(X650Model("tilt"), np.array([.2, 0., 1.5]), x.delivery.ARM,
                                     None, [-.51,.53,.932], view=dict(position=[.2,0.,1.5], yaw=.1))
    old = provisional()
    with x.lowered():
        assert all(np.array_equal(a,b) for a,b in zip(old, provisional()))
    for col, i in [(0, 10), (1, x.START), (2, x.OPEN), (3, x.START), (4, x.RETREAT), (5, x.OPEN)]:
        plan = _ref()
        plan[col][i] += 1
        with pytest.raises(ValueError):
            x.lower_reference(plan)


def _synthetic(plan):
    t, phase, pos, vel, yaw, grip = plan
    flight, inputs = np.zeros((x.TICKS, 29)), np.zeros((x.TICKS, 38))
    flight[:, :2], flight[:, 16:21] = np.c_[t, phase], np.c_[pos, yaw, grip]
    flight[:, 2:5], inputs[:,35:] = pos, vel
    frame = dict(K=np.eye(3), mask=np.ones((2,2),bool), camera_to_world=np.eye(4),
                 depth=np.ones((2,2)), rgb=np.zeros((2,2,3)))
    return dict(flight=flight, inputs=inputs, states=np.zeros((x.TICKS,17)), frames=[frame],
                reset=np.zeros((x.HZ,38)), allocation=np.zeros((x.TICKS,18)), warm=dict(primal=np.zeros(4)),
                case={}, scene={}, mass=.08, settle={}, record=dict(outcome="delivery_success",
                planned_grasp=dict(yaw_rad=0.)), verified=dict(eligible_starts=dict(place=True)))


def test_exact_handoff_qualifies_not_seed_alone():
    a, b = _synthetic(_ref()), _synthetic(x.lower_reference(_ref()))
    assert x._prefix(a,b)["matched"]
    b["frames"][0]["rgb"] += 1
    assert x._prefix(a,b)["matched"]
    for mutate, reason in [
        (lambda v: v["frames"][0]["mask"].fill(False), "camera"),
        (lambda v: v["warm"]["primal"].fill(1.e-12), "pick_warm"),
        (lambda v: v["inputs"][x.START-1].fill(.1), "exact_prefix"),
        (lambda v: v["states"][x.START].fill(1.e-12), "boundary_measured"),
        (lambda v: v["flight"][:,2:16].__setitem__(slice(None), a["flight"][:,2:16]), "plant_responded"),
        (lambda v: v["verified"]["eligible_starts"].update(place=False), "no_common_lower_entry"),
        (lambda v: v["record"].update(outcome="no_grasp"), "no_grasp"),
        (lambda v: v["inputs"][x.RETREAT,35:].fill(.15), "reference_only_z")]:
        corrupt = deepcopy(b)
        mutate(corrupt)
        status = x._prefix(a,corrupt)
        assert not status["matched"] and reason in status["reason"]
    with pytest.raises(ValueError, match="Different"):
        x._prefix(a, dict(b, scene={"other": True}))


def test_first_angular_violation_within_position_budget():
    case = workcell.make_case(401, "I1")
    name = case["target"]
    scene = dict(sizes={name:[.065,.045,.03]}, rotations={name:[1.,0.,0.,0.]})
    a = np.zeros((x.TICKS,17))
    a[:,7] = a[:,14] = 1.
    a[:,15:] = .031
    xyz = np.tile(np.asarray(case["destination"])+[0,0,.015], (x.TICKS,1))
    i = x.RETREAT+10
    a[i:,4:8] = Rotation.from_euler("z", .041).as_quat()
    xyz[i:,0] += .0015
    data = dict(_synthetic(_ref()), case=case, scene=scene, object=xyz, states=a,
                record=dict(event_ticks=dict(place_stable_from=x.OPEN+65, released=x.OPEN+48)),
                verified=dict(disturbed_on_retreat=True))
    info = x._physical(data)
    assert info["first_disturbance"]["tick"] == i
    assert info["first_disturbance"]["shift_mm"] == pytest.approx(1.5)
    assert info["first_disturbance"]["angle_rad"] == pytest.approx(.041)
    assert all(info["first_disturbance"][k] for k in ("opened","supported","inside"))
    assert info["before_open"]["gap_mm"] == pytest.approx(0.)
    data["verified"]["disturbed_on_retreat"] = False
    with pytest.raises(ValueError, match="verdict"):
        x._physical(data)


def test_seed_scope_and_distinct_denominators():
    original = dict(items=x.h2.schedule(x.JOBS, x.SEEDS))
    selected = x._selection(original, x.JOBS, x.SEEDS)
    assert len(selected) == 60 and {r["upstream"] for _,r in selected} == {"feedback"}
    assert len(x._selection(original, ["A1"], x.SEEDS)) == 20
    for jobs, seeds in [(["K1","K1"], [401]), (["I2"],[402]), (["I1"],[511]), (["K1"], [401,401])]:
        with pytest.raises(ValueError):
            x._selection(original,jobs,seeds)
    yes, no = dict(success=True,outcome="delivery_success"), dict(success=False,outcome="disturbed_on_retreat")
    rows = [dict(original=a,lowered=b,pair=dict(matched=m, reason="camera" if not m else None))
            for a,b,m in [(yes,no,True),(no,yes,True),(yes,yes,True),(no,yes,False)]]
    out = x.summarize(rows)
    assert (out["episodes_each"],out["matched"],out["gain"],out["loss"]) == (4,3,1,1)
    assert out["lowered"]["success"] == 3 and out["paired_lowered"]["success"] == 2
    assert out["exclusions"] == {"camera":1}


def _fixture(tmp_path, monkeypatch):
    ref, output = tmp_path/"h2", tmp_path/"out"
    ref.mkdir()
    output.mkdir()
    jobs, seeds = ["K1"], [401]
    original = dict(items=x.h2.schedule(x.JOBS, x.SEEDS), sources={}, solver_files={})
    monkeypatch.setattr(x,"reference_plan",lambda _: original)
    for _, item in x._selection(original, jobs, seeds):
        d = ref/item["directory"]
        d.mkdir(parents=True)
        x._write(d/"cross.json",{})
    plan = x._plan(ref,original,jobs,seeds)
    x._write(output/"schedule.json", plan)
    return ref, output, plan


def test_refuse_missing_duplicate_and_changed_archive(tmp_path, monkeypatch):
    ref, out, plan = _fixture(tmp_path,monkeypatch)
    summary = x.verify(ref,[out],partial=True)
    assert not summary["complete"] and len(summary["missing"]) == 60 and len(summary["outside_shards"]) == 58
    with pytest.raises(FileNotFoundError):
        x.verify(ref,[out])
    with pytest.raises(ValueError,match="Duplicate"):
        x.verify(ref,[out,out],partial=True)
    e = plan["items"][0]
    d = out/e["item"]["directory"]
    d.mkdir(parents=True)
    case = dict(scene="K1_native_401")
    x._write(d/"case.json",case)
    layer = d/"K1_native_401.usda"
    layer.write_text("test data")
    x._write(d/"K1_native_401.json", dict(layer_sha256=x.digest(layer)))
    x._write(d/"height.json", dict(item=e["item"], index=0, schedule_sha256=x.digest(out/"schedule.json"),
                                  reference_receipt=e["receipt"], files=x._files(d,True), pid=1))
    assert x._receipt(out,e,0,set(),new=True) == d
    layer.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        x._receipt(out,e,0,set(),new=True)
    (ref/e["item"]["directory"]/"cross.json").write_text(json.dumps({"different":True}))
    with pytest.raises(ValueError, match="Schedule"):
        x.verify(ref,[out],partial=True)


def test_child_activates_only_the_new_reference(tmp_path, monkeypatch):
    ref, out, plan = _fixture(tmp_path,monkeypatch)
    args = SimpleNamespace(index=0,output=out,reference=ref,kit_root=tmp_path,arc_solver=tmp_path)
    old_factory, old_plan, old_argv = x.l1.make_control, x.delivery.trajectory, sys.argv
    with pytest.raises(ValueError,match="frozen"):
        x._child(args)
    monkeypatch.setattr(x,"_check_build",lambda *a:None)

    def stop():
        assert x.l1.make_control is not old_factory and x.delivery.trajectory is not old_plan
        assert {"--video","--fast-control","--timing","--arc-native","--active-view","feedback"} <= set(sys.argv)
        assert float(sys.argv[sys.argv.index("--carry-offset-m")+1]) == x.h2.CARRY[plan["items"][0]["item"]["carry"]]
        raise RuntimeError("Stop before Isaac")

    monkeypatch.setattr(x.l1,"main",stop)
    with pytest.raises(RuntimeError, match="Stop"):
        x._child(args)
    assert x.l1.make_control is old_factory and x.delivery.trajectory is old_plan and sys.argv is old_argv
