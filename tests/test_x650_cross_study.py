"""Offline H2 checks with synthetic measurements. No Isaac Lab jobs or success data."""
from itertools import product
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import cross_evidence as audit, cross_study as study
from ambench_harness.x650.delivery import ARM, HZ, TICKS
from ambench_harness.x650.model import X650Model


def _schedule(tmp_path):
    jobs, seeds = ["K1"], [401]
    plan = dict(protocol=study.PROTOCOL, jobs=jobs, seeds=seeds, items=study.schedule(jobs, seeds),
                video=False, hz=HZ, handoff_tick=study.HANDOFF, solver_files={}, sources=study._sources(),
                observation_policy=study.feedback_observation.POLICY)
    study.l1.save_json(tmp_path/"schedule.json", plan)
    return plan


def test_schedule_balanced_unique_and_grouped():
    jobs, seeds = ["K1", "A1", "I1"], list(range(401,411))
    rows = study.schedule(jobs, seeds)
    assert rows == study.schedule(jobs, seeds)
    assert len(rows) == len({r["directory"] for r in rows}) == 120
    for k in range(0, len(rows), 4):
        quartet = rows[k:k+4]
        assert len({(r["job"],r["seed"]) for r in quartet}) == 1
        assert {(r["upstream"],r["carry"]) for r in quartet} == set(product(study.UPSTREAM,study.CARRY))
    for args in [([],seeds), (jobs,[7,7]), (["A3"],seeds), (jobs,[False]), (jobs,[-1])]:
        with pytest.raises(ValueError):
            study.schedule(*args)


def test_center_only_uses_settled_pose_and_authored_axis():
    case = dict(target="fruit",task="pear",layout={"pear":[999.,999.,999.,85.]})
    original = Rotation.from_euler("x", .7)
    pose = Rotation.from_euler("z",10.,degrees=True)*original
    scene = dict(anchors={"fruit":[0.,0.,.033]}, rotations={"fruit":np.roll(original.as_quat(),1)})
    observed = study.center_grasp(case,scene,np.r_[.04,.02,.91,pose.as_quat()])
    assert observed["source"] == study.CENTER_POLICY and observed["width"] is None
    assert np.rad2deg(observed["yaw"]) == pytest.approx(-85.)
    assert np.allclose(observed["center"],pose.apply([0.,0.,.033])+[.04,.02,.91])
    with pytest.raises(ValueError):
        study.center_grasp(case,scene,np.zeros(7))


def test_physical_child_installs_and_removes_hooks_even_if_kit_fails(tmp_path,monkeypatch):
    plan = _schedule(tmp_path)
    main_argv, factory, episode = sys.argv, study.l1.make_control, study.l1._episode
    monkeypatch.setattr(study,"_build_hashes",lambda _: {})
    for i,item in enumerate(plan["items"]):
        def simulated_failure():
            expert = item["upstream"] == "center"
            assert study.l1._episode is (study._center_episode if expert else episode)
            assert study.l1.make_control is not factory
            assert {"--arc-native","--timing","--fast-control","--slew-reference","feedback"} <= set(sys.argv)
            assert ("--no-active-view" if expert else "--active-view") in sys.argv
            assert float(sys.argv[sys.argv.index("--carry-offset-m")+1]) == study.CARRY[item["carry"]]
            raise RuntimeError("Fixture stops before Isaac")
        monkeypatch.setattr(study.l1,"main",simulated_failure)
        with pytest.raises(RuntimeError,match="Fixture stops"):
            study._child(SimpleNamespace(output=tmp_path,arc_solver=tmp_path,kit_root=tmp_path,index=i))
        assert sys.argv is main_argv and study.l1._episode is episode and study.l1.make_control is factory


def test_unstarted_not_failed_and_invalid_receipt_even_when_partial(tmp_path):
    plan = _schedule(tmp_path)
    check = audit.verify(tmp_path,partial=True)
    assert len(check["missing"]) == 4 and not check["complete"]
    output = check["summary"]["K1"]
    assert output["matched"] == 0 and output["excluded"] == {"incomplete":1}
    assert output["interaction"] is None and output["all_starts"]["center-bend"]["TSR"] is None
    with pytest.raises(FileNotFoundError):
        audit.verify(tmp_path)
    item = plan["items"][0]
    receipt = tmp_path/item["directory"]
    receipt.mkdir(parents=True)
    study.l1.save_json(receipt/"cross.json",dict(index=0,item=item,pid=1,files={},schedule_sha256="changed"))
    with pytest.raises(ValueError,match="checksum"):
        audit.verify(tmp_path,partial=True)
    plan["items"].reverse()
    study.l1.save_json(tmp_path/"schedule.json",plan)
    with pytest.raises(ValueError,match="schedule"):
        audit.verify(tmp_path,partial=True)


def test_precommand_instrument_has_last_solve_and_current_pose(tmp_path):
    model = X650Model("tilt")
    u = audit.arc_ocp.NX*(audit.arc_ocp.N+1)
    primal = np.zeros(u+audit.arc_ocp.NU*audit.arc_ocp.N)
    primal[u:u+6] = np.arange(6)
    solver = SimpleNamespace(_warm=True,_primal=primal)
    stock = np.r_[.01,.02,.91,0.,0.,0.,1.]
    state = np.ones(3),np.eye(3),np.zeros(3),np.zeros(3),ARM,[0.,0.],np.zeros(4)
    samples = list(range(HZ+study.HANDOFF-1))

    def step(_):
        if len(samples) == HZ+study.HANDOFF:
            assert (tmp_path/"handoff.npz").exists()
            primal.fill(555.)
        samples.append(None)
    ctl = SimpleNamespace(step=step,model=model,last_finger_target=0.,
         controller=SimpleNamespace(samples=samples,solver=solver),
         compensation=SimpleNamespace(previous=(0.,np.zeros(3),0.,np.zeros(3)),bias=np.zeros(3)))
    study._instrument(ctl,tmp_path,lambda:stock)
    ctl.step(state)
    assert not (tmp_path/"handoff.npz").exists()
    ctl.step(state)
    inputs = audit.control_replay.pack(state,np.ones(3),0.,ARM,0.,None)
    row = dict(inputs=np.tile(inputs,(TICKS,1)), flight=np.zeros((TICKS,29)),
               states=np.zeros((TICKS,17)),allocation=np.zeros((TICKS,18)))
    row["states"][study.HANDOFF,1:15] = np.r_[stock, study.delivery.tcp_pose(model,state)]
    row["allocation"][study.HANDOFF-1,:6] = np.arange(6)
    warm = audit._check_warm(tmp_path,row)
    assert np.array_equal(warm["primal"][u:u+6],np.arange(6))
    row["allocation"][study.HANDOFF-1,3] += 1.e-6
    with pytest.raises(ValueError,match="wrench"):
        audit._check_warm(tmp_path,row)


def _row(upstream,carry):
    shift = .003 if upstream == "feedback" else 0.
    target = [0.,1.,.92]
    plan = study.delivery.trajectory(X650Model("tilt"),np.array([.2,0.,1.5]),ARM,
           dict(center=[0.,0.,.95+shift],yaw=0.),target,carry_offset_m=study.CARRY[carry])
    t,phases,xyz,speed,yaw,grip = plan
    flight = np.zeros((TICKS,29))
    flight[:,0],flight[:,1],flight[:,8] = t,phases,1.
    flight[:,16:21] = np.c_[xyz,yaw,grip]
    flight[:,2:5] = xyz
    a = np.zeros((TICKS,17))
    a[:,0],a[:,7],a[:,14] = t,1.,1.
    a[:,8:11] = a[:,1:4] = xyz
    a[:,1] += shift
    camera = dict(K=np.eye(3), depth=np.ones((2,2)), mask=np.ones((2,2),bool),
                  rgb=np.zeros((2,2,3)),camera_to_world=np.eye(4))
    scene = dict(anchors={"stock":[0.,0.,0.]})
    dest = audit._placement(a[:,1:4],target,dict(place_handoff=3869,place_confirmed=4400))
    record = dict(eligible=True, grasp=True, success=True, outcome="delivery_success", conflicts=[],
                  at_pick_end=audit.stage_trace.snapshot(2099,a,flight,scene,"stock"),
                  placement=dest, relative_drift=dict(max_mm=1.))
    return dict(case={"job":"I1"}, scene=scene, settle={}, reset=np.zeros((HZ,38)), mass=.08, frames=[camera],
                states=a, object=a[:,1:4], flight=flight, velocity=speed, inputs=np.zeros((TICKS,38)),
                allocation=np.zeros((TICKS,18)), warm={"primal":np.zeros(621)},record=record)


def test_prefix_and_measured_midpoint_with_imperfect_tracking():
    first,second = _row("feedback","standard"),_row("feedback","bend")
    second["states"][audit.carry.MID,1] += .005
    second["frames"][0]["rgb"][0] = 1.
    pair = audit._pair(first,second)
    assert pair["matched"] and pair["measured_window"]["passed"]
    assert pair["motion"]["reference"]["midpoint_change_mm"] == pytest.approx(80.)
    assert pair["motion"]["object"]["midpoint_change_mm"] == pytest.approx(75.)
    assert not pair["camera"]["exact"]["rgb"]
    assert audit._window(first)["object_m"].shape == (13,3)


def test_zero_interaction_and_nullable_stability_are_distinct():
    cells = {k:_row(*k) for k in product(study.UPSTREAM,study.CARRY)}
    group = audit._group("I1",401,cells)
    report = audit.summarize([group])
    assert report["interaction"] == 0. and report["matched"] == 1
    center = np.tile([.104,.197,.94],(TICKS,1))
    metrics = audit._placement(center,[.1,.2,.92],dict(place_handoff=3869))
    assert metrics["arrived"]["radius_mm"] == pytest.approx(5.)
    assert metrics["arrived"]["height_over_support_mm"] == pytest.approx(20.)
    assert metrics["stable"] is None and metrics["retreat_stable"] is None
    assert metrics["final"]["tick"] == TICKS-1


@pytest.mark.parametrize("key",["tilt","velocity","warm","anchor","depth","copied","reset"])
def test_visible_and_unobserved_mismatches_are_excluded(key):
    cells = {k:_row(*k) for k in product(study.UPSTREAM,study.CARRY)}
    second = cells["feedback","bend"]
    if key == "tilt":
        second["flight"][2099,12] += 1.e-9
    elif key == "velocity":
        second["inputs"][2099,15] += .1
    elif key == "warm":
        second["warm"]["primal"][-1] += 1.e-10
    elif key == "anchor":
        second["object"][2087,0] += .005
    elif key == "depth":
        second["frames"][0]["depth"][1,1] += .1
    elif key == "copied":
        second["flight"][:,2:16] = cells["feedback","standard"]["flight"][:,2:16]
    else:
        second["reset"][0,0] += .001
    group = audit._group("I1",401,cells)
    assert not group["matched"] and "between_upstream" not in group
    assert group["excluded"] == ("reset_mismatch" if key=="reset" else "prefix_or_motion_mismatch")


def test_conditional_pair_requires_all_four_but_all_starts_include_refusals():
    good = {k:_row(*k) for k in product(study.UPSTREAM,study.CARRY)}
    good["feedback","standard"]["record"].update(success=False,outcome="dropped_in_transit")
    good["feedback","standard"]["record"]["placement"]["stable"] = None
    group = audit._group("I1",401,good)
    assert group["matched"]
    assert group["between_upstream"]["standard"]["handoff"]["object_in_tcp_mm"] == pytest.approx(3.)
    bad = {k:_row(*k) for k in product(study.UPSTREAM,study.CARRY)}
    for c in study.CARRY:
        bad["feedback",c]["record"].update(success=False,grasp=False,outcome="no_grasp",eligible=False)
    failed = audit._group("I1",402,bad)
    report = audit.summarize([group,failed])
    assert report["excluded"] == {"upstream_failed":1}
    assert report["all_starts"]["feedback-standard"]["n"] == 2
    assert report["all_starts"]["feedback-standard"]["GSR"] == .5
    assert report["all_starts"]["feedback-standard"]["TSR"] == 0.
    assert report["conditional"]["feedback-bend"] == dict(n=1,successful=1,delivery_rate=1.)
    assert report["interaction"] == 1.
    assert report["matched_feedback_minus_center"]["standard"]["stable_radius_delta_mm"] is None
    assert audit.summarize([failed])["interaction"] is None
    json.dumps(report,allow_nan=False)
