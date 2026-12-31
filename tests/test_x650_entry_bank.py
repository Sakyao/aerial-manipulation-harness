"""Synthetic tests of first-exposure calibration, isolation and paired audit."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.x650 import cloud_execution, entry_bank as bank, expert_view as qa
from ambench_harness.x650 import grasp_stage as stage, grasp_stage_audit as audit
from ambench_harness.x650 import rgbd, side_plan, side_trial
from ambench_harness.x650.model import X650Model
from scripts import x650_grasp_stage as cli


@pytest.fixture(scope="module")
def model():
    return X650Model("tilt")


def _bank():
    samples = [dict(job="A3", seed=s, index=1, name="/World/lemon", packet_sha256=str(s)*32,
                    relative_m=[-.45-s*.01,.005*s,.025*s], velocity_m_s=[0.]*3, angular_rad_s=[0.]*3,
                    arm_rad=[0.]*3, rotation=np.eye(3).tolist()) for s in (11, 12, 13)]
    return dict(version=bank.VERSION, frame=bank.FRAME, rule=qa.RULE, planned=len(samples),
                samples=samples, excluded=[])


def _wall(job="A3", seed=42):
    case = side_trial.make_case(job, seed)
    centers = {"/World/"+k:v[:3] for k, v in case["layout"].items()}
    scene = dict(objects=centers, seed=seed, anchors={k:[0.,0.,0.] for k in centers},
                 support_vertices={k:(qa.CORNERS*.02).tolist() for k in centers},
                 rotations={k:[1.,0.,0.,0.] for k in centers},
                 sizes={k:[.04]*3 for k in centers}, receiver=case["receiver"],
                 destination=case["destination"], family=case["family"])
    return case, scene


def _packet(model, case, scene, i, view, tick, drift=0.):
    offset, arm = side_plan.posture(model)
    state = (view-offset+[drift,0.,0.], np.eye(3), np.zeros(3), np.zeros(3), arm,
             np.full(2, side_plan.OPEN), np.zeros(4))
    pose, k = rgbd.wrist_pose(model, state), rgbd.wrist_intrinsics()
    center = np.asarray(scene["objects"][case["targets"][i]])
    q = k @ pose[:3,:3].T @ (center-pose[:3,3])
    x, y = np.rint(q[:2]/q[2]).astype(int)
    mask = np.zeros(qa.SHAPE, bool)
    mask[y-10:y+10,x-10:x+10] = True
    actors = np.array([[*scene["objects"][n],0.,0.,0.,1.] for n in sorted(scene["objects"])])
    return dict(rgb=np.repeat(mask[...,None],3,axis=2).astype("uint8"), mask=mask, instance=mask.copy(),
                depth=np.where(mask, q[2]-.02, .9), K=k, camera_to_world=pose, frame=np.array(8),
                tick=np.array(tick), actors=actors, landmark=center, view=view,
                **dict(zip(qa.STATE,state,strict=True)))


def test_bank_uses_measured_offset_at_exposure_before_alignment(model):
    c, scene = _wall()
    view = stage.observation_prefix(c, side_plan.station(c, scene, 0))[-1].tcp[-1]
    packet = _packet(model, c, scene, 0, view, 1, drift=.003)
    e = dict(name=c["target"], index=1, tick=1, sha256="observation",
             check={"qualified":True,"reasons":[]})
    trace = dict(t=[0.], segment=["expert_settle"], cycle=[0])
    sample = bank.extract(model,c,scene,trace,e,packet)
    np.testing.assert_allclose(sample["relative_m"], view+[.003,0,0]-packet["landmark"],atol=1.e-8)
    assert "grasped" not in sample and "success" not in sample
    trace.update(t=[0.,1/120],cycle=[0,0],segment=["expert_settle","align"],
                 tcp=np.stack([view,view+[.003,0,0]]))
    assert bank.extract(model,c,scene,trace,e,packet) == sample
    trace["segment"][1] = "enter"
    with pytest.raises(ValueError, match="alignment"):
        bank.extract(model,c,scene,trace,e,packet)
    packet["angular_velocity"][0] = .101
    e["check"] = {"qualified":False,"reasons":["unsettled_robot"]}
    assert bank.extract(model,c,scene,trace,e,packet) is None


def test_assignment_keeps_offset_tuple_and_is_independent_of_order_and_test_seed():
    b = _bank()
    names = ["/World/lemon","/World/lemon_3"]
    orders = {("A3",11):names, ("A2",11):names[:1]}
    starts = bank.assignments(b,orders)
    assert starts["A3-11"][0] == starts["A2-11"][0]
    assert starts["A3-11"] == bank.assignments(b,{("A3",11):names[::-1]})["A3-11"][::-1]
    assert starts["A3-11"] != bank.assignments(b, orders, 1)["A3-11"]
    for item in starts["A3-11"]:
        assert item["relative_m"] in [s["relative_m"] for s in b["samples"][1:]]
    with pytest.raises(ValueError, match="independent"):
        bank.assignments(dict(b,samples=b["samples"][:1],planned=1), orders)
    with pytest.raises(ValueError, match="Duplicate"):
        bank.assignments(dict(b,samples=b["samples"]*2,planned=6), orders)
    with pytest.raises(ValueError, match="replica"):
        bank.assignments(b,orders,-1)


def test_nine_job_plan_splits_only_wall_expert_flights_and_keeps_denominator(tmp_path,monkeypatch):
    path = tmp_path/"bank.json"
    path.write_text(json.dumps(_bank()))
    p = cli.prepare_plan(cli.batch.JOBS,[42],"/solver",calibration=path)
    assert len(p["cells"]) == 11 and p["planned"] == 12
    assert ["expert","I3",42] in p["cells"]
    assert ["expert-3","A3",42] in p["cells"]
    assert ["expert-1","A2",42] in p["cells"]
    assert p["calibration"]["development_overlap"] == []
    slots = []
    for group,job,seed in p["cells"]:
        _,target,_,_ = audit.worker_args(p,(group,job,seed))
        if job=="A3" and target==1:
            continue
        items = [dict(index=i+1,name=name,sha256=f"{job}-{i+1}",check=dict(qualified=True))
                 for i,name in enumerate(p["targets"][f"{job}-{seed}"]) if not target or target==i+1]
        slots.append(dict(method=None,job=job,seed=seed,target=target,entries=items,outcome="prepared",grasped=None))
    report = cli.summarize(p,slots,[])
    assert not report["ready"] and len(report["slots"])==12
    assert [s["status"] for s in report["slots"] if s["job"]=="A3"]==["missing_evidence","accepted","accepted"]
    slots.append(dict(method=None,job="A3",seed=42,target=1,outcome="prepared",grasped=None,
                      entries=[dict(index=1,sha256="A3-1",check=dict(qualified=True))]))
    (tmp_path/"plan.json").write_text(json.dumps(p))
    monkeypatch.setattr(cli,"verify",lambda root:cli.summarize(p,slots,[]))
    run=cli.run_plan(tmp_path,["stable","cloud"],"/solver")
    assert len(run["cells"])==len(set(map(tuple,run["cells"])))==24
    assert run["hashes"]["A3-42"]==["A3-1","A3-2","A3-3"]
    for method in ("stable","cloud"):
        cell=[method+"-3","A3",42]
        _,index,source,digests=audit.worker_args(run,cell)
        assert source==tmp_path/"expert-3"/"A3-42" and index==3 and digests[2]=="A3-3"
        assert audit.assignment_for(run,cell,index)==p["wall_starts"]["A3-42"][2]


def test_calibration_cannot_be_edited_after_planning(tmp_path):
    path = tmp_path/"bank.json"
    path.write_text(json.dumps(_bank()))
    p = cli.prepare_plan(["A3"],[42],"/solver",calibration=path)
    path.write_text(json.dumps(_bank())+" ")
    with pytest.raises(ValueError,match="Changed expert calibration"):
        cli._confirm_calibration(p)


def test_preflight_includes_initial_body_and_all_fruit(model, monkeypatch):
    c, scene = _wall()
    choice = dict(name=c["targets"][2], relative_m=[-.48,.01,.05])
    monkeypatch.setattr(bank,"_bounds",lambda *a:.17)
    report = bank.preflight(model,c,scene,3,choice)
    np.testing.assert_allclose(np.array(report["base_m"])+side_plan.posture(model)[0],report["view_m"])
    assert report["predicted_margin_px"] >= qa.PLAN_INSET
    packet = _packet(model,c,scene,2,np.array(report["view_m"]),0)
    packet["actors"][0,0] += .011
    assert bank.check_wall(dict(reasons=[]),c,scene,packet)["reasons"]==["disturbed_initial_wall"]
    with pytest.raises(ValueError, match="Invalid wall start"):
        bank.preflight(model,c,scene,3,dict(choice,relative_m=[-.48,.6,.05]))
    with pytest.raises(ValueError, match="does not match"):
        bank.position(model,c,scene,2,choice)
    monkeypatch.setattr(bank,"_bounds",lambda *a:-.001)
    with pytest.raises(ValueError, match="clearance"):
        bank.preflight(model,c,scene,3,choice)


def test_direct_third_grasp_without_access_transfer_or_earlier_photos(tmp_path,model,monkeypatch):
    c, scene = _wall()
    name = c["targets"][2]
    choice = dict(name=name,relative_m=[-.48,.01,.06])
    monkeypatch.setattr(bank,"_bounds",lambda *a:.2)
    def unexpected(*a,**kw):
        pytest.fail("A direct stage cannot run expert motions or delivery")
    for func in ("access","start","observation_prefix","transfer"):
        monkeypatch.setattr(side_plan,func,unexpected)
    monkeypatch.setattr(stage,"expert_transfer",unexpected)
    _,arm=side_plan.posture(model)
    seen=[]
    def observe(plant,model,target,arm,view,tick,*,case):
        assert target==name and tick==0
        packet=_packet(model,case,scene,2,view,0)
        seen.append(target)
        return packet,stage.check_packet(model,packet,case,scene,target,arm,view)
    def refuse(model,frame,method,view,direction):
        assert set(frame)==set(qa.SENSOR)
        return None,"policy refused"
    monkeypatch.setattr(stage,"observe",observe)
    monkeypatch.setattr(cloud_execution,"side",refuse)
    calls=[]
    def step(i,route):
        assert i==2 and set(route.segments)=={"refused"}
        calls.append(i)
    rec=SimpleNamespace(rows={},selected=[],step=step,arrays=lambda:{})
    src=tmp_path/"expert"
    src.mkdir()
    def run(flight,out):
        home=flight.station(model,c,scene)
        result=dict(entries=[])
        flight._reach(SimpleNamespace(report=scene),model,c,out,None,rec,c["targets"],arm,home,result,False)
        return result
    source=run(stage.Flight(target=3,assignment=choice),src)
    assert source["outcome"]=="prepared" and calls==[]
    assert [p.name for p in src.iterdir()]==["input_3.npz"]
    hashes=["unused","unused",source["entries"][0]["sha256"]]
    monkeypatch.setattr(stage,"isolated_score",lambda c,z,data,i,why:dict(stages=dict(grasp=False)))
    result=run(stage.Flight("cloud",3,src,hashes,assignment=choice),tmp_path)
    assert result["outcome"]=="scored" and result["grasped"] is False
    assert seen==[name,name] and calls==[2]
    assert len(result["entries"])==1 and result["entries"][0]["index"]==3
    assert result["entries"][0]["mismatch"] is None
    assert not list(tmp_path.glob("boundary_*.json"))
