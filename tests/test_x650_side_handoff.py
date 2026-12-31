"""Protocol checks only. Artificial state arrays do not represent physics results."""
import json

import numpy as np
import pytest

from ambench_harness.x650 import side_handoff as study, side_handoff_audit as audit
from ambench_harness.x650 import side_plan, side_policy, side_score, side_stages
from test_x650_side_stages import lamp_exchange, stream


def test_schedule_creates_separate_flights_without_the_reference_or_truth():
    cells = study.schedule([2,3],["mask","repeat"],3)
    assert len(cells)==len(set(c["directory"] for c in cells))==4
    settings = dict(job="I3",seed=301,station_jitter=True,video=True,reference="private_source")
    command = study._child_command(settings,cells[0],"out","solver","cache")
    assert "private_source" not in command
    assert {"--station-jitter","--arc-native","--fast-control","--video","adaptive","I3"} <= set(command)
    for targets in ([0],[1,1],[True],[4]):
        with pytest.raises(ValueError):
            study.schedule(targets,["repeat"],3)
    with pytest.raises(ValueError):
        study.schedule([2],["mask","mask"],2)


@pytest.mark.parametrize("job,target", [("K3",1), ("A3",2), ("I3",2)])
@pytest.mark.parametrize("strategy", ["mask","repeat"])
def test_switch_after_first_exposure_only_and_restore_for_successors(monkeypatch,job,target,strategy):
    case = study.side_trial.make_case(job,101)
    module,key,alternative = {
        "K":(study.side_vision,"_cylinder",study.mask_baseline.can),
        "A":(study.side_yaw,"_search",study.mask_baseline.fruit_candidate),
        "I":(study.lamp_vision,"evaluate",study.mask_baseline.lamp),
    }[job[0]]
    original = getattr(module,key)
    used = []
    def exposure(index, name, second):
        assert getattr(module,key) is original
        return {},dict(tick=100+index)
    def cycle(model, case, report, index, selector, move, observe, **kwargs):
        assert getattr(module,key) is original
        observe(index,side_plan.targets(case)[index],False)
        used.append(getattr(module,key))
    monkeypatch.setattr(side_policy,"cycle",cycle)
    with study.installed(target,strategy) as marker:
        assert side_plan.VERSION != study.BASE
        for i in range(len(side_plan.targets(case))):
            side_policy.cycle(None, case, {}, i, "adaptive", None, exposure)
            assert getattr(module,key) is original
        assert marker["activation"]["tick"]==99+target
    assert side_policy.cycle is cycle and side_plan.VERSION==study.BASE
    assert used==[alternative if strategy=="mask" and i==target-1 else original for i in range(len(used))]


def test_real_adaptive_refusal_happens_in_target_cycle_and_does_not_fallback(monkeypatch):
    case = study.side_trial.make_case("A3",101)
    controls, decisions = [], []
    def evaluate(model,frame,previous=None):
        assert study.side_yaw._search is study.mask_baseline.fruit_candidate
        raise ValueError("side_vision_unknown_finger_volume")
    monkeypatch.setattr(study.side_yaw,"evaluate",evaluate)
    def observe(index,name,second):
        decisions.append(dict(tick=len(controls)))
        return {},decisions[-1]
    old = study.side_yaw._search
    with study.installed(3,"mask") as marker:
        _,reason = side_policy.cycle(None,case,{},2,"adaptive",
            lambda p:controls.extend(p.segments),observe)
    assert reason==decisions[0]["refusal"]=="side_vision_unknown_finger_volume"
    assert len(decisions)==1 and marker["activation"]["tick"]==controls.count("survey")
    assert "close" not in controls and study.side_yaw._search is old


def _lamp_episode(folder, *, disturbed=False):
    case,data,records = lamp_exchange(folder)
    if disturbed:
        data["old_lamp"][-10:,1] += .025
    score = side_score.score(case,case,data)
    targets = side_stages._manifest(folder,case,case,data,score,records)
    return dict(case=case,scene=case,data=data,row=dict(targets=targets,success=score["success"],
                                                       outcome=score["outcome"]))


def test_i3_second_grasp_keeps_old_lamp_and_excludes_later_disturbance(tmp_path):
    ep = _lamp_episode(tmp_path,disturbed=True)
    score = audit.segment(ep,2)
    assert score["closure"] and score["grasp"] and score["eligible"]
    assert score["switch_tick"] < score["confirmed_s"]*study.side_trial.HZ < score["stop_exclusive"]
    assert not score["full_success"] and score["full_grasp"] is None
    assert score["full_outcome"]=="old_disturbed_after_release"
    ep["row"]["targets"][0]["gate"]["next_allowed"] = False
    with pytest.raises(ValueError,match="prior delivery"):
        audit.segment(ep,2)


def test_previously_unreached_target_not_counted_as_refusal():
    row = dict(targets=[{},dict(target="missing",closure_commanded=False,observations=[],grasp_success=None)],
               success=False,outcome="old_lost_in_transit")
    result = audit.segment(dict(case={},scene={},row=row,data={}),2)
    assert result["status"]=="not_entered" and result["grasp"] is None and not result["eligible"]


def test_fruit_local_measurement_begins_with_first_exposure_and_ends_before_carry(monkeypatch):
    name = "/World/fruit"
    item = dict(target=name,closure_commanded=True,grasp_success=True,
                observations=[dict(tick=6,refusal=None),dict(tick=8,refusal=None)],
                stages={"grasp":dict(eligible=True,start_tick=4,stop_exclusive=12)})
    row = dict(targets=[dict(gate=dict(next_allowed=True)),item],success=True,outcome="delivery_success")
    data = stream()
    data["fruit"][:6,1] = .004
    data["fruit"][12:,1] = .150
    scene = dict(anchors={name:[0.,0.,0.]},objects={name:[0.,0.,0.]})
    episode = dict(case={"job":"A3"},scene=scene,row=row,data=data)
    def original(case,scene,prefix,**kwargs):
        assert len(prefix["t"]) == 12
        return dict(cycles=[dict(target=name,stages={"grasp":True})])
    def local(case,scene,trace,phases,side_entry):
        assert side_entry and phases==["pick"]*6
        assert np.all(trace[:,2]==0.) and trace[0,0]==0.
        return dict(stages={"grasp":False},max_extraction_m=.099,continuous_hold_s=.4)
    monkeypatch.setattr(audit.side_score,"score",original)
    monkeypatch.setattr(audit.workcell,"score",local)
    result = audit.segment(episode,2)
    assert result["status"]=="failed_after_close" and result["exposures"]==2
    assert result["full_grasp"] and not result["grasp"]
    data["fruit"][6,1]=.02
    assert audit.segment(episode,2)["status"]=="invalid_entry"


def _episode(folder, uid):
    folder.mkdir()
    (folder/"settle.json").write_text("{}")
    image = dict(depth=np.ones((3,3)), mask=np.ones((3,3),bool), K=np.eye(3), camera_to_world=np.eye(4),
                 rgb=np.zeros((3,3,3),np.uint8))
    for k in (1,2):
        np.savez(folder/f"wrist_{k}.npz",**image)
    setup=dict(job="A3",seed=101,station_jitter=False)
    targets = [dict(observations=[dict(file=f"wrist_{k}.npz",tick=k*3)]) for k in (1,2)]
    targets[1]["observations"].append(dict(file="not_yet_taken.npz",tick=11))
    row = dict(setup=setup,video="not_recorded",sha256={"nmpc.csv":uid,"states.npz":"states"},targets=targets)
    return dict(case={"job":"A3"},scene={},folder=folder,row=row,actors=["fruit","neighbor"],data=stream(),
                allocation=np.zeros((audit.HZ+16,18)))


@pytest.mark.parametrize("key",["future","prior_mask","first_depth","color","neighbor","allocation","same_archive"])
def test_same_seed_does_not_establish_same_physical_and_sensor_history(tmp_path,monkeypatch,key):
    left = _episode(tmp_path/"source","A")
    right = _episode(tmp_path/"peer","B")
    monkeypatch.setattr(audit,"segment",lambda *args:dict(switch_tick=6,pick_start=5,eligible=True))
    if key=="future":
        right["data"]["reference"][6:] += .15
        right["data"]["fruit"][7:,1] += .058
    elif key in ("prior_mask","first_depth","color"):
        path = right["folder"]/("wrist_1.npz" if key=="prior_mask" else "wrist_2.npz")
        with np.load(path) as frame:
            changed=dict(frame)
        changed[dict(prior_mask="mask",first_depth="depth",color="rgb")[key]][0,0] = 0 if key!="color" else 1
        np.savez(path,**changed)
    elif key=="neighbor":
        right["data"]["neighbor"][6,1] += .001
    elif key=="allocation":
        right["allocation"][audit.HZ+5,0] += 1.e-8
    else:
        right=left
    report = audit.compare(left,right,2)
    assert report["same_seed"] and report["matched"]==(key in ("future","color"))
    if key=="neighbor":
        assert report["errors"]["passed"] and not report["exact_physical_prefix"]
    if key=="same_archive":
        assert report["status"]=="duplicate_evidence"
    json.dumps(report,allow_nan=False)


def test_matched_refusal_is_one_failure_unmatched_not_in_denominator():
    rows=[dict(strategy="mask",status="matched",matched=True,reference={"grasp":True},
               branch=dict(status="refused",grasp=False,full_success=False)),
          dict(strategy="mask",status="entry_mismatch",matched=False),
          dict(strategy="mask",status="worker_failed",matched=False),
          dict(strategy="repeat",status="reference_not_entered",matched=False)]
    mask,repeat=audit.summarize(rows)
    assert mask["matched"]==mask["lost"]==1 and mask["branch_grasp_rate"]==0.
    assert repeat["matched"]==0 and repeat["branch_grasp_rate"] is None
