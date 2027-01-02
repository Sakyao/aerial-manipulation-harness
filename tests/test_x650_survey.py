"""Fixed side-view reset is shared across missions in a map, with no instance channel."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import side_survey as survey, side_trial, rgbd, shelf
from ambench_harness.x650.model import X650Model
from scripts.diagnostics import x650_survey


def test_static_initial_independent_of_seed_target_and_layout():
    positions=[]
    for jobs in (("K2","K3"),("A2","A3"),("I1","I2","I3")):
        entries=[]
        for job in jobs:
            for seed in (1702,2200,2708):
                case=side_trial.make_case(job,seed)
                value=survey.initial(None,case,None)
                case.update(seed=-700,job="unknown",target="nothing",seat=[123,456,789],inspection_lanes=[])
                assert np.array_equal(survey.initial(None,case,{"objects":None}),value)
                entries.append(value)
        assert np.allclose(entries,entries[0])
        positions.append(tuple(entries[0]))
    assert len(set(positions))==3
    with pytest.raises(ValueError):
        survey.initial(None,{"family":"other"},None)


def current():
    with shelf.work_orders():
        case=side_trial.make_case("K2",2200)
    model=X650Model("tilt")
    initial=survey.initial(model,case,None)
    arm=survey.side_plan.posture(model)[1]
    state=(initial,np.eye(3),np.zeros(3),np.zeros(3),arm,[.031,.031],np.zeros(4))
    return model,case,state


def sensor(*args):
    return dict(rgb=np.zeros((384,384,3),np.uint8),depth=np.ones((384,384),np.float32),
                K=rgbd.wrist_intrinsics(),camera_to_world=np.zeros((4,4)),frame=33)


def test_wrist_odometry_and_no_instance_label(monkeypatch):
    model,case,state=current()
    calls=[]
    def camera(*args,**kw):
        calls.append(kw)
        return sensor()
    plant=SimpleNamespace(sim=None,scene=None)
    monkeypatch.setattr(rgbd,"snapshot",camera)
    frame=survey.observe(plant,model,state)
    assert calls==[dict(target=None)]
    assert set(frame)=={"rgb","depth","K","camera_to_world"}
    assert np.allclose(frame["camera_to_world"],rgbd.wrist_pose(model,state))
    for key in ("mask","target","instance","landmark","seed","task"):
        monkeypatch.setattr(rgbd,"snapshot",lambda *a,**kw:dict(sensor(),**{key:1}))
        with pytest.raises(ValueError,match="private"):
            survey.observe(plant,model,state)


def test_no_success_metric_for_single_survey_and_tamper_rejected(tmp_path,monkeypatch):
    model,case,state=current()
    plant=SimpleNamespace(sim=None,scene=None,state=lambda:state)
    calls=[]
    control=SimpleNamespace(step=lambda *a:calls.append(a),controller=SimpleNamespace(save=lambda root:{}))
    monkeypatch.setattr(survey,"make_control",lambda *args,**kw:control)
    monkeypatch.setattr(rgbd,"snapshot",lambda *args,**kw:sensor())
    (tmp_path/"case.json").write_text(json.dumps(case))
    result=survey.preflight(plant,model,case,"solver",tmp_path,False,"stable",True)
    assert result["kind"]=="survey_only" and "success" not in result and len(calls)==survey.HZ
    assert all(np.array_equal(cmd[1],state[0]) for cmd in calls)
    p=tmp_path/"result.json"
    p.write_text(json.dumps(result))
    assert x650_survey.verify(tmp_path)["seed"]==2200
    for edit in (dict(kind="trial"),dict(success=True),dict(desired=[1,2,3]),dict(sha256="0"*64),
                 dict(base=[4,5,6]),dict(ticks=10)):
        p.write_text(json.dumps(dict(result,**edit)))
        with pytest.raises(ValueError):
            x650_survey.verify(tmp_path)
    payload=sensor()
    payload.pop("frame")
    payload.update(camera_to_world=rgbd.wrist_pose(model,state),other=1)
    np.savez_compressed(tmp_path/"survey.npz",**payload)
    p.write_text(json.dumps(dict(result,sha256=digest(tmp_path/"survey.npz"))))
    with pytest.raises(ValueError):
        x650_survey.verify(tmp_path)


def test_survey_has_same_work_orders_without_the_expert():
    p=side_trial.plan
    original=p.transfer
    with shelf.work_orders():
        for j in shelf.JOBS:
            case=side_trial.make_case(j,2200)
            assert case["version"]==shelf.VERSION and case["target"]==shelf.TARGET
            assert case["destination"]==list(side_trial.missions.MEAT_SHELF[3])
            assert p.transfer is original
    with shelf.installed("geometry"):
        assert p.transfer is not original
        assert side_trial.make_case("K2",2200)["target"]==shelf.TARGET
    assert p.transfer is original
