"""Clock-only admission, frozen offsets, physical pairing and unfiltered denominators."""
import json

import numpy as np
import pytest

from scripts import x650_clocked_recovery as c


def nominal(seed):
    case = c.runner.workcell.make_case(seed,"K1")
    start = np.asarray(case["layout"]["meat_can"][:3])
    start[2] += .25
    grasp = dict(center=start-[0,0,.21],yaw=.05)
    return c.delivery.trajectory(c.X650Model("tilt"), start, c.delivery.ARM, grasp, case["destination"])


@pytest.mark.parametrize("seed", c.MM)
def test_offset_is_a_continuous_reference_change_only(seed):
    plan = nominal(seed)
    base = c.path(seed,plan,"nominal")
    x = c.path(seed,plan,"diagonal")
    correction = -np.asarray(c.MM[seed])*.001
    y = c.path(seed,plan,"diagonal",correction)
    k, start = c.p.HANDOFF,c.p.START
    for m,n in zip(base,x):
        assert np.array_equal(m[:start],n[:start])
    for m,n in zip(x,y):
        assert np.array_equal(m[:k],n[:k])
    assert np.allclose(x[2][k,:2]-base[2][k,:2], -correction)
    assert np.allclose(y[2][k+c.p.EXTRA:],base[2][k+c.p.EXTRA:])
    assert np.max(np.linalg.norm(np.diff(y[2][start:k+c.p.EXTRA],axis=0),axis=1))*120 <= .15
    with pytest.raises(ValueError):
        c.path(seed,plan,"diagonal",[.31,0])


def test_no_read_of_private_state_or_label():
    class Opaque:
        def __getattribute__(self,name):
            raise AssertionError("Private state inspected")
        def __getitem__(self,k):
            raise AssertionError("Private state inspected")
        def __len__(self):
            return c.p.HANDOFF+1
    hidden=Opaque()
    original=c.runner.protocol
    with c.context(1002):
        assert c.runner.protocol.classify(hidden,hidden,hidden,hidden)==dict(
            verified=True,scope="elapsed_time_only",tick=c.p.HANDOFF)
        with pytest.raises(ValueError):
            c.runner.protocol.classify(hidden,hidden,[],hidden)
    assert c.runner.protocol is original


@pytest.mark.parametrize("arm",["rules","model"])
def test_schedule_must_be_complete_and_immutable(tmp_path,arm):
    info = dict(model="local-fixture",torch="test",transformers="test",device="cpu",dtype="torch.float32",
                threads=2,generation="greedy",config_sha256="0"*64,max_new_tokens=12,startup_s=.3,
                **{"class":"Qwen3VLForConditionalGeneration"})
    check = dict(config_sha256="0"*64,weights=dict(files=1,sha256="1"*64),
                 processor=dict(files=2,sha256="2"*64))
    plan = c.schedule(arm,"a"*64,*((info,check) if arm=="model" else ()))
    assert len(plan["episodes"])==(24 if arm=="rules" else 12)
    assert plan["config"]["observation_policy"]=="depth_evidence_v4"
    f=tmp_path/"schedule.json"
    f.write_text(json.dumps(plan))
    assert c.read_plan(tmp_path)==plan
    plan["episodes"][0]["condition"]="nominal" if plan["episodes"][0]["condition"]!="nominal" else "diagonal"
    f.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        c.read_plan(tmp_path)


def test_nonanswers_and_failures_stay_in_denominator():
    rows=[dict(seed=s,condition="diagonal",agent="compact",asked=i>0,valid=i>1,
               moved=i>1,held=i>1,pre_zone=False,pre_error_mm=190,
               success=i>0,outcome="no_grasp" if i==0 else "delivery_success")
          for i,s in enumerate(c.MM)]
    m=c.metrics(rows)["diagonal-compact"]
    assert (m["n"],m["asked"],m["valid"],m["success"],m["valid_success"])==(6,5,4,5,4)
    with pytest.raises(ValueError):
        c.metrics(rows[:-1])


def test_physical_match_does_not_hide_command_changes(monkeypatch):
    monkeypatch.setattr(c.p,"compare",lambda a,b,t: {"passed":True})
    a,b=({"flight":np.zeros((12,29))} for _ in range(2))
    b["flight"][2,22]=3.
    same=c.audit_pair(a,b,2)
    changed=c.audit_pair(a,b,10)
    assert same["commands_equal"] and not changed["commands_equal"]
    assert changed["peak_delta"]==[3.,0.,0.,0.,0.,0.,0.]
    assert not c.audit_pair(None,a,2)["paired"]
