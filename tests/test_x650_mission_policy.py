"""Counterexamples, calibrated sensor scenes and a bounded visual task list."""
import ast
from functools import partial
import inspect
import json

import numpy as np
import pytest

from ambench_harness.x650 import horizontal_policy as h, horizontal_trial as trial, rgbd
from ambench_harness.x650 import mission_policy as agent, mission_score as judge, slide_tool as slide
from ambench_harness.x650 import side_plan as motion, shelf, side_trial
from scripts import x650_horizontal as cli


def panel(distance=.94,*,width=.48,blocked=False):
    model=h.X650Model("tilt")
    tcp,arm=motion.posture(model)
    state=(np.zeros(3),np.eye(3),None,None,arm,None,None)
    T=rgbd.wrist_pose(model,state)
    K=rgbd.wrist_intrinsics()
    y,x=np.indices((384,384))
    rays=(np.stack((x,y,np.ones_like(y)),-1)@np.linalg.inv(K).T)@T[:3,:3].T
    z=np.full((384,384),np.inf,np.float32)
    def patch(d,uy,uz,w,t):
        depth=(d+tcp[0]-T[0,3])/rays[:,:,0]
        p=T[:3,3]+depth[...,None]*rays-tcp
        inside=(abs(p[:,:,1]-uy)<w/2)&(abs(p[:,:,2]-uz)<t/2)&(depth>0)
        z[inside]=np.minimum(z[inside],depth[inside])
        return np.column_stack((x[inside],y[inside])).mean(axis=0).round().astype(int).tolist()
    patch(distance,0.,0.,width,.42)
    xy=patch(distance-.08,0.,0.,.034,.185)
    if blocked:
        patch(distance-.06,.14,0.,.05,.06)
    return model,dict(rgb=np.zeros((384,384,3),np.uint8),depth=z,K=K,camera_to_world=T),tcp,xy


def test_no_task_input_or_expert_action():
    for module in (agent,slide):
        tree=ast.parse(inspect.getsource(module))
        fields={n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and type(n.value)==str}
        accesses={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)}
        assert not fields&{"K1","K2","K3","A1","A2","A3","I1","I2","I3","job","case","target","objects","seed","reward"}
        assert not accesses&{"score","transfer","access","start","observation_prefix","station","retry","make_case"}
    model,f,tcp,_=panel()
    packet=dict(f,tcp=tcp)
    req=dict(kind="inventory",raw="[]",allow_slide=True)
    for name in ("job","target","seed","objects","reward","layout","mask","instance","calibration_hint"):
        with pytest.raises(ValueError,match="Unexpected"):
            agent.evaluate(model,req,{**packet,name:None})
        with pytest.raises(ValueError,match="Unexpected"):
            agent.evaluate(model,{**req,name:None},packet)
    assert agent.request(req,packet)==(dict(skill="stop",reason="empty_agenda"),{})


@pytest.mark.parametrize("text",[
    "[]",'["slide",-1,2,"left"]','["slide",3,4,"down"]','["slide",4,false,"right"]',
    '["slide",5,6,"left",3]', '[1,2,3,4,"lift"] go', '[1,2,3,4,5,"lift"]',
    '[1,2,3,4,5,6,7,8,9,10,"pull"]','[1,2,3,4,"turn"]','[1,2,3,4.0,"pull"]',None])
def test_invalid_model_response_is_a_terminal_refusal(text):
    calls=[]
    model,f,tcp,_=panel()
    def ask(kind,prompt,rgb):
        calls.append(kind)
        return text
    events,t,starts=agent.execute("sam","One item",lambda *a:dict(f,tcp=tcp),ask,None,
        partial(agent.evaluate,model),None,decode=trial.route,fingers=None)
    assert not t and not starts and len(events)==1 and calls==["inventory"]
    assert events[-1]["action"]["skill"]=="stop"


def test_inventory_needs_distinct_items_and_one_receptacle():
    values=agent.parse('[10,20,120,50,500,220,720,110,"pull"]',(384,384))["sources"]
    assert values==[[10,20,720,110,"pull"],[120,50,720,110,"pull"],[500,220,720,110,"pull"]]
    model,f,tcp,_=panel()
    f["rgb"][:]=[20,240,18]
    f["depth"][:]=1.
    with pytest.raises(h.camera.Abstain,match="duplicate_source"):
        agent.inventory(model,f,tcp,'[120,202,121,202,765,333,"pull"]',True)


@pytest.mark.parametrize("direction,sign",[("left",1.),("right",-1.)])
@pytest.mark.parametrize("width",[.32,.48])
def test_slide_scales_with_measured_geometry(direction,sign,width):
    m,f,tcp,xy=panel(width=width)
    a,p=slide.propose(m,f,tcp,xy,direction)
    assert abs(a["geometry"]["width_m"]-width)<.006
    assert abs(a["geometry"]["travel_m"]-.75*width)<.006
    assert a["proof"]["leading_pad"]==int(sign>0.)
    assert np.allclose(p.tcp[0],p.tcp[-1]) and sign*(p.tcp[p.segments=="slide"][-1,1]-a["contact"][1])>0.
    assert len(agent._slide(vars(p),tcp))<=slide.LIMIT*motion.HZ
    p.grip[140]=0.
    with pytest.raises(ValueError,match="Invalid slide"):
        agent._slide(vars(p),tcp)


def test_visible_obstacle_vetoes_push_and_no_click_relocation():
    model,f,tcp,xy=panel(blocked=True)
    before=f["depth"].copy()
    with pytest.raises(h.camera.Abstain,match="obstacle"):
        slide.propose(model,f,tcp,xy,"left")
    assert np.array_equal(f["depth"],before)
    with pytest.raises(h.camera.Abstain):
        slide.propose(model,f,tcp,[0,0],"left")


def test_only_one_slide_even_if_the_model_repeats_its_answer():
    m,f,tcp,xy=panel()
    cmd=json.dumps(["slide",*np.rint(np.array(xy)*1000/383).astype(int).tolist(),"left"])
    calls=[]
    events,n,starts=agent.execute("depth","Slide then move",lambda *a:dict(f,tcp=tcp),
        lambda *a:cmd,None,partial(agent.evaluate,m),lambda *a:calls.append(a[3]),
        decode=trial.route,fingers=None)
    assert n>0 and calls==[0] and not starts
    assert [e["kind"] for e in events]==["inventory","after_slide"]
    assert events[-1]["action"]==dict(skill="stop",reason="access_budget_spent")


def run_list(*,closed=False,repeat=False):
    """Short synthetic commands exercise dispatch only. No simulated success."""
    m,f,tcp,_=panel()
    locs=[dict(item=[1.,y,0.],receiver=[1.,1.,0.],motion="pull",color=[1,200,15],pixels=[[5,5],[20,5]])
          for y in (0.,.2,.4)]
    moves=[]
    def invoke(req,obs):
        path=motion.Route(tcp)
        path.wait("approach","inspect",.1)
        kind=req["kind"]
        if kind=="inventory":
            return dict(skill="inspect_receiver",locations=locs),vars(path.finish())
        if kind=="landing":
            return dict(skill="inspect_source",receiver={}),vars(path.finish())
        if kind=="remaining":
            if closed:
                return agent.evaluate(m,req,obs)
            return dict(skill="inspect_source"),vars(path.finish())
        assert kind=="contact"
        i=locs.index(req["location"])
        if i==0:
            return dict(skill="stop",reason="unobserved"),{}
        path=motion.Route(tcp)
        for phase in ("pick","carry","lower","open","retreat"):
            path.wait(phase,phase,.05)
        center=locs[1 if repeat else i]["item"]
        return dict(skill="pick_deliver",grasp=dict(center=center)),dict(vars(path.finish()),mask=f["depth"]>0.)
    events,n,starts=agent.execute("depth","Collect three things",lambda *a:dict(f,tcp=tcp),
            lambda *a:'[]',None,invoke,lambda t,p,mask,i:moves.append((p.phases[0],i)),
            decode=trial.route,fingers=lambda t:[.005,.006] if closed else [.031,.031])
    return events,starts,[i for phase,i in moves if phase=="pick"]


def test_first_refusal_never_retried_next_new_orders_may_run():
    events,starts,attempts=run_list()
    assert [s["issued"] for s in starts]==[False,True,True] and attempts==[1,2]
    assert len(events)==7 and events[-1]["kind"]=="contact_3"
    events,starts,attempts=run_list(closed=True)
    assert len(starts)==1 and attempts==[] and events[-1]["action"]["reason"]=="unreleased_payload"
    events,starts,attempts=run_list(repeat=True)
    assert attempts==[1] and events[-1]["veto"]=="ambiguous_or_repeated_contact"


def test_judge_associates_before_reading_success():
    scene=dict(objects={"foo":[1.,0.,1.],"bar":[1.,.13,1.]})
    assert judge.assignment(scene,[[1.,.14,1.],[1.,.065,1.],[1.,.01,1.],[2.,0.,1.]])==[
        "bar",None,"foo",None]


@pytest.mark.parametrize("job,required",[("K2",1),("K3",1),("A2",1),("A3",3)])
def test_unstarted_orders_keep_whole_denominator(job,required):
    with shelf.work_orders():
        case=side_trial.make_case(job,123)
    events=[dict(action=dict(skill="stop",reason="empty_agenda"),raw="[]")]
    r=judge.score(case,{}, {},events,0,[])
    assert not r["success"] and r["required"]==required and not r["entered"] and not r["grasped"]
    assert r["stop_reason"]=="empty_agenda" and r["model_calls"]==1


def test_agenda_requires_explicit_protocol(tmp_path,capsys):
    (tmp_path/"config.json").write_text("{}")
    out=tmp_path/"out"
    args=["run","--seed","2400","--gpu","0","--model-gpu","1","--model",str(tmp_path),
          "--kit-roots",str(tmp_path/"kit"),"--arc-solver",str(tmp_path),"--output",str(out),"--dry-run"]
    with pytest.raises(SystemExit):
        cli.main(args+["--jobs","K3"])
    assert cli.main(args+["--agenda"])==0
    plan=json.loads(capsys.readouterr().out)
    assert plan["protocol"]==agent.PROTOCOL and plan["jobs"]==list(judge.JOBS)
    assert len(plan["cells"])==4 and not out.exists() and "slide_tool.py" in plan["sources"]
