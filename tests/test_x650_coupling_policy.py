"""Observable recesses, moving wrists, command envelopes and post-flight scoring."""
import ast
from functools import partial
import inspect
import json

import pytest

import numpy as np
from scripts import x650_horizontal as cli
from ambench_harness.x650 import horizontal_trial, high_lamp
from ambench_harness.x650 import coupling_policy as policy, coupling_motion as ctrl
from ambench_harness.x650 import coupling_geometry as fit, coupling_score as judge, horizontal_policy as h
from ambench_harness.x650 import rgbd, side_plan as path


def image(down=False):
    model=h.X650Model("tilt")
    arm=ctrl.DOWN if down else path.posture(model)[1]
    tcp=model.fk(arm=arm)["gripper_tcp_link"][:3,3]
    k=rgbd.wrist_intrinsics()
    t=rgbd.wrist_pose(model,(np.zeros(3),np.eye(3),None,None,arm,None,None))
    y,x=np.indices((384,384))
    rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(k).T@t[:3,:3].T
    frame=dict(rgb=np.zeros((384,384,3),np.uint8),depth=np.full((384,384),np.inf,np.float32),
               camera_to_world=t,K=k)

    def add(center,size,color=(85,95,95)):
        center=np.asarray(center)
        a=(center-np.asarray(size)*.5-t[:3,3])/rays
        b=(center+np.asarray(size)*.5-t[:3,3])/rays
        near=np.minimum(a,b).max(axis=2)
        far=np.maximum(a,b).min(axis=2)
        valid=(near<=far)&(near>0)&(near<frame["depth"])
        frame["depth"][valid]=near[valid]
        frame["rgb"][valid]=color

    return model,frame,tcp,add


def socket(dx=.34,off=.02,empty=False,opening=(.034,.018)):
    model,f,tcp,add=image()
    point=tcp+[dx,off,-.105]
    w,z=opening
    reach=.018
    add(point+[reach+.005,0.,0.],[.01,.09,.085])
    for side in (-1,1):
        add(point+[reach/2,side*(w/2+.009),0.],[reach,.018,z+.036])
        add(point+[reach/2,0.,side*(z/2+.009)],[reach,w,.018])
    if empty:
        add(point+[reach/2,0.,0.],[reach,w,z])
    return model,f,tcp,point


def guides(gap=.025,offset=.018,missing=False):
    model,f,tcp,add=image(True)
    color=[25,155,63]
    point=tcp+[-.145,.006,-.38]
    add(point-[0.,0.,.005],[.225,.202,.01],color)
    for side in ([1] if missing else [-1,1]):
        add(point+[offset,side*gap/2,.008],[.046,.009,.016])
    return model,f,tcp,dict(color=color,receiver=point.tolist()),point+[offset,0.,.016]


@pytest.mark.parametrize("dx,off,span",[(.31,.042,(.034,.018)),(.34,0.,(.044,.021)),(.425,-.036,(.031,.019))])
def test_measured_opening_and_visible_depth(dx,off,span):
    m,f,p,a=socket(dx,off,opening=span)
    result=fit.face(f,a+[.01,.005,.025])
    assert result["kind"]=="recess"
    assert np.linalg.norm(result["center"]-a)<.0015
    assert abs(result["depth_m"]-.018)<.0005
    assert np.max(np.abs(result["width_height_m"]-np.array(span)))<.004
    # Translate map and camera by the same arbitrary distance.
    shift=np.array([.41,-.33,.15])
    f["camera_to_world"][:3,3]+=shift
    other=fit.face(f,a+shift+[.01,.005,.025])
    assert np.linalg.norm(other["center"]-shift-result["center"])<.0001


def test_no_granted_socket_for_painted_or_partial_recess():
    m,f,p,a=socket(empty=True)
    with pytest.raises(h.camera.Abstain):
        fit.face(f,a)
    m,f,p,a=socket()
    f["depth"][:,160:230]=np.inf
    with pytest.raises(h.camera.Abstain):
        fit.face(f,a)


@pytest.mark.parametrize("off",[-.012,.018])
def test_two_measured_guides_required(off):
    m,f,tcp,loc,point=guides(offset=off)
    site=fit.rails(f,loc)
    assert site["kind"]=="guides" and abs(site["separation_m"]-.025)<.001
    assert np.linalg.norm(site["center"]-point)<.001
    m,f,tcp,loc,point=guides(missing=True)
    with pytest.raises(h.camera.Abstain,match="guides"):
        fit.rails(f,loc)


def test_computation_uses_visible_length_not_a_fixed_insertion_depth():
    example=dict(center=[.5,0.,.52],offset=[0.,.004,-.003],back_m=-.046,front_m=.038,
                 section=dict(radius_m=.022))
    for depth in (.014,.026):
        for reach in (.038,.041):
            goal=fit.site(dict(example,front_m=reach),dict(kind="recess",depth_m=depth,center=[1.4,.7,.8]))
            assert np.allclose(goal,[1.4+depth-fit.MARGIN-reach,.704,.797])
    location=fit.vacated(example)
    assert np.allclose(fit.site(example,location),[.5,.004,.517])
    with pytest.raises(h.camera.Abstain,match="incompatible"):
        fit.site(dict(example,section=dict(radius_m=.015)),location)
    with pytest.raises(h.camera.Abstain,match="guide_gap"):
        fit.site(example,dict(kind="guides",center=[0.,0.,.2],separation_m=.080))


def test_wrist_change_holds_the_base_and_never_closes():
    m,f,p,_=socket()
    a,cmd=ctrl.incline(m,f,p)
    r=ctrl.decode(m,a["skill"],cmd,p,False)
    pos,vel=r.base(ctrl.offsets(m,cmd["arm"]))
    assert np.ptp(pos,axis=0).max()<1.e-8
    assert np.max(np.abs(vel))<1.e-8 and np.max(abs(r.velocity))>.02
    assert np.all(r.grip==path.OPEN)
    with pytest.raises(ValueError,match="transition"):
        ctrl.decode(m,a["skill"],cmd,p,True)
    for field in ("grip","arm","tcp"):
        copy={k:v.copy() for k,v in cmd.items()}
        copy[field][213]+=.01
        with pytest.raises(ValueError):
            ctrl.decode(m,a["skill"],copy,p,False)


def test_flight_with_varying_offsets_supports_yaw():
    pos=np.tile([1.,1.,1.],(12,1))
    zeros=np.zeros(12)
    r=path.Schedule(pos,zeros,zeros,zeros,np.linspace(0.,.2,12))
    offset=np.tile([.2,0.,.4],(12,1))
    assert all(np.allclose(x,y) for x,y in zip(r.base(offset),r.base(offset[0])))
    with pytest.raises(ValueError):
        r.base(offset[:-1])


def test_policy_rejects_external_fields_and_metadata():
    for module in (fit,ctrl,policy):
        tree=ast.parse(inspect.getsource(module))
        fields={n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and type(n.value)==str}
        calls={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)}
        assert not fields&{"K1","K2","K3","A1","A2","A3","I1","I2","I3","case","seed","job","actors","objects",
                           "old_lamp","new_lamp","supply","seat","recycle"}
        assert not calls&{"make_case","start","station","nominal_pick","score","installed","retry"}
    model,f,p,_=socket()
    packet=dict(f,tcp=p)
    q=dict(kind="survey",raw="[]")
    assert policy.request(q,packet)==(dict(skill="stop",reason="no_visible_work"),{})
    for k in ("seed","job","axis","socket","seat","goal","objects","action","score","truth","mask","instance"):
        with pytest.raises(ValueError):
            policy.evaluate(model,dict(q,**{k:1}),packet)
        with pytest.raises(ValueError):
            policy.evaluate(model,q,dict(packet,**{k:1}))


@pytest.mark.parametrize("raw",["[]","[] okay",'[2,4,6,8,"push","lower"]','[3,4,150,200,"pull","later"]',
                 '[0,0,0,0,"pull","lower"]','[0,0,1001,500,"pull","lower"]',
                 '[0,true,110,500,"pull","insert"]','[1,2,3,4,5]'])
def test_no_hidden_fallback(raw):
    m,f,p,_=socket()
    called=[]
    events,ticks=policy.execute(m,"depth","An order",lambda *a:dict(f,tcp=p),
             lambda label,*a:called.append(label) or raw,None,partial(policy.evaluate,m),None,fingers=None)
    assert not ticks and len(events)==1 and events[0]["action"]["skill"]=="stop"
    assert called==["overview_wrist"]


@pytest.mark.parametrize("wrapper", ["{}", "[{}]", "```json\n[{}]\n```"])
def test_whole_transfer_records_keep_the_same_semantics(wrapper):
    _,f,_,_=image()
    f["depth"][:]=1.1
    first='[210,400,760,610,"lift","lower"]'
    second='[540,220,210,400,"pull","insert"]'
    raw=wrapper.format(first+","+second)
    flat=first[:-1]+","+second[1:]
    assert policy.locations(f,raw)==policy.locations(f,flat)
    with pytest.raises(h.camera.Abstain):
        h.camera.coordinate_list(raw, "invalid_reply")
    # Grouping cannot bypass the same depth gate or trigger a substitute point.
    f["depth"][:]=4.2
    with pytest.raises(h.camera.Abstain,match="missing_range_at_click"):
        policy.locations(f,raw)


@pytest.mark.parametrize("bad", [
    '[540,220,210,400,"pull"]', '[540,220,210,400,"pull","insert",9]',
    '[540,220,210,400,"push","insert"]', '[true,220,210,400,"pull","insert"]',
    '[540,220,210,400.0,"pull","insert"]', '[540,220,210,1001,"pull","insert"]',
    '[540,220,210,400,"pull","insert"] extra', '[540,220],[210,400],"pull","insert"',
    '[540,220,210,400,"pull","insert"],[20,40,302,900,"lift","lower"]',
    '[210,400,250,450,"pull","insert"]',
])
def test_grouped_transfer_preserves_refusals_and_does_not_request_again(bad):
    model,frame,tcp,_=image()
    frame["depth"][:]=1.1
    calls=[]
    def ask(label,*args):
        calls.append(label)
        return '[210,400,760,610,"lift","lower"],'+bad
    events,ticks=policy.execute(model,"depth","An order",lambda *a:dict(frame,tcp=tcp),
        ask,None,partial(policy.evaluate,model),None,fingers=None)
    assert calls==["overview_wrist"]
    assert ticks==0 and len(events)==1 and events[0]["action"]["skill"]=="stop"


def test_verbs_and_locations_follow_public_answer():
    m,f,p,add=image()
    f["depth"][:]=1.1
    records=policy.locations(f,'[210,400,760,610,"lift","lower",540,220,210,400,"pull","insert"]')
    assert records[0]["motion"]=="lift" and records[1]["delivery"]=="insert"
    assert records[0]["item"]==records[1]["receiver"]
    with pytest.raises(h.camera.Abstain,match="duplicate_source"):
        policy.locations(f,'[210,400,760,610,"lift","lower",210,400,180,900,"pull","insert"]')
    loc=records[1]
    action,commands=policy.evaluate(m,dict(kind="position",location=loc,memory=[],fingers=[.031,.031]),dict(f,tcp=p))
    assert not commands and action["reason"]=="uninspected_destination"
    action,commands=policy.evaluate(m,dict(kind="position",location=loc,memory=[],fingers=[.014,.014]),dict(f,tcp=p))
    assert not commands and action["reason"]=="unreleased_payload"


def test_inspection_refines_only_a_local_unique_protrusion():
    _,f,_,_=image()
    f["depth"][:]=2.
    f["camera_to_world"]=np.eye(4)
    pixel=(188,150)
    def locate():
        return fit.inspection_anchor(f,pixel,[0.,0.,-1.],.06)
    direct=h._sample(f,pixel)[0]
    assert np.allclose(locate(),direct)
    f["depth"][148:153,198:203]=1.84
    cloud,_=h.camera.project(f)
    assert np.allclose(locate(),cloud[150,200])
    f["camera_to_world"][:3,3]=[.33,-.5,.4]
    assert np.allclose(locate(),cloud[150,200]+[.33,-.5,.4])
    f["depth"][148:153,174:179]=1.81
    with pytest.raises(h.camera.Abstain,match="ambiguous_inspection_feature"):
        locate()
    f["depth"][:]=2.
    f["depth"][148:153,204:211]=1.84  # cap clipped by the optical search window
    assert np.allclose(locate(),h._sample(f,pixel)[0])
    f["depth"][pixel[1],pixel[0]]=np.inf
    with pytest.raises(h.camera.Abstain,match="missing_range"):
        locate()


def test_transit_remembers_obstacles_outside_the_current_view():
    model,old,tcp,add=image()
    arm=path.posture(model)[1]
    route=path.Route(tcp)
    route.move("approach","inspect",tcp+[.62,0.,0.],.16,hold=1.)
    route=route.finish()
    joints=np.broadcast_to(arm,(len(route),3))
    add(tcp+[1.3,0.,0.],[.05,.75,.75])
    assert ctrl.check_survey(model,old,route,joints)["checked"]==["observation_move"]
    add(tcp+[.44,0.,0.],[.04,.33,.34])
    with pytest.raises(h.grasp_safety.Refusal,match="obstacle_in_sweep"):
        ctrl.check_survey(model,old,route,joints)
    with pytest.raises(ValueError,match="open transit"):
        ctrl.check_survey(model,old,route,joints[:-1])


def test_missed_inspection_does_not_issue_a_contact_or_repeat():
    model,f,tcp,_=image()
    f["depth"][:]=1.2
    calls=[]
    moves=[]
    def ask(label,*_):
        calls.append(label)
        return '[310,410,680,370,"lift","insert"]'
    def sense(label,tick):
        return dict(f,tcp=tcp.copy())  # did not move
    events,ticks=policy.execute(model,"surface","Take the free part.",sense,ask,None,
        partial(policy.evaluate,model),lambda *args:moves.append(args[0]),fingers=None)
    assert calls==["overview_wrist"] and moves==[0] and ticks>0
    assert events[-1]["action"]==dict(skill="stop",reason="inspection_pose_missed")
    assert events[-1]["inspection_error_m"]>h.camera.GOAL_TOLERANCE_M
    assert "stop_tick" not in events[-1]


@pytest.mark.parametrize("job",judge.JOBS)
def test_missing_plan_keeps_required_items(job):
    case=high_lamp.make_case(job,5100)
    events=[dict(kind="overview_wrist",raw="[]",action=dict(skill="stop",reason="no_visible_work"))]
    r=judge.score(case,{}, {},events,0)
    assert not r["success"] and not r["entered"] and not r["attempts"]
    assert r["required"]==len(case["objects"]) and r["stop_reason"]=="no_visible_work"


def test_command_mode_needs_dedicated_selection(tmp_path,capsys):
    (tmp_path/"config.json").write_text("{}")
    out=tmp_path/"batch"
    argv=["run","--dry-run","--output",str(out),"--seed","2500","--kit-roots",str(tmp_path/"kit"),
          "--model",str(tmp_path),"--gpu","0","--model-gpu","3","--arc-solver",str(tmp_path)]
    cli.main(argv+["--couplings"])
    plan=json.loads(capsys.readouterr().out)
    assert len(plan["cells"])==3 and plan["protocol"]==policy.PROTOCOL and not out.exists()
    assert set(plan["jobs"])==set(judge.INSTRUCTIONS)
    with pytest.raises(SystemExit):
        cli.main(argv+["--couplings","--agenda"])
    with pytest.raises(SystemExit):
        cli.main(argv+["--jobs","I1"])
    with pytest.raises(ValueError):
        horizontal_trial._roles(True,True)
