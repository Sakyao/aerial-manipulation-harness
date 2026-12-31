"""Public data boundaries, physical budgets, failure and replay of horizontal flights."""
import ast
from functools import partial
import inspect
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import horizontal_policy as policy, horizontal_trial as trial
from ambench_harness.x650 import side_plan, side_trial, shelf, rgbd
from ambench_harness.x650.l1 import save_json
from scripts import x650_horizontal as cli


def packet(size=384):
    return dict(rgb=np.zeros((size,size,3),np.uint8),depth=np.ones((size,size),np.float32),
                K=np.array([[250.,0.,size/2],[0.,250.,size/2],[0.,0.,1.]]),
                camera_to_world=np.eye(4),tcp=np.array([0.,0.,0.]))


def test_no_task_or_privileged_input():
    tree=ast.parse(inspect.getsource(policy))
    strings={n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and type(n.value)==str}
    assert not strings&{"K1","K2","K3","A1","A2","A3","I1","I2","I3","case","job","seed","target","objects"}
    methods={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)}
    assert not methods&{"transfer","access","start","nominal_pick","station","make_case","score","retry"}
    base=packet(24)
    for k in ("mask","objects","seed","case","target","job","reward","frame"):
        with pytest.raises(ValueError,match="Unexpected"):
            policy.evaluate(None,dict(kind="survey",raw="[]"),{**base,k:0})
        with pytest.raises(ValueError,match="Unexpected"):
            policy.evaluate(None,dict(kind="survey",raw="[]",**{k:0}),base)
    assert policy.request(dict(kind="survey",raw="[]"),base)==(
        dict(skill="stop",reason="survey_abstained"),{})


@pytest.mark.parametrize("raw",["[]","[true,1,40,40,\"pull\"]","[10,20,10,20,\"pull\"]",
                         "[10,20,990,890,\"grip\"]","[0,1,980,1001,\"pull\"]","[12,34,998,998]",
                         '"not visible"','[12,34,150,990,"lift"] explanation',None])
def test_invalid_prompt_reply_is_final(raw):
    calls=[]
    def ask(kind,prompt,rgb):
        calls.append(kind)
        return raw
    def forbidden(*a):
        raise AssertionError("No fallback allowed")
    e,n,t=trial.protocol("sam","Put object into bin",lambda *a:packet(32),ask,
                         forbidden,partial(policy.evaluate,None),forbidden)
    assert len(e)==1 and e[-1]["action"]["skill"]=="stop"
    assert calls==["survey"] and not n and t is None


def test_survey_axis_is_a_public_model_choice():
    f=packet(128)
    f["rgb"][30:99,81:110]=[20,220,20]
    f["depth"][:,80:]=1.2
    del f["tcp"]
    for axis in ("lift","pull"):
        result=policy.survey(f,json.dumps([150,600,750,500,axis]))
        assert result["motion"]==axis and result["pixels"]==[[19,76],[95,64]]
        assert result["color"]==[20,220,20]
        assert np.isclose(result["receiver"][2],1.2)
    f["depth"][64,95]=np.inf
    with pytest.raises(policy.camera.Abstain,match="missing_range"):
        policy.survey(f,'[150,600,750,500,"pull"]')


def test_landing_plane_needs_visible_interior():
    f=packet(160)
    del f["tcp"]
    f["rgb"][45:115,45:115]=[16,139,22]
    target=dict(color=[32,225,44],receiver=[0.,0.,1.])
    evidence=policy.landing(f,target)
    assert np.allclose(evidence["center"],[-.002,-.002],atol=.003)
    assert abs(evidence["floor"]-1.)<.01
    f["rgb"][:50,50:60]=[16,139,22]
    with pytest.raises(policy.camera.Abstain,match="touches_frame"):
        policy.landing(f,target)


def test_depth_is_never_erased_when_filtering_predictions():
    f=packet(32)
    mask=np.zeros((32,32),bool)
    mask[8:23,7:23]=True
    f["depth"][8,10:17]=1.4
    z=f["depth"].copy()
    good=policy.supported_region(f,mask,[13,13])
    assert good[13,13] and not good[8,15] and np.all(good<=mask)
    assert good.sum()==mask.sum()-7 and np.array_equal(z,f["depth"])
    with pytest.raises(policy.camera.Abstain,match="disconnected"):
        policy.supported_region(f,mask,[15,8])
    with pytest.raises(policy.camera.Abstain,match="missing_selected"):
        policy.supported_region(f,mask,[30,31])
    mask[12:15]=False
    with pytest.raises(policy.camera.Abstain,match="disconnected"):
        policy.supported_region(f,mask,[13,10])


def test_refused_close_point_never_runs_a_segmenter_or_extra_attempt():
    asked=[]; moves=[]
    def invoke(req,obs):
        if req["kind"]=="contact":
            return policy.evaluate(None,req,obs)
        path=side_plan.Route(obs["tcp"])
        path.wait("approach","observe",1.)
        if req["kind"]=="survey":
            location=dict(item=[1.,2.,3.],receiver=[4.,5.,6.],color=[23,199,35],
                          motion="lift",pixels=[[56,67],[171,192]])
            return dict(skill="inspect_receiver",location=location),vars(path.finish())
        rec=dict(center=[1.,2.],floor=0.,rim=.01,extent=[.35,.35],samples=50)
        return dict(skill="inspect_source",receiver=rec),vars(path.finish())
    def answer(kind,prompt,image):
        asked.append(kind)
        return "NOT_VISIBLE" if kind=="contact" else '[]'
    def forbid(*args):
        raise AssertionError("No positive prompt")
    events,n,t=trial.protocol("sam","Move the item",lambda *a:packet(),answer,
                              forbid,invoke,lambda tick,*a:moves.append(tick))
    assert moves==[0,120] and n==240 and t is None
    assert asked==["survey","contact"] and len(events)==3
    assert events[-1]["action"]["reason"]=="missing_selected_surface"


def test_navigation_budget_is_cumulative_and_clips_no_command():
    moves=[]
    def invoke(req,obs):
        path=side_plan.Route(obs["tcp"])
        path.wait("approach","observe",21.)
        act=(dict(skill="inspect_receiver",location={}) if req["kind"]=="survey"
             else dict(skill="inspect_source",receiver={}))
        return act,vars(path.finish())
    events,n,t=trial.protocol("depth","A transfer",lambda *a:packet(20),lambda *a:"[]",None,
                              invoke,lambda tick,*a:moves.append(tick))
    assert events[-1]["veto"]=="navigation_budget" and moves==[0] and n==21*120 and t is None


def test_no_grip_during_approach():
    route=side_plan.Route([0.,0.,0.])
    route.wait("approach","inspect",2.,0.)
    with pytest.raises(ValueError,match="interaction"):
        trial.route(vars(route.finish()),np.zeros(3),contact=False)


def test_dry_run_is_not_evidence(tmp_path,capsys):
    (tmp_path/"config.json").write_text("{}")
    out=tmp_path/"out"
    args=["run","--seed","101","102","--gpu","1","--model-gpu","0","--kit-roots",str(tmp_path/"kit"),
          "--arc-solver",str(tmp_path),"--model",str(tmp_path),"--output",str(out),"--modes","sam","depth",
          "--sam",str(tmp_path),"--dry-run"]
    assert cli.main(args)==0 and not out.exists()
    plan=json.loads(capsys.readouterr().out)
    assert len(plan["cells"])==8 and "horizontal_policy.py" in plan["sources"]
    with pytest.raises(ValueError):
        cli.axes(["depth"],["K2"],[99,99])
    with pytest.raises(ValueError):
        cli.axes(["depth"],["K3"],[99])
    with pytest.raises(SystemExit):
        cli.main(args+["--model-gpu","1"])


@pytest.mark.parametrize("job",trial.JOBS)
def test_archive_replay_rejects_privileged_camera_or_wrong_prompt(tmp_path,job):
    model=policy.X650Model("tilt")
    with shelf.work_orders():
        case=side_trial.make_case(job,91)
    start=trial.survey.initial(model,case,None)
    _,arm=side_plan.posture(model)
    state=(start,np.eye(3),None,None,arm,np.array([.031,.031]),np.zeros(4))
    tcp=trial.delivery.tcp_pose(model,state)[:3]
    frame=packet()
    frame.update(K=rgbd.wrist_intrinsics(),camera_to_world=rgbd.wrist_pose(model,state),tcp=tcp)
    events,ticks,started=trial.protocol("depth",case["instruction"],lambda *a:frame,
            lambda *a:"[]",None,partial(policy.evaluate,model),None)
    scene=dict(seed=91)
    result=trial.score(case,scene,{},events,ticks,started)
    assert not result["success"] and not result["attempts"] and result["model_calls"]==1
    plan=dict(video=False,model="/checkpoint",model_config_sha256="test")
    response=dict(prompt=policy.prompt(case["instruction"],"survey"),raw="[]",decoding="greedy",
                  max_tokens=56,dtype="bfloat16",inference_s=.3,checkpoint="checkpoint",config_sha256="test")
    save_json(tmp_path/"case.json",dict(case,base_init_m=start))
    save_json(tmp_path/"scene.json",scene)
    save_json(tmp_path/"observations.json",[dict(kind="survey",tick=0,tcp=tcp,fingers=state[5],
                tilt=state[6],odometry=np.r_[start,Rotation.identity().as_quat(),arm])])
    save_json(tmp_path/"events.json",events)
    save_json(tmp_path/"survey_reply.json",response)
    nmpc=dict(interface="native",solves=120,failures=0,mean_ms=1.,p95_ms=1.,p99_ms=1.)
    save_json(tmp_path/"result.json",dict(result,mode="depth",video_frames=0,nmpc=nmpc))
    (tmp_path/"nmpc.csv").write_text("tick,status,solve_ns\n"+"".join(f"{i},0,1000000\n" for i in range(120)))
    np.savez(tmp_path/"states.npz")
    frame.pop("tcp")
    np.savez(tmp_path/"survey.npz",**frame)
    run=partial(trial.verify,tmp_path,"depth",job,91,plan)
    assert run()["outcome"]=="no_grasp"
    save_json(tmp_path/"survey_reply.json",dict(response,prompt="Replace the observation"))
    with pytest.raises(ValueError,match="prompt"):
        run()
    save_json(tmp_path/"survey_reply.json",response)
    np.savez(tmp_path/"survey.npz",**frame,mask=np.ones_like(frame["depth"]))
    with pytest.raises(ValueError,match="sensor"):
        run()
