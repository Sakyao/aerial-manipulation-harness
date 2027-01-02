"""Closed-loop horizontal single-order trials from a common wide survey reset.

No reference motion, target mask, actor pose, reward or grasp judge in the
decision process. Run the judge only after this episode has stopped.
"""
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .physics_device import DEFAULT as DEFAULT_PHYSICS_DEVICE
from ..unified import missions
from . import check_l1, delivery, horizontal_policy as skills, point_object, rgbd
from . import coupling_policy, coupling_score, high_lamp, mission_policy, mission_score, visual_harness
from . import shelf, side_plan as motion, side_score, side_survey as survey, side_trial
from .l1 import save_json
from .model import X650Model

PROTOCOL="x650-horizontal-rgbd"
JOBS=("K2","A2")
HZ=motion.HZ
STEPS=("survey","landing","contact")
ALLOWED=("inspect_receiver","inspect_source","pick_deliver")
REFERENCE={"tcp","grip","phases","segments","heading"}


def _assert(ok,message):
    if not ok:
        raise ValueError(message)


def route(arrays,first,*,contact):
    """Check decoded commands before sending a single tick to ARC."""
    _assert(set(arrays)==(REFERENCE|{"mask"} if contact else REFERENCE),"Unexpected controller inputs")
    path=motion.Schedule(**{k:arrays[k] for k in REFERENCE})
    n=len(path)
    _assert(n>=2 and path.tcp.shape==(n,3) and all(arrays[key].shape==(n,) for key in REFERENCE-{"tcp"})
            and np.isfinite(path.tcp).all() and np.allclose(path.tcp[0],first,atol=1.e-6,rtol=0.)
            and np.all((0.<=path.grip)&(path.grip<=motion.OPEN+1.e-9))
            and np.max(np.linalg.norm(path.velocity,axis=1))<=.20
            and np.max(np.abs(path.heading))<=np.deg2rad(40.)+1.e-8
            and np.max(np.abs(np.diff(path.heading)))*HZ<=.60+1.e-8,"Invalid controller trajectory")
    if not contact:
        _assert(np.all(path.phases=="approach") and np.all(path.grip==motion.OPEN)
                and np.all(path.heading==0),"Unexpected interaction during navigation")
    else:
        mask=arrays["mask"]
        _assert(mask.dtype==np.bool_ and mask.shape==(384,384) and mask.any(),"Missing predicted patch")
        changes=path.phases[np.r_[True,path.phases[1:]!=path.phases[:-1]]].tolist()
        picks=np.count_nonzero(path.phases=="pick")
        _assert(changes==["pick","carry","lower","open","retreat"] and picks<=skills.PICK_S*HZ
                and n-picks<skills.TRANSFER_S*HZ,"Unplanned grasp or delivery")
    return path


def protocol(mode,order,sense,answer,segment,invoke,act):
    """The same bounded dispatcher runs against sensors or archived packets."""
    _assert(mode in skills.MODES,"Unknown visual tool")
    events=[]
    tick=0
    started=None
    loc=receiver=None
    for kind,expected in zip(STEPS,ALLOWED,strict=True):
        packet=sense(kind,tick)
        request=dict(kind=kind)
        event=dict(kind=kind,tick=tick)
        if kind in ("survey","contact"):
            prompt=skills.prompt(order,kind)
            raw=answer(kind,prompt,packet["rgb"])
            request["raw"]=raw
            event.update(raw=raw,rgb_sha256=sha256(packet["rgb"].tobytes()).hexdigest())
        if kind!="survey":
            request["location"]=loc
        if kind=="contact":
            mask=None
            if mode=="sam":
                _,xy=point_object.parse(request["raw"],*packet["depth"].shape[::-1])
                if xy is not None:
                    mask=segment(packet["rgb"],xy)
                    event["mask_sha256"]=mask["mask_sha256"]
            request.update(mode=mode,receiver=receiver,segmentation=mask)
        action,arrays=invoke(request,packet)
        event["action"]=action
        events.append(event)
        if action["skill"]=="stop":
            _assert(not arrays and bool(action["reason"]),"Unexpected action after refusal")
            break
        _assert(action["skill"]==expected,"Unplanned action")
        path=route(arrays,packet["tcp"],contact=kind=="contact")
        if kind=="survey":
            loc=action["location"]
        if kind=="landing":
            receiver=action["receiver"]
        if kind=="contact":
            started=tick
        elif tick+len(path)>skills.NAV_S*HZ:
            event["veto"]="navigation_budget"
            break
        act(tick,path,arrays.get("mask"))
        tick+=len(path)
    return events,tick,started


def score(case,scene,data,events,ticks,started):
    """Include all navigation in the trace. Do not charge it to the grasp clock."""
    _assert(case["job"] in JOBS and ticks==len(data.get("t",[])),"Unexpected episode length or procedure")
    if ticks:
        side_score._validate(case,scene,data)
    nav=ticks if started is None else started
    _assert(nav<=skills.NAV_S*HZ and (not nav or np.all(data["phase"][:nav]=="approach")),
            "Unexpected approach or budget")
    if started is None:
        last=events[-1]
        result=delivery.no_grasp(last.get("veto") or last["action"]["reason"])
    else:
        _assert(started==events[-1]["tick"] and started>0 and events[-1]["action"]["skill"]=="pick_deliver",
                "No observation before grasp")
        tail={k:v[started:] for k,v in data.items()}
        tail["t"]=np.arange(ticks-started)/HZ
        result=side_score.score(case,scene,tail)
        if result["cycles"]:
            cycle,=result["cycles"]
            cycle.update(start_tick=started,stop_tick=ticks)
            result["stages"]=cycle["stages"]
        else:
            result["stages"]=delivery.no_grasp(result["outcome"])["stages"]
    return dict(result,protocol=PROTOCOL,engine="isaac_lab_physx",controller="arc_nmpc",
                job=case["job"],seed=case["seed"],hz=HZ,ticks=ticks,navigation_s=nav/HZ,
                seconds=ticks/HZ,transfer_at=started,attempts=int(started is not None),
                observations=len(events),actions=[e.get("veto") or e["action"]["skill"] for e in events],
                model_calls=sum("raw" in e for e in events),sam_calls=sum("mask_sha256" in e for e in events))


def _instruction(case):
    return (case["instruction"] if "instruction" in case else coupling_score.INSTRUCTIONS[case["job"]])


def _after_selection(case,scene,data,events,ticks,starts):
    """The scene supplies a judge after execution, never a tool choice."""
    selected=events[0]["selection"]["skill"]
    guided=selected=="guided_transfer"
    if case["job"] in coupling_score.JOBS:
        verdict=coupling_score.score(case,scene,data,events,ticks,fixed_wrist=not guided)
    else:
        verdict=mission_score.score(case,scene,data,events,ticks,starts,allow_pivot=guided)
    verdict.update(protocol=visual_harness.PROTOCOL,selection=events[0]["selection"],
                   model_calls=visual_harness.count_requests(events))
    return verdict


def _roles(agenda,couplings,shared=False):
    if sum(map(bool,(agenda,couplings,shared)))>1:
        raise ValueError("Select one protocol")
    if shared:
        return mission_score.JOBS+coupling_score.JOBS,_after_selection,visual_harness.MAX_VIEWS
    if couplings:
        return coupling_score.JOBS,coupling_score.score,coupling_policy.MAX_VIEWS
    if agenda:
        return mission_score.JOBS,mission_score.score,mission_policy.MAX_VIEWS
    return JOBS,score,3


def _run(plant,model,case,solver,out,video,selector,fast_control,*,mode,ground,segment,agenda=False,couplings=False,shared=False,grounding="joint",arc=False):
    from PIL import Image
    _assert(case["job"] in _roles(agenda,couplings,shared)[0],"Expected a horizontal work order")
    if video:
        side_trial._overview(plant,plant.report)
    control,offset,arm=survey.settle(plant,model,case,solver,fast_control)
    rec=side_trial.Recorder(out,plant,control,case,offset,arm,video)

    def sense(kind,tick):
        state=plant.state()
        frame=survey.observe(plant,model,state)
        tcp=delivery.tcp_pose(model,state)[:3]
        odom=np.r_[state[0],Rotation.from_matrix(state[1]).as_quat(),state[4]]
        np.savez_compressed(out/(kind+".npz"),**frame)
        Image.fromarray(frame["rgb"]).save(out/(kind+".png"))
        rec.selected.append(dict(kind=kind,tick=tick,odometry=odom,tcp=tcp,
                                 fingers=state[5],tilt=state[6]))
        return dict(frame,tcp=tcp)

    def ask(kind,prompt,rgb):
        result=ground(prompt,rgb)
        save_json(out/(kind+"_reply.json"),dict(result,prompt=prompt))
        return result["raw"]

    def cut(rgb,pixel,index=0):
        meta,answer=segment(rgb,pixel)
        save_json(out/_name("segmentation",index,agenda or couplings or shared,"json"),dict(meta=meta,answer=answer))
        return answer

    def act(tick,path,mask,index=0,arm_samples=None):
        _assert(len(rec.rows["t"])==tick,"Recorder not synchronized")
        if mask is not None:
            np.save(out/_name("predicted_region",index,agenda or couplings or shared,"npy"),mask)
        if arm_samples is None:
            rec.step(index,path)
        else:
            rec.step(index,path,arm_samples=arm_samples,
                     offsets=coupling_policy.motion.offsets(model,arm_samples))

    try:
        if shared:
            _assert(mode=="surface","Expected the registered visual region tool")
            events,ticks,started=visual_harness.front(
                model,_instruction(case),sense,ask,act,route,lambda tick:rec.selected[-1]["fingers"],
                open_tool=mission_policy.request,guide_tool=coupling_policy.request,grounding=grounding,arc=arc)
        elif couplings:
            events,ticks=coupling_policy.execute(model,mode,coupling_score.INSTRUCTIONS[case["job"]],
                    sense,ask,cut,coupling_policy.request,act,fingers=lambda tick:rec.selected[-1]["fingers"])
            started=None
        elif agenda:
            events,ticks,started=mission_policy.execute(mode,case["instruction"],sense,ask,cut,
                    mission_policy.request,act,decode=route,fingers=lambda tick:rec.selected[-1]["fingers"])
        else:
            events,ticks,started=protocol(mode,case["instruction"],sense,ask,cut,skills.request,act)
        save_json(out/"events.json",events)
    finally:
        rec.close()
        info=control.controller.save(out)
    result=_roles(agenda,couplings,shared)[1](case,plant.report,rec.arrays(),events,ticks,started)
    return dict(result,mode=mode,nmpc=info,video_frames=len(rec.frames))


def _name(stem,index,agenda,suffix):
    return stem+("_"+str(index+1) if agenda else "")+"."+suffix


def run(job,seed,out,mode,kit,solver,ground,segment,video,*,agenda=False,couplings=False,shared=False,
        grounding="joint",device=DEFAULT_PHYSICS_DEVICE,industrial_layout="fixed",arc=False):
    _assert(job in _roles(agenda,couplings,shared)[0] and mode in skills.MODES,"Unexpected experiment cell")
    args=["--job",job,"--seed",str(seed),"--output",str(out),"--kit-root",str(kit),"--device",device,
          "--arc-solver",str(solver),"--arc-native","--fast-control"]
    if job in high_lamp.ORDERS:
        args.extend(["--industrial-layout", industrial_layout])
    if video:
        args.append("--video")
    with shelf.work_orders(), missions.mesh_receiver():
        return side_trial.main(args,trial=partial(_run,mode=mode,ground=ground,segment=segment,
                                                          agenda=agenda,couplings=couplings,shared=shared,grounding=grounding,arc=arc),
                               station=survey.initial,sensor_setup=survey.camera_setup)


def _read(root,name):
    return json.loads((root/name).read_text())


def verify(folder,mode,job,seed,plan):
    """Replay recorded observations, never a generated substitute or target mask."""
    folder=Path(folder)
    result=_read(folder,"result.json")
    recorded=_read(folder,"case.json")
    scene=_read(folder,"scene.json")
    layout=plan.get("industrial_layout","fixed") if job in high_lamp.ORDERS else "fixed"
    with shelf.work_orders():
        case=side_trial.make_case(job,seed,industrial_layout=layout)
    model=X650Model("tilt")
    start=survey.initial(model,case,None)
    agenda=plan.get("protocol")==mission_policy.PROTOCOL
    couplings=plan.get("protocol")==coupling_policy.PROTOCOL
    shared=plan.get("protocol")==visual_harness.PROTOCOL
    if couplings or (shared and job in coupling_score.JOBS):
        high_lamp.evidence(folder,job,seed,layout=layout)
    _assert(job in _roles(agenda,couplings,shared)[0] and scene["seed"]==seed and np.array_equal(start,recorded["base_init_m"]),
            "Wrong case or survey reset")
    for key in ("job","seed","target","targets","task","family","instruction","mode","version","layout"):
        check_l1._match("case."+key,recorded.get(key),case.get(key))
    with np.load(folder/"states.npz",allow_pickle=False) as archive:
        data=dict(archive)
    observations=_read(folder,"observations.json")
    n=len(data.get("t",[]))
    _assert(1<=len(observations)<=_roles(agenda,couplings,shared)[2] and result["nmpc"]["interface"]=="native","Bad survey or solver")
    if n:
        _assert(np.isfinite(data["thrust"]).all() and data["thrust"].min()>=-1.e-5
                and np.max(np.linalg.norm(np.diff(data["base"][:,:3],axis=0),axis=1))<.03,
                "Nonphysical actuation or discontinuous odometry")
    seen=[]
    replies=[]
    queries=set()
    segments=set()
    masks=set()

    def sense(kind,tick):
        row=observations[len(seen)]
        _assert(row["kind"]==kind and row["tick"]==tick and tick<=n,"Unsynchronized camera")
        seen.append(kind)
        with np.load(folder/(kind+".npz"),allow_pickle=False) as fields:
            frame=skills.camera.public_frame(dict(fields))
        odom=np.asarray(row["odometry"])
        _assert(odom.shape==(10,) and np.isfinite(odom).all(),"Missing odometry")
        if tick==0:
            _assert(np.linalg.norm(odom[:3]-start)<.025,"Start differs from wide reset")
        if tick<n:
            check_l1._timeline("odometry",odom,np.r_[data["base"][tick],data["arm"][tick]])
            check_l1._timeline("tcp",np.asarray(row["tcp"]),data["tcp"][tick,:3])
            check_l1._timeline("grip",np.asarray(row["fingers"]),data["fingers"][tick])
        elif n:
            _assert(np.linalg.norm(odom[:3]-data["base"][-1,:3])<.03,"Discontinuous last exposure")
        check_l1._check_wrist_pose(kind,model,frame,odom)
        check_l1._timeline("intrinsics",frame["K"],rgbd.wrist_intrinsics(),.001)
        state=(odom[:3],Rotation.from_quat(odom[3:7]).as_matrix(),None,None,
               odom[7:],np.asarray(row["fingers"]),np.asarray(row["tilt"]))
        tcp=delivery.tcp_pose(model,state)[:3]
        check_l1._timeline("kinematic pose",np.asarray(row["tcp"]),tcp)
        return dict(frame,tcp=np.asarray(row["tcp"]))

    def answer(kind,prompt,rgb):
        queries.add(kind+"_reply.json")
        response=_read(folder,kind+"_reply.json")
        _assert(response["prompt"]==prompt and response["decoding"]=="greedy"
                and response["dtype"]=="bfloat16" and response["max_tokens"]==56
                and response["checkpoint"]==Path(plan["model"]).name and response["inference_s"]>0
                and response["config_sha256"]==plan["model_config_sha256"],"Different model or prompt")
        if shared or "calls_per_cell" in plan:
            _assert(response.get("rgb_sha256")==sha256(rgb.tobytes()).hexdigest(),
                    "Wrong model input pixels")
        replies.append(response["raw"])
        return response["raw"]

    def segment(rgb,xy,index=0):
        name=_name("segmentation",index,agenda or couplings or shared,"json")
        segments.add(name)
        saved=_read(folder,name)
        _assert(saved["meta"]["dtype"]=="float32","Different visual tool")
        return saved["answer"]

    def replay(tick,path,mask,index=0,arm_samples=None):
        s=slice(tick,tick+len(path))
        _assert(np.all(data["cycle"][s]==index),"Unexpected physical cycle")
        _assert(np.array_equal(data["phase"][s],path.phases)
                and np.array_equal(data["segment"][s],path.segments),"Different action sequence")
        check_l1._timeline("reference",data["reference"][s],np.column_stack([path.tcp,path.grip]))
        check_l1._timeline("heading",data["heading"][s],path.heading)
        check_l1._timeline("speed",data["velocity"][s],path.velocity)
        offset=motion.posture(model)[0]
        if arm_samples is not None:
            check_l1._timeline("joint reference",data["arm_reference"][s],arm_samples)
            offset=coupling_policy.motion.offsets(model,arm_samples)
        check_l1._timeline("base velocity",data["base_velocity"][s],path.base(offset)[1])
        if mask is not None:
            name=_name("predicted_region",index,agenda or couplings or shared,"npy")
            masks.add(name)
            _assert(np.array_equal(mask,np.load(folder/name,allow_pickle=False)),
                    "Different predicted region")

    if shared:
        _assert(mode=="surface","Unexpected visual region tool")
        events,ticks,started=visual_harness.front(
            model,_instruction(case),sense,answer,replay,route,
            lambda tick:observations[len(seen)-1]["fingers"],
            open_tool=partial(mission_policy.evaluate,model),guide_tool=partial(coupling_policy.evaluate,model),
            grounding=plan.get("grounding","joint"),arc=bool(plan.get("arc_planner_sha256")))
    elif couplings:
        events,ticks=coupling_policy.execute(model,mode,coupling_score.INSTRUCTIONS[job],
                sense,answer,segment,partial(coupling_policy.evaluate,model),replay,
                fingers=lambda tick:observations[len(seen)-1]["fingers"])
        started=None
    elif agenda:
        events,ticks,started=mission_policy.execute(mode,case["instruction"],sense,answer,segment,
                partial(mission_policy.evaluate,model),replay,decode=route,
                fingers=lambda tick:observations[len(seen)-1]["fingers"])
    else:
        events,ticks,started=protocol(mode,case["instruction"],sense,answer,segment,
                                     partial(skills.evaluate,model),replay)
    check_l1._match("events",_read(folder,"events.json"),events)
    _assert(n==ticks and len(seen)==len(observations),"Unaccounted motion or view")
    control_files = {"ros_control"} if plan.get("transport") == "ros2" else set()
    _assert({p.stem for p in folder.glob("*.npz")}=={"states",*seen,*control_files}
            and {p.name for p in folder.glob("*_reply.json")}==queries
            and {p.name for p in folder.glob("segmentation*.json")}==segments
            and {p.name for p in folder.glob("predicted_region*.npy")}==masks,
            "Different observations, visual calls or regions")
    with shelf.work_orders(), missions.mesh_receiver():
        verdict=_roles(agenda,couplings,shared)[1](case,scene,data,events,ticks,started)
    _assert(len(masks)==verdict["attempts"] and len(segments)==verdict["sam_calls"]
            and len(queries)==verdict["model_calls"],"Extra visual call")
    count=len(range(0,n,HZ//delivery.FPS)) if plan["video"] else 0
    check_l1._match("result",result,dict(verdict,mode=mode,video_frames=count))
    check_l1._nmpc(folder,"arc_nmpc",result,n)
    if count:
        check_l1._video(folder,n)
    else:
        _assert(not (folder/"overview.mp4").exists() and not (folder/"video_ticks.csv").exists(),
                "Unexpected video")
    return dict(verdict,mode=mode,model_replies=replies,verified=True)
