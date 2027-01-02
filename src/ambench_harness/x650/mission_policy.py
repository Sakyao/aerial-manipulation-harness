"""Bounded visual decision layer for a horizontal wrist.

A single public instruction. At most one access action, a receiver inspection
and up to three distinct source inspections. No label-driven sequence or
automated repetition of a failed action. Contact is delegated to the same
depth/segmentation and measured geometric skills as the single-order agent.
"""
import json
import sys
from hashlib import sha256

import numpy as np

from . import horizontal_policy as h, slide_tool
from . import tabletop_wire as wire

PROTOCOL="x650-horizontal-visual-agenda"
MAX_ITEMS=3
MAX_VIEWS=2+MAX_ITEMS*2
RETURN_S=25.
require=h.require


def prompt(order,*,after_slide=False):
    if not isinstance(order,str) or not 0<len(order)<=500:
        raise ValueError("Expected a public work order")
    head=("This is the robot wrist image. Work order: "+order+
          " Use integer image coordinates 0 to 1000, origin top left. Ignore the red gripper fingers. ")
    if after_slide:
        head+="A slide was already attempted. Only locate visible items and their destination. "
    else:
        head+=('If a panel must slide first, reply only ["slide",handle_x,handle_y,"left"] or '
               '["slide",handle_x,handle_y,"right"]. Point on the handle. Slide towards open space. ')
    return head+('Otherwise, point inside each requested movable item once, then inside the destination. '
           'End with "pull" to detach from the front or "lift" to lift from a support. '
           'Return one flat JSON list, e.g. [x,y,bin_x,bin_y,"lift"] for one item or '
           '[x1,y1,x2,y2,x3,y3,bin_x,bin_y,"pull"] for three. '
           'Only include visible items requested by the order. If none visible, reply [].')


def parse(raw,shape):
    v = h.camera.coordinate_list(raw, "invalid_agenda")
    require(type(v) is list and v,"empty_agenda")
    if v[0]=="slide":
        require(len(v)==4 and v[-1] in ("left","right") and
                all(type(x) is int and 0<=x<=1000 for x in v[1:3]),"invalid_slide")
        b,a=shape
        uv=np.rint(np.asarray(v[1:3])*[a-1,b-1]/1000).astype(int).tolist()
        return dict(kind="slide",pixel=uv,direction=v[-1])
    require(v[-1] in ("lift","pull") and 5<=len(v)<=2*MAX_ITEMS+3 and len(v)%2==1
            and all(type(x) is int and 0<=x<=1000 for x in v[:-1]),"invalid_inventory")
    return dict(kind="items",sources=[v[i:i+2]+v[-3:] for i in range(0,len(v)-3,2)])


def inventory(model,frame,tcp,raw,allow_slide,*,transit="nominal"):
    decision=parse(raw,frame["depth"].shape)
    if decision["kind"]=="slide":
        require(allow_slide,"access_budget_spent")
        action,path=slide_tool.propose(model,frame,tcp,decision["pixel"],decision["direction"])
        return action,vars(path)
    locs=[h.survey(frame,json.dumps(v)) for v in decision["sources"]]
    for i,a in enumerate(locs):
        for b in locs[:i]:
            require(np.linalg.norm(np.subtract(b["item"],a["item"]))>.11,"duplicate_source")
    goal=h._point(locs[0]["receiver"])+[-.65,0.,.27]
    path,proof=h.navigation(model,frame,tcp,goal,transit=transit)
    return dict(skill="inspect_receiver",locations=locs,goal=goal,proof=proof),vars(path)


def evaluate(model,request,packet):
    kind=request.get("kind")
    if kind in ("landing","contact"):
        return h.evaluate(model,request,packet)
    request,transit,_=h.agent_tools.unpack(request,transit={"inventory","remaining"})
    if set(packet)!=h.camera.FIELDS|{"tcp"}:
        raise ValueError("Unexpected decision inputs")
    frame=h.camera.public_frame({k:v for k,v in packet.items() if k!="tcp"})
    tcp=h._point(packet["tcp"])
    try:
        if kind=="inventory" and set(request)=={"kind","raw","allow_slide"} and type(request["allow_slide"]) is bool:
            return inventory(model,frame,tcp,request["raw"],request["allow_slide"],transit=transit)
        if kind=="remaining" and set(request)=={"kind","location","fingers"}:
            loc=request["location"]
            h._check_location(loc)
            q=np.asarray(request["fingers"],float)
            require(q.shape==(2,) and np.isfinite(q).all() and np.min(q)>=.90*h.motion.OPEN,"unreleased_payload")
            goal=h._point(loc["item"])+[-.41,0.,.09]
            path,proof=h.navigation(model,frame,tcp,goal,transit=transit)
            return dict(skill="inspect_source",goal=goal,proof=proof,reason="unvisited_item_open_gripper"),vars(path)
        raise ValueError("Unexpected decision inputs")
    except (h.camera.Abstain,h.grasp_safety.Refusal) as exc:
        return dict(skill="stop",reason=str(exc)),{}


def request(meta,arrays):
    cmd=[sys.executable,"-B","-m","ambench_harness.x650.mission_policy"]
    return wire._unpack(wire._invoke(wire._pack(meta,arrays),cmd))


def _slide(arrays,tcp):
    if set(arrays)!={"tcp","grip","phases","segments","heading"}:
        raise ValueError("Unexpected access inputs")
    path=h.motion.Schedule(**arrays)
    if (not 2<=len(path)<=h.HZ*slide_tool.LIMIT or path.tcp.shape!=(len(path),3)
            or any(np.shape(arrays[k])!=(len(path),) for k in ("grip","phases","segments","heading"))
            or not np.all(path.phases=="access") or not np.all(path.grip==h.motion.OPEN)
            or not np.isfinite(path.tcp).all() or not np.all(path.heading==0.)
            or not np.allclose(path.tcp[0],tcp,atol=1.e-6,rtol=0.)
            or not np.allclose(path.tcp[-1],tcp,atol=1.e-6,rtol=0.)
            or np.max(np.linalg.norm(path.velocity,axis=1))>.17
            or path.segments[np.r_[True,path.segments[:-1]!=path.segments[1:]]].tolist()!=[
                "beside","slide","disengage","review"]):
        raise ValueError("Invalid slide command")
    return path


def execute(mode,order,sense,ask,segment,invoke,act,*,decode,fingers,make_prompt=prompt,initial_tick=0):
    """Bounded dispatch of decisions. No simulator, scene report or judge arguments."""
    if mode not in h.MODES:
        raise ValueError("Unknown tool")
    tick=initial_tick
    events=[]
    starts=[]
    previous_contacts=[]
    index=0

    def observe(label):
        f=sense(label,tick)
        event=dict(kind=label,tick=tick,slot=index,rgb_sha256=sha256(f["rgb"].tobytes()).hexdigest())
        events.append(event)
        return f,event

    def send(event,packet,req,allowed,*,budget_start=0):
        nonlocal tick
        action,arrays=invoke(req,packet)
        event["action"]=action
        skill=action["skill"]
        if skill=="stop":
            if arrays or not action.get("reason"):
                raise ValueError("Unexpected motion on refusal")
            return None
        if skill not in allowed:
            raise ValueError("Unrequested skill")
        if skill=="slide":
            path=_slide(arrays,packet["tcp"])
        else:
            path=decode(arrays,packet["tcp"],contact=skill=="pick_deliver")
            if skill!="pick_deliver":
                limit=h.NAV_S if index==0 else RETURN_S
                if tick+len(path)-budget_start>h.HZ*limit:
                    event["veto"]="navigation_budget"
                    return None
        if skill=="pick_deliver":
            # Never let two instructions drive the same measured contact.
            point=h._point(action["grasp"]["center"])
            distances=[np.linalg.norm(point-h._point(loc["item"])) for loc in locations]
            if (distances[index]>.12 or any(d<=distances[index]+.01 for j,d in enumerate(distances) if j!=index)
                    or any(np.linalg.norm(point-q)<.085 for q in previous_contacts)):
                event["veto"]="ambiguous_or_repeated_contact"
                return None
            previous_contacts.append(point.copy())
        event["stop_tick"]=tick+len(path)
        act(tick,path,arrays.get("mask"),index)
        tick+=len(path)
        return action

    nav0=0
    for opened in (False,True):
        label="after_slide" if opened else "inventory"
        packet,e=observe(label)
        raw=e["raw"]=ask(label,make_prompt(order,after_slide=opened),packet["rgb"])
        action=send(e,packet,dict(kind="inventory",raw=raw,allow_slide=not opened),
                    {"inspect_receiver"} if opened else {"inspect_receiver","slide"},budget_start=nav0)
        if not action:
            return events,tick,starts
        if action["skill"]=="inspect_receiver":
            locations=action["locations"]
            break
        nav0=tick-initial_tick
    if not 1<=len(locations)<=MAX_ITEMS:
        raise ValueError("Unexpected number of items")
    for index,loc in enumerate(locations):
        if not index:
            packet,e=observe("landing")
            arrival=send(e,packet,dict(kind="landing",location=loc),{"inspect_source"},budget_start=nav0)
            if not arrival:
                break
            receiver=arrival["receiver"]
        else:
            packet,e=observe("next_"+str(index+1))
            req=dict(kind="remaining",location=loc,fingers=fingers(tick))
            if not send(e,packet,req,{"inspect_source"},budget_start=tick):
                break
        label="contact_"+str(index+1)
        packet,e=observe(label)
        raw=e["raw"]=ask(label,h.prompt(order,"contact"),packet["rgb"])
        cut=None
        if mode=="sam":
            _,xy=h.point_object.parse(raw,*packet["depth"].shape[::-1])
            if xy is not None:
                cut=segment(packet["rgb"],xy,index)
                e["mask_sha256"]=cut["mask_sha256"]
        req=dict(kind="contact",raw=raw,mode=mode,location=loc,receiver=receiver,segmentation=cut)
        run=send(e,packet,req,{"pick_deliver"})
        starts.append(dict(slot=index,input=loc["item"],start=e["tick"],stop=tick,issued=bool(run)))
        if e["action"].get("reason") in ("tool_declined", "invalid_tool_choice", "tool_budget", "missing_tool_inputs"):
            break
        # A refusal is terminal for this item. Later items come only from the
        # distinct public list, with a new check of the gripper at that time.
    return events,tick,starts


if __name__=="__main__":
    meta,arrays=wire._unpack(sys.stdin.buffer.read(wire.MAX_BYTES+1))
    sys.stdout.buffer.write(wire._pack(*evaluate(h.X650Model("tilt"),meta,arrays)))
