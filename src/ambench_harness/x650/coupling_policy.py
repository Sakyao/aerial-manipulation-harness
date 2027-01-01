"""Service operations from one public order and camera packets.

The model selects a bounded list of source and destination pairs as well as
two motion verbs per pair. A single inspected empty site or a measurement
from a preceding removal may be used for mating. The gripper is observed
before moving on. There is no retry, reward or hidden order input.
"""
from hashlib import sha256
import json
import re
import sys

import numpy as np

from . import coupling_geometry as fit, coupling_motion as motion
from . import horizontal_policy as h, tabletop_wire as wire

PROTOCOL="x650-visual-couplings"
LIMIT=2
MAX_VIEWS=2+3*LIMIT
MAX_S=270.
require=h.require
LOCATION={"item","receiver","color","pixels","motion","delivery"}


def prompt(order,near=False):
    if type(order) is not str or not 0<len(order)<=500:
        raise ValueError("Expected a public order")
    start=("Robot wrist. Work order: "+order+" Ignore the red gripper. "
           "Use integer coordinates 0 to 1000 from the top left. ")
    if near:
        return (start+"The camera is now close above ONE item for pickup. "
                "Point at the solid body to grip. It may be seen from a different angle. "
                "Return only [x,y] or NOT_VISIBLE.")
    return (start+"Locate each requested transfer in execution order. "
            "Point on the source item, then on its destination. "
            "For an occupied destination point to the part that must first be removed. "
            "Use pull to extract from a front connection or lift to pick up from a support. "
            "Use lower to place on supports or insert to plug in. "
            'Return one flat JSON list. For each transfer append six fields in order '
            '[source_x,source_y,destination_x,destination_y,"pickup_verb","delivery_verb"]. '
            "If two transfers are needed, use 12 fields in the same list. Never repeat a source. "
            "If uncertain, return [].")


def locations(frame,raw):
    require(type(raw) is str and 0<len(raw)<=256,"invalid_work_order")
    match=re.fullmatch(r"\s*(?:\x60\x60\x60(?:json)?\s*)?(\[[^]]*\])(?:\s*\x60\x60\x60)?\s*",raw)
    require(match,"invalid_work_order")
    try:
        v=json.loads(match[1])
    except ValueError as exc:
        raise h.camera.Abstain("invalid_work_order") from exc
    require(v,"no_visible_work")
    require(len(v) in (6,12),"invalid_work_order")
    pairs=[]
    for begin in range(0,len(v),6):
        a=v[begin:begin+6]
        require(a[4] in ("lift","pull") and a[5] in ("lower","insert"),"unknown_verb")
        uv=h.camera.parse_points(json.dumps(a[:4]),frame["depth"].shape)
        obj,_=h._sample(frame,uv[0])
        dst,c=h._sample(frame,uv[1])
        require(np.linalg.norm(dst-obj)>.18,"overlapping_endpoints")
        for prior in pairs:
            require(np.linalg.norm(obj-h._point(prior["item"]))>.18,"duplicate_source")
            require(np.linalg.norm(dst-h._point(prior["receiver"]))>.18,"duplicate_destination")
        pairs.append(dict(item=obj.tolist(),receiver=dst.tolist(),color=c.tolist(),
                          pixels=uv.tolist(),motion=a[4],delivery=a[5]))
    return pairs


def check_location(loc):
    if (set(loc)!=LOCATION or loc["delivery"] not in ("insert","lower")
            or loc["motion"] not in ("lift","pull") or np.shape(loc["pixels"])!=(2,2)):
        raise ValueError("Unexpected location")
    for key in ("item","receiver","color"):
        h._point(loc[key])


def evaluate(model,q,packet):
    kind=q["kind"]
    fields={"survey":{"raw"},"socket":{"location"},"position":{"location","fingers","memory"},
            "supports":{"location"},"contact":{"raw","location","site","mode","segmentation"}}
    if (kind not in fields or set(q)!=(fields[kind]|{"kind"})
            or set(packet)!=(h.camera.FIELDS|{"tcp"})):
        raise ValueError("Unexpected optical decision inputs")
    frame=h.camera.public_frame({k:v for k,v in packet.items() if k!="tcp"})
    tcp=h._point(packet["tcp"])
    try:
        if kind=="survey":
            agenda=locations(frame,q["raw"])
            first=agenda[0]
            if first["delivery"]=="insert":
                goal=h._point(first["receiver"])+[-.34,0.,.105]
                action,arrays=motion.inspect(model,frame,tcp,goal,True)
            else:
                action,arrays=motion.incline(model,frame,tcp)
            return dict(action,agenda=agenda),arrays
        loc=q["location"]
        check_location(loc)
        dest=h._point(loc["receiver"])
        above=h._point(loc["item"])+[.065,0.,.305]
        if kind=="socket":
            site=fit.face(frame,dest)
            action,arrays=motion.incline(model,frame,tcp)
            return dict(action,site=site),arrays
        if kind=="position":
            fingers=np.asarray(q["fingers"],float)
            require(fingers.shape==(2,) and np.isfinite(fingers).all() and
                    fingers.min()>=.90*motion.OPEN,"unreleased_payload")
            if loc["delivery"]=="lower":
                return motion.inspect(model,frame,tcp,dest+[.145,0.,.38],False)
            options=[p for p in q["memory"] if np.linalg.norm(dest-h._point(p["center"]))<.18]
            require(len(options)==1,"uninspected_destination")
            action,arrays=motion.inspect(model,frame,tcp,above,False)
            return dict(action,site=options[0]),arrays
        if kind=="supports":
            site=fit.rails(frame,loc)
            action,arrays=motion.inspect(model,frame,tcp,above,False)
            return dict(action,site=site),arrays
        return motion.deliver(model,frame,tcp,loc,q["site"],q["raw"],q["mode"],q["segmentation"])
    except (h.camera.Abstain,h.grasp_safety.Refusal) as exc:
        return dict(skill="stop",reason=str(exc)),{}


def request(meta,arrays):
    cmd=[sys.executable,"-B","-m","ambench_harness.x650.coupling_policy"]
    return wire._unpack(wire._invoke(wire._pack(meta,arrays),cmd))


def execute(model,mode,order,sense,ask,segment,invoke,act,*,fingers):
    if mode not in h.MODES:
        raise ValueError("Unknown visual tool")
    events=[]
    memory=[]
    contacts=[]
    tick=slot=0
    down=False

    def send(label,kind,allowed,**inputs):
        nonlocal tick,down
        packet=sense(label,tick)
        rgb=packet["rgb"]
        event=dict(kind=label,slot=slot,tick=tick,rgb_sha256=sha256(rgb.tobytes()).hexdigest())
        events.append(event)
        if kind in ("survey","contact"):
            raw=event["raw"]=inputs["raw"]=ask(label,prompt(order,kind=="contact"),rgb)
            if kind=="contact":
                region=None
                if mode=="sam":
                    _,xy=h.point_object.parse(raw,*packet["depth"].shape[::-1])
                    if xy is not None:
                        region=segment(rgb,xy,slot)
                        event["mask_sha256"]=region["mask_sha256"]
                inputs.update(mode=mode,segmentation=region)
        if kind=="position":
            inputs["fingers"]=fingers(tick)
        action,arrays=invoke(dict(kind=kind,**inputs),packet)
        event["action"]=action
        skill=action["skill"]
        if skill=="stop":
            if arrays or not action.get("reason"):
                raise ValueError("Unexpected command on refusal")
            return None
        if skill not in allowed:
            raise ValueError("Unrequested motion")
        route=motion.decode(model,skill,arrays,packet["tcp"],down)
        if tick+len(route)>MAX_S*motion.HZ:
            event["veto"]="elapsed_budget"
            return None
        if skill=="transfer":
            current=h._point(action["part"]["center"])
            if any(np.linalg.norm(current-p)<.12 for p in contacts):
                event["veto"]="repeated_contact"
                return None
            contacts.append(current)
        event["stop_tick"]=tick+len(route)
        act(tick,route,arrays.get("mask"),slot,arrays["arm"])
        tick+=len(route)
        down=down or skill=="face_down"
        return action

    start=send("overview_wrist","survey",{"face_down","inspect"})
    if not start:
        return events,tick
    agenda=start["agenda"]
    if not 1<=len(agenda)<=LIMIT:
        raise ValueError("Invalid public action budget")
    if start["skill"]=="inspect":
        face=send("front","socket",{"face_down"},location=agenda[0])
        if not face:
            return events,tick
        memory.append(face["site"])
    for slot,loc in enumerate(agenda):
        row=str(slot+1)
        moved=send("position_"+row,"position",{"inspect"},location=loc,memory=memory)
        if not moved:
            break
        if loc["delivery"]=="lower":
            moved=send("guides_"+row,"supports",{"inspect"},location=loc)
            if not moved:
                break
        done=send("contact_"+row,"contact",{"transfer"},location=loc,site=moved["site"])
        if not done:
            break
        if loc["motion"]=="pull":
            memory.append(fit.vacated(done["part"]))
    return events,tick


if __name__=="__main__":
    meta,arrays=wire._unpack(sys.stdin.buffer.read(wire.MAX_BYTES+1))
    sys.stdout.buffer.write(wire._pack(*evaluate(h.X650Model("tilt"),meta,arrays)))
