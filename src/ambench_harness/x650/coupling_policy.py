"""Service operations from one public order and camera packets.

The model selects a bounded list of source and destination pairs as well as
two motion verbs per pair. A single inspected empty site or a measurement
from a preceding removal may be used for mating. The gripper is observed
before moving on. There is no retry, reward or hidden order input.
"""
from hashlib import sha256
import json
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
    return (start+"Look for small parts on upright surfaces as well as horizontal supports. "
            "Locate the installed part or empty connector separately from the loose parts. "
            "For each move point at the source part, then the destination. "
            'To remove a fitted part onto a support use [part_x,part_y,support_x,support_y,"pull","lower"]. '
            'To install from a support use [part_x,part_y,connection_x,connection_y,"lift","insert"]. '
            'For replacement return both moves in order, first remove, then install in the vacated site. '
            'Point at the currently installed part for the occupied site. '
            'Return one flat JSON list of 6 or 12 fields. No other words. If nothing is visible return [].')


def locations(frame,raw):
    width = 6  # two points and two verbs per operation
    v = h.camera.coordinate_list(raw, "invalid_work_order", record_width=width)
    require(v,"no_visible_work")
    require(len(v) % width == 0 and len(v) <= LIMIT*width,"invalid_work_order")
    pairs=[]
    for begin in range(0,len(v),width):
        a=v[begin:begin+width]
        require(a[4] in ("lift","pull") and a[5] in ("lower","insert"),"unknown_verb")
        uv=h.camera.parse_points(json.dumps(a[:4]),frame["depth"].shape)
        obj=fit.inspection_anchor(frame,uv[0],h.MOTION[a[4]],2*motion.OPEN)
        dst,c=h._sample(frame,uv[1])
        for prior in pairs:
            # An explicitly shared ray denotes the same measured location.
            if np.array_equal(uv[1],prior["pixels"][0]):
                dst=h._point(prior["item"])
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
    q,transit,method=h.agent_tools.unpack(q,transit={"survey","position","supports"},contact={"contact"})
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
                action,arrays=motion.inspect(model,frame,tcp,goal,True,transit=transit)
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
                return motion.inspect(model,frame,tcp,dest+[.145,0.,.38],False,transit=transit)
            options=[p for p in q["memory"] if np.linalg.norm(dest-h._point(p["center"]))<.18]
            require(len(options)==1,"uninspected_destination")
            action,arrays=motion.inspect(model,frame,tcp,above,False,transit=transit)
            return dict(action,site=options[0]),arrays
        if kind=="supports":
            site=fit.rails(frame,loc)
            action,arrays=motion.inspect(model,frame,tcp,above,False,transit=transit)
            return dict(action,site=site),arrays
        return motion.deliver(model,frame,tcp,loc,q["site"],q["raw"],q["mode"],q["segmentation"],method=method)
    except (h.camera.Abstain,h.grasp_safety.Refusal) as exc:
        return dict(skill="stop",reason=str(exc)),{}


def request(meta,arrays):
    cmd=[sys.executable,"-B","-m","ambench_harness.x650.coupling_policy"]
    return wire._unpack(wire._invoke(wire._pack(meta,arrays),cmd))


def execute(model,mode,order,sense,ask,segment,invoke,act,*,fingers,initial_tick=0):
    if mode not in h.MODES:
        raise ValueError("Unknown visual tool")
    events=[]
    memory=[]
    contacts=[]
    tick,slot=initial_tick,0
    down=False
    survey=None
    expected=None

    def send(label,kind,allowed,**inputs):
        nonlocal tick,down,survey,expected
        packet=sense(label,tick)
        rgb=packet["rgb"]
        event=dict(kind=label,slot=slot,tick=tick,rgb_sha256=sha256(rgb.tobytes()).hexdigest())
        events.append(event)
        if kind=="survey":
            survey=h.camera.public_frame({k:packet[k] for k in h.camera.FIELDS})
        if expected is not None:
            error=float(np.linalg.norm(h._point(packet["tcp"])-expected))
            event["inspection_error_m"]=error
            if error>h.camera.GOAL_TOLERANCE_M:
                event["action"]=dict(skill="stop",reason="inspection_pose_missed")
                return None
            expected=None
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
        if skill=="inspect":
            if kind!="survey":
                try:
                    event["survey_check"]=motion.check_survey(model,survey,route,arrays["arm"])
                except h.grasp_safety.Refusal as exc:
                    event["veto"]="survey_"+str(exc)
                    return None
            expected=route.tcp[-1].copy()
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
