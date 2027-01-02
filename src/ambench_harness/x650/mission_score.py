"""Post-flight accounting for unlabelled horizontal work orders.

The public order for multiple items does not specify any hidden visiting order.
Associate each intended region to its nearest initial object before looking at
grasp or placement. A repeated or unrelated assignment cannot earn credit.
"""
import numpy as np

from ..unified import missions
from . import delivery, mission_policy, side_plan, side_score, workcell

JOBS=("K2","K3","A2","A3")
HZ=side_plan.HZ


def assignment(scene,locations):
    """Assign by the survey point only. Do not optimize a permutation for success."""
    if not locations:
        return []
    names=list(scene["objects"])
    points=np.asarray([scene["objects"][name] for name in names])
    labels=[]
    for point in locations:
        distance=np.linalg.norm(points-np.asarray(point),axis=1)
        order=np.argsort(distance)
        if distance[order[0]]>.095 or (len(order)>1 and distance[order[1]]-distance[order[0]]<.025):
            labels.append(None)
        else:
            labels.append(names[int(order[0])])
    return labels


def _reason(event):
    return event.get("veto") or event["action"].get("reason") or "decision_stopped"


def score(case,report,data,events,ticks,starts,*,allow_pivot=False):
    if (case["job"] not in JOBS or len(data.get("t",[]))!=ticks or not events
            or len(starts)>mission_policy.MAX_ITEMS):
        raise ValueError("Invalid episode")
    if ticks:
        side_score._validate(case,report,data,max_cycles=mission_policy.MAX_ITEMS)
    expected=side_plan.targets(case)
    target_count=len(expected)
    first=None
    access={}
    prefix=0
    index = int(events[0]["action"]["skill"] == "change_view")
    search = events[0]["stop_tick"] if index else 0
    if index and (not 0 < search <= 5*HZ or search > ticks or len(events) < 2
                  or events[1]["tick"] != search or not np.all(data["phase"][:search] == "approach")):
        raise ValueError("Invalid initial search")
    if events[index]["action"]["skill"]=="slide":
        prefix=events[index]["stop_tick"]
        if (not 0 < prefix-search <= mission_policy.slide_tool.LIMIT*HZ
                or not np.all(data["phase"][search:prefix]=="access")):
            raise ValueError("Invalid access trace")
    if case["job"]=="K3":
        if not prefix:
            first="access_not_requested"
        else:
            travel=data["SlidingDoor"][:,1]-missions.DOOR_ORIGIN[1]
            if abs(travel[0]-case["initial_open_m"])>.005:
                raise ValueError("Unexpected door reset")
            access.update(start_m=travel[0],opening_m=travel[prefix-1],peak_m=travel.max(),ticks=prefix-search)
            if travel[prefix-1]<missions.MIN_OPEN:
                first="door_not_open"
    if ticks and np.any(data["phase"][prefix:]=="access"):
        raise ValueError("Unexpected repeated access")
    if not starts:
        first=first or _reason(events[-1])
    if len(starts)>target_count:
        first=first or "excess_requested_items"
    labels=assignment(report,[s["input"] for s in starts])
    encountered=set()
    held=[]
    delivered=[]
    cycles=[]
    attempts=0
    last=prefix
    for s,name in zip(starts,labels,strict=True):
        start,end=s["start"],s["stop"]
        allowed=("approach","orient") if allow_pivot else ("approach",)
        if (not last<start<=end<=ticks or s["slot"]!=len(cycles) or bool(end-start)!=s["issued"]
                or not np.isin(data["phase"][last:start],allowed).all()
                or not np.all(data["cycle"][last:end]==s["slot"])):
            raise ValueError("Missing navigation or inconsistent contact")
        last=end
        attempts+=int(s["issued"])
        if name is None or name not in expected or name in encountered:
            reason="repeat_item" if name in encountered else "unrequested_or_unmatched_item"
            row=delivery.no_grasp(reason)
            row.update(outcome=reason)
        elif not s["issued"]:
            decision,=[e for e in events if e["slot"]==s["slot"] and e["kind"].startswith("contact_")]
            row=delivery.no_grasp(_reason(decision))
        else:
            a=data[side_score.path_key(name)][start:end]
            original=workcell.measured_center(report,name,a[0])
            if np.linalg.norm(original-report["objects"][name])>.010:
                row=delivery.no_grasp("target_displaced_before_grasp")
                row.update(outcome="target_displaced_before_grasp")
            else:
                trace=np.column_stack((np.arange(end-start)/HZ,a,data["tcp"][start:end],data["fingers"][start:end]))
                row=workcell.score(dict(case,target=name),report,trace,data["phase"][start:end].tolist(),side_entry=True)
        if name is not None:
            encountered.add(name)
        if row["stages"]["grasp"]:
            held.append(name)
        if row["success"]:
            delivered.append(name)
        if "protected_fruit" in case:
            orchard=side_score._orchard(case,report,data,end,delivered)
            row.update(orchard)
            if orchard["protected_fruit_moved"]:
                row.update(success=False,outcome="protected_fruit_moved")
            if orchard["displaced_targets"]:
                row.update(success=False,outcome="prior_fruit_outside_bin")
                delivered=[k for k in delivered if k not in orchard["displaced_targets"]]
        if not row["success"]:
            first=first or row.get("detail") or row["outcome"]
        cycles.append(dict(row,item=name,slot=s["slot"],start_tick=start,stop_tick=end,attempt=s["issued"]))
    if ticks>last and not np.all(data["phase"][last:]=="approach"):
        raise ValueError("Unaccounted physical commands")
    if ticks and "protected_fruit" in case:
        final=side_score._orchard(case,report,data,ticks,delivered)
        if final["protected_fruit_moved"]:
            first=first or "protected_fruit_moved"
        if final["displaced_targets"]:
            first=first or "prior_fruit_outside_bin"
            delivered=[k for k in delivered if k not in final["displaced_targets"]]
    if set(delivered)!=set(expected) or len(cycles)!=target_count:
        first=first or ( _reason(events[-1]) if events[-1]["action"]["skill"]=="stop" or
                         "veto" in events[-1] else "incomplete_inventory")
    stop=_reason(events[-1]) if "veto" in events[-1] or events[-1]["action"]["skill"]=="stop" else None
    return dict(protocol=mission_policy.PROTOCOL,job=case["job"],seed=case["seed"],
                engine="isaac_lab_physx",controller="arc_nmpc",hz=HZ,ticks=ticks,seconds=ticks/HZ,
                access=access,access_s=prefix/HZ,stop_reason=stop,success=first is None,outcome=first or "delivery_success",
                cycles=cycles,attempts=attempts,entered=len(cycles),required=target_count,
                grasped=held,delivered=delivered,stages=dict(grasp=set(held)==set(expected)),
                observations=len(events),actions=[e.get("veto") or e["action"]["skill"] for e in events],
                model_calls=sum("raw" in e for e in events),sam_calls=sum("mask_sha256" in e for e in events))
