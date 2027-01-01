"""Post-flight evidence of extraction, separate from the scored handling pose.

Reads an audited batch. It never changes a verdict, starts a simulator, or
passes measurements to a policy. A moving body and a gripper may co-move
without bilateral contact. This diagnostic is not a force measurement.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ambench_harness.x650 import check_l1, high_lamp, high_score
from ambench_harness.x650.flight import HZ
from ambench_harness.x650.model import X650Model


def _need(ok,message):
    if not ok:
        raise ValueError(message)


def _json(path):
    return json.loads(path.read_bytes())


def trace(t,tcp,body,fingers,opening,source,axis,width):
    """Quantify motion during the first continuous closed interval.

    Preserve the original extraction, dwell, source, lateral centering,
    transverse position, orientation and drift tests. Report the axial
    position as a continuous quantity instead of requiring the reference
    pose's 11 mm cutoff. No commanded phase boundary is used for detection.
    """
    t=np.asarray(t,dtype=float)
    n=len(t)
    source=np.asarray(source,float)
    axis=np.asarray(axis,float)
    fingers=np.asarray(fingers,float)
    _need(n>=2 and t.shape==(n,) and np.isfinite(t).all()
          and np.allclose(t-t[0],np.arange(n)/HZ,atol=1.e-7,rtol=0.)
          and source.shape==(3,) and axis.shape==(3,) and np.isfinite(source).all()
          and np.isclose(np.linalg.norm(axis),1.) and 0<=opening<width<.10
          and fingers.shape==(n,2) and np.isfinite(fingers).all()
          and np.min(fingers)>=-.0005 and np.max(fingers)<=.0315,"Invalid observation series")
    p,r=high_score._pose(body,n)
    tool,wrist=high_score._pose(tcp,n)
    local=wrist.inv().apply(p-tool)
    orientation=wrist.inv()*r
    gap=opening+fingers.sum(axis=1)
    opened=fingers.min(axis=1)>=.0285
    centred=np.abs(local[:,1]-(fingers[:,0]-fingers[:,1])/2)<=.005
    angle=(high_score.tool_rotation*orientation).magnitude()
    offset=np.abs(local[:,2])
    candidate=((np.abs(gap-width)<=.004)&centred&(np.abs(local[:,0])<=.014)&(angle<=.14))
    standard=candidate&(offset<=.011)
    valid_pose=high_score._first(standard,0,HZ//20+1)
    first=high_score._first(candidate,0,HZ//20+1)
    displacement=(p-source)@axis
    moved=(np.linalg.norm(p-source,axis=1)>.006)|(r.magnitude()>.10)
    row=dict(co_motion=False,diagnosis="no_closed_interval",closed_s=None,
             scored_pose_candidate_s=None if valid_pose is None else float(t[valid_pose]),
             maximum_extraction_mm=float(1000*displacement.max()),
             offset_at_closure_mm=None,peak_offset_mm=None,peak_drift_mm=None,
             peak_rotation_rad=None,extracted_s=None)
    if first is None:
        return row
    row.update(closed_s=float(t[first]),offset_at_closure_mm=float(offset[first]*1000))
    if not opened[:first].any() or moved[:first+1].any():
        return dict(row,diagnosis="unobserved_closure_or_displaced_source")
    drift=np.linalg.norm(local-local[first],axis=1)
    rotation=(orientation[first].inv()*orientation).magnitude()
    held=candidate&(drift<=.010)&(rotation<=.12)
    end=high_score._first(held&(displacement>=.10),first,high_score.WINDOW)
    if end is None:
        return dict(row,diagnosis="no_sustained_extraction")
    end+=high_score.WINDOW-1
    ix=slice(first,end+1)
    if not held[ix].all():
        return dict(row,diagnosis="discontinuous_coupling")
    return dict(row,co_motion=True,diagnosis=("axial_offset_outside_pose" if
                  offset[ix].max()>.011 else "within_axial_limit"),
                extracted_s=float(t[end]),peak_offset_mm=float(1000*offset[ix].max()),
                peak_drift_mm=float(1000*drift[ix].max()),peak_rotation_rad=float(rotation[ix].max()))


def one(root,job,seed,method,opening):
    key=f"{job}-{seed}"
    parent=root/method/key
    folder=parent/key
    audit=_json(parent/"audit.json")
    result=_json(folder/"result.json")
    case=_json(folder/"case.json")
    _need(audit["verified"] is True and not audit["errors"] and audit["checked"]==audit["planned"]==1
          and audit["protocol"]["method"]==method and audit["seeds"]==[seed]
          and list(audit["jobs"])==[job] and case["job"]==result["job"]==job
          and case["seed"]==result["seed"]==seed and result["retries"]==0,"Wrong audited flight")
    states=folder/"states.npz"
    with np.load(states,allow_pickle=False) as raw:
        data={k:raw[k] for k in ("t","tcp","cycle","fingers","segment",*case["objects"])}
    verdict=high_score.evaluate(case,data["t"],data["tcp"],data["fingers"],
                                data.get("new_lamp"),data.get("old_lamp"))
    check_l1._match("physical",result,verdict)
    digest=sha256(states.read_bytes()).hexdigest()
    for i,key in enumerate(high_lamp.ORDERS[job]):
        old=key=="old_lamp"
        who=key.split("_")[0]
        credited=result["stages"][who+"_grasp"]
        ix=np.flatnonzero(data["cycle"]==i)
        entry=dict(job=job,seed=seed,part=who,method=method,outcome=result["outcome"],
                   success=result["success"],entered=bool(len(ix)),grasp=credited,
                   state_sha256=digest)
        if not len(ix):
            _need(credited is None,"Missing credited cycle")
            yield dict(entry,diagnosis="not_entered")
            continue
        _need(len(ix)>1 and (np.diff(ix)==1).all(),"Split cycle")
        source=case["seat" if old else "supply"]
        direction=[-1.,0.,0.] if old else [0.,0.,1.]
        row=trace(*(data[k][ix] for k in ("t","tcp",key,"fingers")),opening,source,direction,case["width_m"])
        body=data[key]
        pose,rot=high_score._pose(body,len(body))
        depth,_,_,_,inserted,_=high_score.geometry(pose,rot)
        target=np.array(case["recycle" if old else "seat"])
        aligned=high_score.in_tray(pose,rot,target) if old else inserted
        op=ix[data["segment"][ix]=="open"]
        release=int(op[0]) if len(op) else None
        rest=slice(-high_score.WINDOW,None)
        at_rest=(len(pose)>=high_score.WINDOW and np.all(aligned[rest])
                 and np.all(np.abs(pose[rest,2]-target[2])<=.003)
                 and np.max(np.linalg.norm(pose[rest]-pose[-1],axis=1))<=.003)
        yield dict(entry,**row,final_supported_position=bool(at_rest),
                   opening_command_s=None if release is None else float(data["t"][release]),
                   offset_at_opening_mm=None if release is None else
                        float(np.linalg.norm(pose[release]-target)*1000),
                   depth_at_opening_mm=None if release is None or old else float(depth[release]*1000),
                   highest_z_m=float(pose[ix,2].max()),final_z_m=float(pose[-1,2]))


def audit(root,method,seeds):
    _need(method in ("geometry","mask") and seeds and len(seeds)==len(set(seeds))
          and all(type(i) is int and i>=0 for i in seeds),"Invalid selection")
    opening=X650Model("tilt").opening(0.)
    rows=[row for job in high_lamp.ORDERS for seed in seeds for row in one(root,job,seed,method,opening)]
    summary=[]
    for job,names in high_lamp.ORDERS.items():
        for name in names:
            part=name.split("_")[0]
            sub=[r for r in rows if r["job"]==job and r["part"]==part]
            coupled=[r for r in sub if r.get("co_motion")]
            offsets=[r["offset_at_closure_mm"] for r in coupled]
            summary.append(dict(job=job,part=part,method=method,planned=len(sub),
                entered=sum(r["entered"] for r in sub),co_motion=len(coupled),
                grasp=sum(r["grasp"] is True for r in sub),
                outside_pose=sum(r["diagnosis"]=="axial_offset_outside_pose" for r in sub),
                median_offset_mm=float(np.median(offsets)) if offsets else None,
                final_supported=sum(r.get("final_supported_position") is True for r in sub),
                episode_success=sum(r["success"] for r in sub)))
    return dict(kind="offline_motion_diagnostic",changed_scores=False,rows=rows,summary=summary)


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--input",type=Path,required=True)
    cli.add_argument("--method",choices=["geometry","mask"],required=True)
    cli.add_argument("--seed",nargs="+",type=int,required=True)
    cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args(argv)
    result=audit(a.input,a.method,a.seed)
    text=json.dumps(result,indent=2,allow_nan=False)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"diagnostic.json").write_text(text+"\n")
    for name in ("summary","rows"):
        rows=result[name]
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (a.output/(name+".tsv")).open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields,delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    print(a.output/"summary.tsv")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
