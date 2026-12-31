"""Join verified independent and continuous grasp results by order, seed and target.

This is a secondary analysis, not a simulation or a counterfactual success
estimate. Missing opportunities remain missing. Order success is counted
once per order even in jobs requiring multiple grasps.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import grasp_stage as stage, grasp_stage_audit as audit
from scripts import x650_stage_pointing as points


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def exposure(first,second):
    """Observed image coordinates. The targets need not occupy the same pose."""
    for item in (first,second):
        require(item["depth"].shape==item["mask"].shape and item["camera_to_world"].shape==(4,4)
                and item["mask"].any() and np.isfinite(item["camera_to_world"]).all(),"Invalid camera record")
    require(first["mask"].shape==second["mask"].shape and np.array_equal(first["K"],second["K"])
            and first["rgb"].shape==second["rgb"].shape==(*first["mask"].shape,3)
            and first["rgb"].dtype==second["rgb"].dtype==np.uint8,
            "Incompatible intrinsics")
    a,b=[np.asarray(t["camera_to_world"],float) for t in (first,second)]
    r,s=[t["mask"].astype(bool) for t in (first,second)]
    fields=("K","depth","mask","camera_to_world")
    return dict(same_geometry=all(np.array_equal(first[k],second[k],equal_nan=True) for k in fields),
                same_rgb=np.array_equal(first["rgb"],second["rgb"]),
                rgb_mae=float(np.abs(first["rgb"].astype(float)-second["rgb"]).mean()),
                camera_mm=float(np.linalg.norm(a[:3,3]-b[:3,3])*1000),
                angle_deg=float(np.degrees(2*np.arcsin(min(1.,np.linalg.norm(a[:3,:3]-b[:3,:3])/np.sqrt(8.))))),
                mask_overlap=float((r&s).sum()/(r|s).sum()),
                centroid_px=float(np.linalg.norm(np.argwhere(r).mean(0)-np.argwhere(s).mean(0))))


def photos(admitted,plan,orders,slot):
    path,_,_=points._source(admitted,plan,slot)
    entry=stage.load_packet(path,slot["sha256"])
    name=f"{slot['job']}-{slot['seed']}"
    parent=orders/name/name
    variant=parent/"wrist.npz"
    single=variant.is_file()
    require(not single or (slot["index"]==1 and not (parent/"wrist_1.npz").exists()),"Ambiguous wrist frame")
    frame=variant if single else parent/f"wrist_{slot['index']}.npz"
    require(frame.is_file() and not frame.is_symlink(),"Missing continuous wrist exposure")
    actual=stage.load_packet(frame)
    return dict(order_sha256=digest(frame),**exposure(entry,actual))


def event(held,continuous):
    if continuous is None:
        return "never_entered"
    if held:
        return "both_held" if continuous else "isolated_only"
    return "continuous_only" if continuous else "both_failed"


def join(plan,report,arm,compare=None):
    policy=arm["protocol"]
    method=policy["selector"]
    require(method in ("midpoint","stable") and plan["methods"]==[method]
            and plan["identities"][method]==policy["observation_policy"]==stage.METHODS[method]
            and policy["retries"]==0 and policy["viewpoint_mode"]=="single"
            and policy["controller"]=="arc_nmpc","Different selection or execution protocols")
    require(plan["mode"]==report["mode"]=="run" and report["ready"] and not report["issues"]
            and len(report["slots"])==report["planned_per_method"]==plan["planned"],"Unqualified stage results")
    orders={(j,s) for j in plan["jobs"] for s in plan["seeds"]}
    require(orders and len(plan["jobs"])*len(plan["seeds"])==len(orders)==len(arm["records"])
            and {(r["job"],r["seed"]) for r in arm["records"]}==orders,
            "Expected the same complete matrix of orders")
    targets=plan["targets"]
    require(set(targets)=={f"{j}-{s}" for j,s in orders},"Target schedule mismatch")
    slots={}
    for slot in report["slots"]:
        j,s,i=slot["job"],slot["seed"],slot["index"]
        key=(j,s,i)
        ref=f"{j}-{s}"
        require(key not in slots and (j,s) in orders and type(i) is int and 1<=i<=len(targets[ref])
                and slot["method"]==method and slot["status"]=="scored" and slot["observed"] is True
                and not slot["mismatch"] and type(slot["grasped"]) is bool
                and slot["name"]==targets[ref][i-1] and slot["sha256"]==plan["hashes"][ref][i-1]
                and slot["sha256"] and len(slot["sha256"])==64,"Invalid independent score, identity or input digest")
        slots[key]=slot
    require(len(slots)==sum(map(len,targets.values())),"Incomplete independent grid")
    rows=[]
    for record in sorted(arm["records"],key=lambda r:(r["job"],r["seed"])):
        job,seed=record["job"],record["seed"]
        names=targets[f"{job}-{seed}"]
        n=record["entered"]
        spans=record["spans"]
        holds=[v for k,v in record["stages"] if k=="grasp"]
        require(record["status"]=="verified" and len(names)==record["targets"]>0
                and len(spans)==len(holds)==n<=len(names)
                and [item["target"] for item in spans]==names[:n] and all(item["views"]==1 for item in spans)
                and all(type(v) is bool for v in holds) and sum(holds)==record["grasped"]
                and type(record["success"]) is bool and (not record["success"] or sum(holds)==len(names)),
                "Invalid order score, target or stage chain")
        for i,name in enumerate(names,1):
            slot=slots[job,seed,i]
            held=slot["grasped"]
            continuous=holds[i-1] if i<=n else None
            reading=compare(slot) if compare and i<=n else {}
            rows.append(dict(method=method,job=job,seed=seed,index=i,target=name,
                             isolated=held,reached=i<=n,continuous=continuous,relation=event(held,continuous),
                             order_success=record["success"],order_first_failure=record["failed_stage"],
                             order_failed_index=record["failed_cycle"],order_outcome=record["outcome"],
                             source_sha256=slot["sha256"],**reading))
    return rows


def summarize(rows,jobs):
    totals=[]
    for job in [*jobs,"all"]:
        group=[r for r in rows if job in ("all",r["job"])]
        orders=[r for r in group if r["index"]==1]
        counts=Counter(r["relation"] for r in group)
        entered=[r for r in group if r["reached"]]
        unread=[r for r in group if not r["reached"]]
        metrics={}
        if entered and "same_geometry" in entered[0]:
            metrics=dict(same_geometry=sum(r["same_geometry"] for r in entered),
                         same_rgb=sum(r["same_rgb"] for r in entered),
                         median_rgb_mae=float(np.median([r["rgb_mae"] for r in entered])),
                         median_camera_mm=float(np.median([r["camera_mm"] for r in entered])),
                         median_angle_deg=float(np.median([r["angle_deg"] for r in entered])),
                         median_centroid_px=float(np.median([r["centroid_px"] for r in entered])))
        totals.append(dict(job=job,orders=len(orders),success=sum(r["order_success"] for r in orders),
                           planned=len(group),isolated=sum(r["isolated"] for r in group),
                           entered=len(entered),continuous=sum(r["continuous"] for r in entered),
                           isolated_on_entered=sum(r["isolated"] for r in entered),
                           missed_opportunities=len(unread),isolated_on_missed=sum(r["isolated"] for r in unread),
                           **{k:counts[k] for k in ("both_held","isolated_only","continuous_only","both_failed")},
                           **metrics))
    return totals


def analyze(prepared,isolated,paired,orders=None):
    plan,report=(audit.read(isolated/n) for n in ("plan.json","report.json"))
    source=audit.read(prepared/"plan.json")
    admitted=audit.read(prepared/"report.json")
    require(plan["source_plan_sha256"]==digest(prepared/"plan.json")
            and source["mode"]==admitted["mode"]=="prepare" and admitted["ready"] and not admitted["issues"]
            and all(plan[k]==source[k] for k in ("jobs","seeds","targets","planned")),"Different prepared inputs")
    slots={(r["job"],r["seed"],r["index"]):r for r in admitted["slots"] if r["status"]=="accepted"}
    require(len(slots)==len(admitted["slots"])==source["planned"]
            and all(slots.get((s["job"],s["seed"],s["index"]),{}).get("sha256")==s["sha256"] for s in report["slots"]),
            "Changed source exposure")
    data=audit.read(paired)
    arms=[data[k] for k in ("primary","baseline") if data[k]["protocol"]["selector"] in plan["methods"]]
    require(len(arms)==1,"Ambiguous continuous comparison")
    def compare(slot):
        original=slots[slot["job"],slot["seed"],slot["index"]]
        return photos(prepared,source,orders,original)
    rows=join(plan,report,arms[0],compare if orders is not None else None)
    return dict(analysis="paired_target_attrition",stage_plan_sha256=digest(isolated/"plan.json"),
                stage_report_sha256=digest(isolated/"report.json"),continuous_sha256=digest(paired),
                selector=plan["methods"][0],totals=summarize(rows,plan["jobs"]),rows=rows)


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for key in ("prepared","stage","comparison","output","wrists"):
        cli.add_argument("--"+key,type=Path,required=key!="wrists")
    args=cli.parse_args(argv)
    out=args.output.resolve()
    roots=[args.prepared,args.stage,args.comparison.parent]+([args.wrists] if args.wrists else [])
    require(not out.exists() and all(not out.is_relative_to(p.resolve()) for p in roots),"Separate fresh output needed")
    result=analyze(args.prepared,args.stage,args.comparison,args.wrists)
    out.mkdir()
    for key in ("totals","rows"):
        rows=result[key]
        fields=list(dict.fromkeys(f for r in rows for f in r))
        with (out/(key+".tsv")).open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields,delimiter="\t",lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (out/"transfer.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print(json.dumps(result["totals"][-1],allow_nan=False,indent=2))


if __name__=="__main__":
    main()
