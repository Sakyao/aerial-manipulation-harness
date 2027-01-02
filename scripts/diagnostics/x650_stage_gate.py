"""Offline decision coverage on a complete, already admitted and content-bound grasp batch.

Reports how often a trajectory would have been sent. Not an Isaac run and
not evidence of grasp success. Ground truth is used for scoring only in the
pointing conditions, and provided as the mask in the two assisted arms.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import benchmark, grasp_stage as stage, grasp_stage_audit as audit
from ambench_harness.x650.model import X650Model
from scripts import x650_stage_pointing as points

METHODS = ("stable","midpoint","pointed","center")
RGB_MASKS = {"segmented":"vlm", "segmented_center":"center"}
SURFACE = {"surface":"vlm", "surface_center":"center"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def choose(model, method, frame, case, scene, index, independent, answer):
    require((method in METHODS or method in RGB_MASKS or method in SURFACE), "Unknown matched decision")
    origin = case["job"]
    top = origin in stage.TOP
    receipt = {}
    if method == "center":
        answer = dict(rgb_sha256=answer["rgb_sha256"],raw="[500,500]")
        method = "pointed"
    elif method in ("segmented_center", "surface_center"):
        answer = dict(answer,raw="[500,500]")
        method = method.removesuffix("_center")
    before = 0
    if not (independent or top):
        view = stage.plan.station(case,scene,index)
        before = sum(map(len,stage.observation_prefix(case,view)))
    stage.execute(model,method,frame,case,scene,index,before,lambda route:None,receipt,
                  (lambda grasp:None) if top else None, isolated=independent,
                  answer=answer if method in stage.RGB_METHODS else None)
    require("refusal" in receipt or "decision" in receipt,"Missing decision")
    return receipt


def row(method,result,slot,measured):
    require((method in METHODS or method in RGB_MASKS or method in SURFACE) and ("refusal" in result or "decision" in result), "Missing decision")
    require("refusal" not in result or bool(result["refusal"]), "Missing rejection reason")
    expected = {"center":"center","pointed":"vlm",**RGB_MASKS,**SURFACE}.get(method)
    region = measured[expected] if expected else None
    if region is not None:
        require(result["perception"]["region_sha256"]==region["region_sha256"] and
                result["perception"]["pixel"]==region["pixel"], "Changed pointing mask or pixel")
    reason = result.get("refusal")
    return dict(method=method,job=slot["job"],seed=slot["seed"],index=slot["index"],
                input_sha256=slot["sha256"], point_status=region["status"] if region else None,
                hit=region["hit"] if region else None,iou=region["iou"] if region else None,
                proposed="decision" in result, commanded=reason is None,reason=reason)


def surface_measure(frame, raw, truth):
    from ambench_harness.x650 import surface_region
    sensor = {key:frame[key] for key in surface_region.CAMERA}
    estimated, record = surface_region.predict(sensor, raw, 2*stage.plan.OPEN)
    mask = estimated["mask"]
    require(mask.shape == truth.shape and truth.any(), "Missing or mismatched judge mask")
    xy = record["pixel"]
    return dict(**record, hit=bool(xy is not None and truth[xy[1], xy[0]]),
                iou=float(np.count_nonzero(mask & truth)/np.count_nonzero(mask | truth)))


def analyze(root,outputs,segmentation=None,*,surface=False):
    require(not (surface and segmentation is not None), "Select one region protocol")
    plan,report=(audit.read(root/f) for f in ("plan.json","report.json"))
    slots=report["slots"]
    require(len(plan["jobs"]) == len(set(plan["jobs"])) and len(plan["seeds"]) == len(set(plan["seeds"]))
            and len(slots)>0, "Expected a non-empty batch of unique jobs and seeds")
    keys={(j,s,i) for j in plan["jobs"] for s in plan["seeds"]
          for i in range(1,len(plan["targets"][f"{j}-{s}"])+1)}
    require(plan["mode"]==report["mode"]=="prepare" and report["ready"] and not report["issues"]
            and {(s["job"],s["seed"],s["index"]) for s in slots}==keys
            and len(keys)==len(slots)==plan["planned"],"Incomplete or unqualified entry batch")
    measurements=points.score(root,plan,slots,outputs)
    require(measurements==audit.read(outputs/"pointing.json"),"Non-reproducing offline scores")
    replies=points.validate(outputs/"responses.json",root,plan,slots)
    methods=METHODS
    extra={}
    if surface:
        from ambench_harness.x650 import surface_region
        methods=tuple(SURFACE)
        extra["surface_sha256"]=digest(Path(surface_region.__file__))
    if segmentation is not None:
        from scripts import x650_stage_masks as masks
        path=segmentation/"predictions.json"
        summary=masks.score(path,root,plan,slots,outputs/"responses.json")
        require(summary==audit.read(segmentation/"segments.json"), "Changed segmentation scores")
        segments=masks.validate(path,root,plan,slots,outputs/"responses.json")
        extra["predictions_sha256"]=digest(path)
        methods=tuple(RGB_MASKS)
        for item,new in zip(measurements["rows"],summary["rows"],strict=True):
            require(item["key"]==new["key"],"Mismatched predictions")
            for arm in masks.ARMS:
                require(item[arm]["pixel"]==new[arm]["pixel"] and item[arm]["hit"]==new[arm]["hit"],
                        "Point or judge changed")
                item[arm]=dict(new[arm],status=item[arm]["status"])
    model=X650Model("tilt")
    rows=[]
    for slot,measured in zip(slots,measurements["rows"],strict=True):
        path,q,_=points._source(root,plan,slot)
        frame=stage.load_packet(path,slot["sha256"])
        folder=path.parent
        exit_record=audit.read(folder/"exit.json")
        require(exit_record["returncode"]==0 and exit_record["plan_sha256"]==digest(root/"plan.json")
                and all(exit_record["files"][k]==digest(folder/k) for k in (path.name,"case.json","scene.json")),
                "Unbound packet or controller setup")
        case,scene=(audit.read(folder/k) for k in ("case.json","scene.json"))
        key=q["key"]
        require(slot["job"]==case["job"] and slot["seed"]==case["seed"] and measured["key"]==key,
                "Mismatched job or seed")
        independent=f"{slot['job']}-{slot['seed']}" in plan.get("wall_starts",{})
        with benchmark.scene(slot["job"],"geometry"):
            for method in methods:
                answer=replies[key]
                if method in RGB_MASKS:
                    answer=dict(answer,segmentation=segments[key][RGB_MASKS[method]])
                result=choose(model,method,frame,case,scene,slot["index"]-1,independent,answer)
                if method in SURFACE:
                    arm=SURFACE[method]
                    raw=answer["raw"] if arm=="vlm" else "[500,500]"
                    assessment=surface_measure(frame,raw,frame["mask"].astype(bool))
                    require(assessment["pixel"]==measured[arm]["pixel"] and
                            assessment["hit"]==measured[arm]["hit"], "Changed point prompt")
                    rows.append(row(method,result,slot,{arm:assessment}))
                else:
                    rows.append(row(method,result,slot,measured))
    totals=[]
    for method in methods:
        for job in [*plan["jobs"],"all"]:
            group=[r for r in rows if r["method"]==method and job in ("all",r["job"])]
            totals.append(dict(method=method,job=job,observed=len(group),
                               commanded=sum(r["commanded"] for r in group),
                               command_on_miss=sum(r["commanded"] and r["hit"] is False for r in group),
                               refusals=dict(Counter(r["reason"] for r in group if not r["commanded"]))))
    return dict(mode="offline_command_decisions",plan_sha256=digest(root/"plan.json"),
                responses_sha256=measurements["response_sha256"],totals=totals,rows=rows,**extra)


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("input","grounding","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    region=cli.add_mutually_exclusive_group()
    region.add_argument("--surface",action="store_true",help="Evaluate depth edges and support")
    region.add_argument("--segmentation",type=Path,help="Evaluate only the two frozen SAM mask conditions")
    args=cli.parse_args(argv)
    root,ground,out=[p.resolve() for p in (args.input,args.grounding,args.output)]
    require(not out.exists() and all(not out.is_relative_to(p) for p in (root,ground)),
            "Expected a separate, fresh output")
    alternative=args.segmentation.resolve() if args.segmentation else None
    require(alternative is None or not out.is_relative_to(alternative),"Keep segmentation inputs separate")
    result=analyze(root,ground,alternative,surface=args.surface)
    out.mkdir()
    (out/"decisions.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    with (out/"decisions.tsv").open("x",newline="") as fp:
        table=csv.DictWriter(fp,fieldnames=list(result["rows"][0]),delimiter="\t",lineterminator="\n")
        table.writeheader()
        table.writerows(result["rows"])
    for group in result["totals"]:
        if group["job"]=="all":
            print(group["method"],group["commanded"],group["observed"],group["command_on_miss"])


if __name__=="__main__":
    main()
