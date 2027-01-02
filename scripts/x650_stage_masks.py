"""Paired RGB segmentation at already registered points. Models never see judge masks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import click_segment as clicks
from ambench_harness.x650 import grasp_stage as stage, grasp_stage_audit as audit, point_object
from scripts import x650_stage_pointing as points, x650_parallel as parallel

require=clicks.require
ARMS=("vlm","center")
FILES=("config.json","preprocessor_config.json","model.safetensors")


def fingerprint(model):
    results={}
    for filename in FILES:
        sha=sha256()
        with (model/filename).open("rb") as f:
            for block in iter(lambda:f.read(2**20), b""):
                sha.update(block)
        results[filename]=sha.hexdigest()
    return results


def sources():
    return {p.name:digest(p) for p in map(Path,(__file__,clicks.__file__,clicks.wire.__file__,point_object.__file__,
                                               points.localization.__file__))}


def inputs(root,plan,slots,pointing):
    bound=points.validate(pointing,root,plan,slots)
    result=[]
    for slot in slots:
        path,q,rgb=points._source(root,plan,slot)
        key=q["key"]
        answer=bound[key]
        pixels={arm:point_object.parse(answer["raw"] if arm=="vlm" else "[500,500]",*rgb.shape[1::-1])[1]
                for arm in ARMS}
        result.append((key,path,rgb,pixels))
    return result


def _device(out, gpu, wait_s):
    """Check again after hashing the checkpoint. No examples have been submitted yet."""
    deadline = time.monotonic()+wait_s
    while True:
        ram,_,free,cards=parallel.resources(out)
        device,available=cards[gpu]
        if available>=21800 and ram>=22 and free>=8:
            return device
        left = deadline-time.monotonic()
        status = f"GPU {gpu} free {available} MiB, available RAM {ram:.1f} GiB, storage {free:.1f} GiB"
        require(left>0, "Insufficient resources before segmentation: "+status)
        print("Waiting before segmentation:", status, flush=True)
        time.sleep(min(left, 15.))


def run(root,plan,slots,pointing,model,gpu,out,*,wait_s=0):
    examples=inputs(root,plan,slots,pointing)
    indices=[(i,arm) for i,(_,_,_,pixels) in enumerate(examples) for arm in ARMS if pixels[arm] is not None]
    indices.sort(key=lambda t:sha256(examples[t[0]][2].tobytes()+bytes(str(examples[t[0]][3][t[1]]),"ascii")).digest())
    pairs=[(examples[i][2],examples[i][3][arm]) for i,arm in indices]
    hashes=fingerprint(model)
    device=_device(out,gpu,wait_s)
    print("Segmentation calls",len(pairs),"for",len(slots),"exposures",flush=True)
    runtime,replies=clicks.batch(pairs,model,device)
    cells=dict(zip(indices,replies,strict=True))
    rows=[dict(key=k,**{arm:cells.get((i,arm)) for arm in ARMS}) for i,(k,*_) in enumerate(examples)]
    points.questions._write(out/"predictions.json",dict(protocol=clicks.PROTOCOL,checkpoint=model.name,
        sources=sources(),files=hashes,runtime=runtime,plan_sha256=digest(root/"plan.json"),
        response_sha256=digest(pointing),rows=rows))
    require(hashes==fingerprint(model),"Model changed during inference")


def validate(path,root,plan,slots,pointing):
    data=audit.read(path)
    require(data["protocol"]==clicks.PROTOCOL and data["sources"]==sources()
            and data["plan_sha256"]==digest(root/"plan.json") and data["response_sha256"]==digest(pointing)
            and isinstance(data["checkpoint"],str) and data["checkpoint"] and set(data["files"])==set(FILES)
            and all(isinstance(h,str) and len(h)==64 and set(h)<=set("0123456789abcdef") for h in data["files"].values())
            and set(data["runtime"])=={"torch","transformers","gpu","dtype"} and data["runtime"]["dtype"]=="float32"
            and len(data["rows"])==len(slots)==plan["planned"],"Changed source or unbound segmenter")
    bound={}
    for item,(key,_,rgb,pixels) in zip(data["rows"],inputs(root,plan,slots,pointing),strict=True):
        require(set(item)=={"key",*ARMS} and item["key"]==key and key not in bound,"Changed region binding")
        for arm in ARMS:
            clicks.region(rgb,pixels[arm],item[arm])
        bound[key]={m:item[m] for m in ARMS}
    return bound


def score(path,root,plan,slots,pointing):
    bound=validate(path,root,plan,slots,pointing)
    rows=[]
    for slot,(key,file,rgb,pixels) in zip(slots,inputs(root,plan,slots,pointing),strict=True):
        packet=stage.load_packet(file,slot["sha256"])
        truth=packet["mask"].astype(bool)
        require(truth.any() and truth.shape==rgb.shape[:2],"Missing judge mask")
        row=dict(key=key,job=slot["job"],seed=slot["seed"],index=slot["index"],source_sha256=slot["sha256"])
        for arm in ARMS:
            xy=pixels[arm]
            region=clicks.region(rgb,xy,bound[key][arm])
            row[arm]=dict(pixel=xy,called=xy is not None,hit=xy is not None and bool(truth[xy[1],xy[0]]),
                localization={"segmented":points.localization.surface_error(packet["depth"],packet["K"],region,truth)},
                pixels=int(region.sum()),missed=int((truth&~region).sum()),extra=int((~truth&region).sum()),
                iou=float((truth&region).sum()/(truth|region).sum()),region_sha256=sha256(region.tobytes()).hexdigest())
        rows.append(row)
    totals=[]
    for job in [*plan["jobs"],"all"]:
        for arm in ARMS:
            group=[r[arm] for r in rows if job in ("all",r["job"])]
            totals.append(dict(job=job,arm=arm,planned=len(group),calls=sum(v["called"] for v in group),
                          hit=sum(v["hit"] for v in group),iou50=sum(v["iou"]>=.5 for v in group),
                          mean_iou=sum(v["iou"] for v in group)/len(group)))
    return dict(mode="offline_segmentation",predictions_sha256=digest(path),rows=rows,totals=totals)


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("action",choices=["run","verify"])
    for k in ("input","pointing","output"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--model",type=Path)
    cli.add_argument("--model-gpu",type=int)
    cli.add_argument("--wait-seconds",type=int,default=0,help="Wait before inference for sufficient memory")
    args=cli.parse_args(argv)
    root,pointing,out=(p.resolve() for p in (args.input,args.pointing,args.output))
    plan,qa=(audit.read(root/f) for f in ("plan.json","report.json"))
    slots=qa["slots"]
    require(plan["mode"]==qa["mode"]=="prepare" and qa["ready"] and not qa["issues"]
            and len(slots)==plan["planned"]>0 and all(s["status"]=="accepted" for s in slots)
            and len({(s["job"],s["seed"],s["index"]) for s in slots})==len(slots),"Expected a complete admitted batch")
    if args.action=="run":
        require(args.model and args.model_gpu is not None and args.model_gpu>=0 and args.wait_seconds>=0,
                "Model, GPU and a nonnegative wait required")
        model=args.model.resolve()
        require(all(not out.is_relative_to(p) and not p.is_relative_to(out) for p in (root,pointing.parent,model)),
                "Expected separate output")
        out.mkdir(exist_ok=False)
        run(root,plan,slots,pointing,model,args.model_gpu,out,wait_s=args.wait_seconds)
    result=score(out/"predictions.json",root,plan,slots,pointing)
    if args.action=="run":
        points.questions._write(out/"segments.json",result)
    else:
        require(result==audit.read(out/"segments.json"),"Changed segmentation scores")
    print(json.dumps(result["totals"][-2:],indent=2))


if __name__=="__main__":
    main()
