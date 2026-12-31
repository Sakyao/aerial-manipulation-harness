"""Counterfactual instructions on byte-identical tabletop RGB. This is not a flight."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ambench_harness.x650 import tabletop_choice as environment, tabletop_policy as policy
from ambench_harness.x650 import tabletop_wire as wire, tabletop_trial as trial, check_l1
from ambench_harness.x650.l1 import save_json
from scripts import x650_parallel as parallel, x650_tabletop as flight

PROTOCOL="x650-frozen-table-language"
ARM="depth-feedback-nominal"


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def exposures(root):
    plan=flight._load(root/"plan.json")
    summary=flight._load(root/"summary.json")
    require(plan["protocol"]==summary["protocol"]==environment.PROTOCOL
            and plan["sources"]==flight._sources() and len(set(plan["seeds"]))==len(plan["seeds"])
            and summary["verified"]==len(plan["cells"])==len(summary["rows"]),
            "Expected completed paired work orders")
    for seed in plan["seeds"]:
        # A fixed source arm for every seed, including abstentions and placement failures.
        cell=[ARM,"K1",seed]
        base=parallel.folder(root,cell)
        receipt=flight._load(base/"exit.json")
        require(cell in plan["cells"] and receipt["plan_sha256"]==flight.digest(root/"plan.json")
                and receipt["returncode"]==0 and receipt["files"]==flight._files(base),"Changed flight evidence")
        with np.load(base/"survey.npz",allow_pickle=False) as archive:
            frame=policy.public_frame(dict(archive))
        for job in trial.JOBS:
            require([ARM,job,seed] in plan["cells"],"Missing counterfactual work order")
            case=environment.make_case(seed,job)
            prompt=policy.ground_prompt(case["instruction"])
            question=dict(seed=seed,order=job,prompt=prompt,
                          rgb_sha256=sha256(frame["rgb"].tobytes()).hexdigest(),
                          survey_sha256=receipt["files"]["survey.npz"])
            yield question,frame,base


def header(root):
    plan=flight._load(root/"plan.json")
    return dict(protocol=PROTOCOL,plan_sha256=flight.digest(root/"plan.json"),
                code_sha256=flight.digest(Path(__file__)),checkpoint=Path(plan["model"]).name,
                config_sha256=plan["model_config_sha256"])


def run(root,out,gpu):
    out.mkdir(exist_ok=False)
    plan=flight._load(root/"plan.json")
    require(gpu==plan["model_gpu"] and flight.digest(Path(plan["model"])/"config.json")==plan["model_config_sha256"],
            "Wrong checkpoint or assigned device")
    requests=[(q,frame["rgb"]) for q,frame,_ in exposures(root)]
    ram,_,free,cards=parallel.resources(out)
    uuid,available=cards[gpu]
    require(available>=19500 and ram>=20 and free>=plan["min_disk_gib"],"Insufficient free resources")
    # Only the plain prompt and single RGB exposure cross the inference boundary.
    answers=wire.batch_ground([(q["prompt"],rgb) for q,rgb in requests],plan["model"],uuid)
    rows=[dict(question=req[0],answer=reply) for req,reply in zip(requests,answers,strict=True)]
    save_json(out/"responses.json",dict(**header(root),rows=rows))


def diagnose(frame,reply):
    """Unchanged geometric association. A fixed nearest-image-centre control ignores language."""
    try:
        plane,things=policy.candidates(frame)
        sources,dests=policy.affordances(plane,things)
    except policy.Abstain as e:
        return dict(selected=None,nearest=None,sources=0,receivers=0,reason=str(e))
    center=(np.asarray(frame["depth"].shape[::-1])-1)/2
    nearest=min(sources,key=lambda r:r.distance(center)).center.tolist() if sources else None
    try:
        selected=policy.locate(frame,"vlm",reply)["source_xy"]
        reason=None
    except policy.Abstain as e:
        selected,reason=None,str(e)
    return dict(selected=selected,nearest=nearest,sources=len(sources),receivers=len(dests),reason=reason)


def attribute(point,centers):
    if point is None:
        return "absent"
    errors=np.linalg.norm(centers[:,:2]-point,axis=1)
    if min(errors)>=.08:
        return "unmatched"
    return trial.JOBS[int(np.argmin(errors))]


def score(root,out):
    batch=flight._load(out/"responses.json")
    require({k:v for k,v in batch.items() if k!="rows"}==header(root),"Changed model, source or protocol")
    rows=[]
    for (q,frame,base),record in zip(exposures(root),batch["rows"],strict=True):
        a=record["answer"]
        require(record["question"]==q and a["checkpoint"]==batch["checkpoint"]
                and a["config_sha256"]==batch["config_sha256"] and a["decoding"]=="greedy"
                and a["dtype"]=="bfloat16" and a["max_tokens"]==56 and a["inference_s"]>0.,
                "Changed input or decoding")
        output=diagnose(frame,a["raw"])
        # Only the scoring code may associate a proposal with a simulator object.
        case=flight._load(base/"case.json")
        scene=flight._load(base/(case["scene"]+".json"))
        environment.verify_case(base,case,scene)
        require(case["job"]=="K1" and case["seed"]==q["seed"],"Unexpected source arm")
        poses=np.load(base/"articles.npy",allow_pickle=False)
        positions=environment.centers(case,scene,poses[:1])[0]
        label=attribute(output["selected"],positions)
        fixed=attribute(output["nearest"],positions)
        rows.append(dict(seed=q["seed"],requested=q["order"],rgb=q["rgb_sha256"],raw=a["raw"],
                         predicted=label,correct=label==q["order"],blind_label=fixed,blind_correct=fixed==q["order"],
                         **output))
    swapped=0
    for i in range(0,len(rows),2):
        x,y=rows[i:i+2]
        require(x["rgb"]==y["rgb"] and x["seed"]==y["seed"] and x["requested"]!=y["requested"]
                and x["blind_label"]==y["blind_label"],"Unpaired inputs")
        swapped+=int(x["correct"] and y["correct"])
    totals=dict(exposures=len(rows)//2,requests=len(rows),correct=sum(r["correct"] for r in rows),
                both_correct=swapped,blind_correct=sum(r["blind_correct"] for r in rows),
                refusals=sum(r["reason"] is not None for r in rows))
    return dict(protocol=PROTOCOL,response_sha256=flight.digest(out/"responses.json"),totals=totals,rows=rows)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","verify"))
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model-gpu",type=int)
    args=parser.parse_args(argv)
    path=args.output/"report.json"
    if args.command=="run":
        if args.model_gpu is None:
            parser.error("Specify the reserved model device")
        run(args.input,args.output,args.model_gpu)
    report=score(args.input,args.output)
    if args.command=="run":
        save_json(path,report)
    else:
        saved=flight._load(path)
        check_l1._match("offline language",saved,report)
        check_l1._match("offline language",report,saved)
    print(json.dumps(report["totals"]))


if __name__=="__main__":
    main()
