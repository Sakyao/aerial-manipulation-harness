"""Independent sensor-only flights from a shared horizontal reset."""
import argparse
from collections import Counter
import fcntl
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time

from ambench_harness.x650 import click_segment, horizontal_policy as skills
from ambench_harness.x650 import horizontal_trial as trial, tabletop_wire as wire
from ambench_harness.x650 import physics_device
from scripts import x650_benchmark as batch, x650_parallel as parallel, x650_rgb_service as service
from scripts.x650_tabletop import digest, _files, _assert, _load, stage_sources

MODULE="scripts.x650_horizontal"


def axes(modes,jobs,seeds,*,agenda=False,couplings=False):
    for values,allowed in ((modes,skills.MODES),(jobs,trial._roles(agenda,couplings)[0])):
        _assert(values and set(values)<=set(allowed) and len(values)==len(set(values)),"Unexpected run axes")
    _assert(seeds and len(set(seeds))==len(seeds) and all(type(i) is int and i>=0 for i in seeds),
            "Expected unique nonnegative seeds")
    return [[mode,job,seed] for seed,mode,job in product(seeds,modes,jobs)]


def sources():
    base=Path(trial.__file__).parent
    files=[base/(name+".py") for name in (
        "physics_device","isaac_plant","horizontal_policy","horizontal_trial","side_survey","point_object","surface_region","click_segment",
        "side_motion","side_plan","side_trial","side_score","cloud_execution","cloud_grasp","grasp_safety",
        "cloud_strips","tabletop_wire","tabletop_policy","point_region","workcell","shelf",
        "rgbd","flight","check_l1","mission_policy","mission_score","slide_tool",
        "coupling_policy","coupling_geometry","coupling_motion","coupling_score",
        "high_lamp","high_score","high_layout","lamp_preview","insertion","visual_harness")]
    files.extend([base.parent/"unified"/"missions.py", Path(__file__),Path(__file__).with_name("x650_tabletop.py"),
                  base.parent/"unified"/"interiors.py",base.parent/"unified"/"texture_assets.py",
                  base.parent/"unified"/"surfaces.py",Path(parallel.__file__),
                  Path(service.__file__),Path(service.process.__file__)])
    return {file.name:digest(file) for file in files} | stage_sources()


def _command(action,root,cell,kit):
    return [sys.executable,"-uB","-m",MODULE,action,str(root),*map(str,cell),str(kit)]


def _infer(root,plan,kind,rgb,arg):
    if kind=="ground":
        return service.question(arg,rgb)
    _assert(kind=="segment","Unexpected visual tool")
    with (root/".grounding.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        limit=time.monotonic()+240
        while True:
            ram,_,free,cards=parallel.resources(root)
            uuid,memory=cards[plan["model_gpu"]]
            if memory>=5400 and ram>=20 and free>=plan["min_disk_gib"]:
                break
            if time.monotonic()>=limit:
                raise RuntimeError("Inference card unavailable")
            time.sleep(4)
        meta,records=click_segment.batch([(rgb,arg)],plan["sam"],uuid)
        return meta,records[0]


def worker(args):
    root=args.root
    plan=_load(root/"plan.json")
    cell=[args.mode,args.job,args.seed]
    _assert(plan["sources"]==sources() and cell in plan["cells"],"Unexpected run")
    out=parallel.folder(root,cell)
    if args.cmd=="_flight":
        return trial.run(args.job,args.seed,out,args.mode,args.kit,plan["solver"],
                         lambda prompt,rgb:_infer(root,plan,"ground",rgb,prompt),
                         lambda rgb,xy:_infer(root,plan,"segment",rgb,xy),plan["video"],
                         agenda=plan["protocol"]==trial.mission_policy.PROTOCOL,
                         couplings=plan["protocol"]==trial.coupling_policy.PROTOCOL,
                         device=physics_device.planned(plan))
    with (args.kit/".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fingerprint=digest(root/"plan.json")
        child=subprocess.run(_command("_flight",root,cell,args.kit),pass_fds=(lock.fileno(),))
        if out.is_dir():
            batch._save(out/"exit.json",dict(returncode=child.returncode,plan_sha256=fingerprint,files=_files(out)))
        return child.returncode


def inspect(root,cell,track=None):
    out=parallel.folder(root,cell)
    plan=_load(root/"plan.json")
    receipt=_load(out/"exit.json")
    _assert(type(receipt["returncode"]) is int and receipt["returncode"]==0
            and receipt["plan_sha256"]==digest(root/"plan.json") and receipt["files"]==_files(out)
            and not (out/"failure.txt").exists(),"Nonzero exit or changed evidence")
    physics_device.verify(_load(out/"result.json"), physics_device.planned(plan))
    return dict(json.loads(wire._json(trial.verify(out,*cell,plan))),method=cell[0])


def report(root):
    plan=_load(root/"plan.json")
    agenda=plan["protocol"]==trial.mission_policy.PROTOCOL
    couplings=plan["protocol"]==trial.coupling_policy.PROTOCOL
    cells=axes(plan["modes"],plan["jobs"],plan["seeds"],agenda=agenda,couplings=couplings)
    _assert(plan["protocol"] in (trial.PROTOCOL,trial.mission_policy.PROTOCOL,trial.coupling_policy.PROTOCOL) and plan["sources"]==sources() and cells==plan["cells"],
            "Unexpected schedule or source")
    rows=[inspect(root,cell) for cell in cells]
    _assert(plan["calls_per_cell"]==6 and plan["model_budget"]==len(cells)*6, "Wrong model budget")
    _assert(service.audit_calls(root,plan)==sum(row["model_calls"] for row in rows),
            "Unaccounted model calls")
    counts={}
    for mode,job in product(plan["modes"],plan["jobs"]):
        group=[r for r in rows if r["mode"]==mode and r["job"]==job]
        counts[mode+"/"+job]=dict(planned=len(group),completed=sum(r["success"] for r in group),
            attempted=sum(r["attempts"] for r in group),grasped=sum(r["stages"]["grasp"] is True for r in group),
            reasons=dict(Counter(r.get("detail") or r["outcome"] for r in group)),
            decisions=sum(r["model_calls"] for r in group),segmentations=sum(r["sam_calls"] for r in group))
        if agenda or couplings:
            counts[mode+"/"+job].update(
                stops=dict(Counter(r["stop_reason"] for r in group if r["stop_reason"])),
                required=sum(r["required"] for r in group),
                entered=sum(r["entered"] for r in group),
                verified_grasps=sum(len(r["grasped"]) for r in group),
                delivered=sum(len(r["delivered"]) for r in group))
    return dict(protocol=plan["protocol"],verified=len(rows),rows=rows,summary=counts,
                **physics_device.options(physics_device.planned(plan)))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=parser.add_subparsers(dest="cmd",required=True)
    for action in ("_launch","_flight"):
        cli=sub.add_parser(action)
        cli.add_argument("root",type=Path)
        cli.add_argument("mode")
        cli.add_argument("job")
        cli.add_argument("seed",type=int)
        cli.add_argument("kit",type=Path)
    sub.add_parser("verify").add_argument("--input",type=Path,required=True)
    run=sub.add_parser("run")
    run.add_argument("--output",type=Path,required=True)
    run.add_argument("--seed",nargs="+",type=int,required=True)
    family=run.add_mutually_exclusive_group()
    family.add_argument("--couplings",action="store_true",help="Use inspected guides or plug-in receivers")
    family.add_argument("--agenda",action="store_true",help="Enable a visual slide or up to three distinct items")
    run.add_argument("--jobs",nargs="+",choices=trial.mission_score.JOBS+trial.coupling_score.JOBS)
    run.add_argument("--modes",nargs="+",choices=skills.MODES,default=["depth"])
    run.add_argument("--physics-device", choices=physics_device.WORKER_DEVICES, default=physics_device.DEFAULT)
    run.add_argument("--gpu",type=int,nargs="+",required=True)
    run.add_argument("--per-gpu",type=int,default=1)
    run.add_argument("--model",type=Path,required=True)
    run.add_argument("--sam",type=Path)
    run.add_argument("--model-gpu",type=int,required=True)
    run.add_argument("--min-disk-gib",type=float,default=8.)
    run.add_argument("--kit-roots",type=Path,nargs="+",required=True)
    run.add_argument("--arc-solver",type=Path,required=True)
    run.add_argument("--video",action="store_true")
    run.add_argument("--dry-run",action="store_true")
    args=parser.parse_args(argv)
    if args.cmd.startswith("_"):
        return worker(args)
    if args.cmd=="verify":
        fresh=report(args.input)
        trial.check_l1._match("summary",_load(args.input/"summary.json"),fresh)
        print(json.dumps(fresh["summary"],indent=2))
        return 0
    jobs=trial._roles(args.agenda,args.couplings)[0]
    if args.jobs is None:
        args.jobs=list(jobs)
    if not set(args.jobs)<=set(jobs):
        parser.error("The selected work orders require the corresponding control protocol")
    cells=axes(args.modes,args.jobs,args.seed,agenda=args.agenda,couplings=args.couplings)
    protocol=(trial.coupling_policy.PROTOCOL if args.couplings else
              trial.mission_policy.PROTOCOL if args.agenda else trial.PROTOCOL)
    root=args.output=args.output.resolve()
    kits=args.kit_roots=[p.resolve() for p in args.kit_roots]
    if (len(set(args.gpu))!=len(args.gpu) or min(args.gpu)<0 or args.model_gpu in args.gpu
            or args.model_gpu<0 or args.per_gpu<1 or not 0<args.min_disk_gib<float("inf")
            or len(set(kits))!=len(kits) or any(k.is_relative_to(root) or root.is_relative_to(k) for k in kits)):
        parser.error("Use independent simulations, caches, inference card and storage")
    if len(cells)*6>service.MAX_BATCH:
        parser.error("Split the registered work orders into smaller batches")
    plan=dict(protocol=protocol,cells=cells,jobs=args.jobs,modes=args.modes,seeds=args.seed,
              calls_per_cell=6,model_budget=len(cells)*6,
              model=str(args.model.resolve()),model_config_sha256=digest(args.model/"config.json"),
              model_gpu=args.model_gpu,solver=str(args.arc_solver.resolve()),video=args.video,
              min_disk_gib=args.min_disk_gib,sources=sources(), **physics_device.options(args.physics_device))
    if "sam" in args.modes:
        if args.sam is None:
            parser.error("A segmentation checkpoint is required for this mode")
        plan.update(sam=str(args.sam.resolve()),sam_config_sha256=digest(args.sam/"config.json"))
    if args.dry_run:
        print(json.dumps(plan))
        return 0
    _assert(args.arc_solver.is_dir() and set(args.gpu+[args.model_gpu])<=set(parallel.resources(root.parent)[3]),
            "Unavailable solver or device")
    root.mkdir(exist_ok=False)
    batch._save(root/"plan.json",plan)
    for p in [*kits,*(root/m for m in args.modes)]:
        p.mkdir(exist_ok=True,parents=True)
    with service.session(root,plan):
        status=parallel.schedule(args,cells,launch_command=lambda a,c,k:_command("_launch",root,c,k),
                                 inspect_result=inspect)
    if status:
        return status
    data=report(root)
    batch._save(root/"summary.json",data)
    print(json.dumps(data["summary"],indent=2))
    return 0


if __name__=="__main__":
    sys.exit(main())
