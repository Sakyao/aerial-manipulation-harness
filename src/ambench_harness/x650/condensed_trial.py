"""Independent, paired compact L1 flights with two precompiled HPIPM condensation settings."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np

from scripts import x650_condensing as study
from . import arc_nmpc, compact_trial as base
from .delivery import TICKS

PROTOCOL = "x650-compact-condensing-physical-v1"
MODULE = "ambench_harness.x650.condensed_trial"
GRID = (32,8)
_check, _read, _save = base._require, base._read, base._save
_EXPECTED = (ValueError, RuntimeError, OSError, IndexError, KeyError, TypeError, BadZipFile)


def _schedule(jobs,seeds):
    # Reuse alternating dispatch order only. Both flights use exactly the compact controller.
    return [dict(row,backend="compact",cond_N=32 if row["backend"]=="fast" else 8)
            for row in base._schedule(jobs,seeds,False)]


def _folder(root,row):
    return base._folder(root,dict(row,backend=f"cond{row['cond_N']}"))


def _runtime(build):
    actual = study._libraries(build,list(GRID))
    _check(actual == _read(build/"build.json"), "Expected unchanged 32/8 solver build")
    runtime = base._runtime(build/"32")
    runtime.update(build=actual)
    runtime["sources"].update(condensed_trial=study._sha(Path(__file__)),x650_condensing=study._sha(Path(study.__file__)))
    return runtime


def _plan(root,build=None):
    plan = _read(root/"plan.json")
    _check(plan["protocol"]==PROTOCOL and plan["schedule"]==_schedule(plan["jobs"],plan["seeds"]),
           "Wrong physical protocol or schedule")
    built = plan["runtime"]["build"]
    _check(built["version"]==study.VERSION and built["grid"]==list(GRID), "Expected 32/8 solver manifest")
    study._check_libraries(built["libraries"],list(GRID))
    if build is not None:
        _check(str(build)==plan["build"] and _runtime(build)==plan["runtime"],"Changed code, solver or environment")
    return plan


def _binding(plan,n,block):
    _check(block==study.N*study.NU//n,"Wrong compiled condensation block")
    return dict(qp_solver_cond_N=n,pcond_R=int(block),solver_files=plan["runtime"]["build"]["libraries"][str(n)])


def _loader(build,n,loaded):
    def open_solver(directory,*,native=False):
        _check(not loaded and native and Path(directory).resolve()==build/str(n),"Wrong or repeated solver load")
        solver, = study._load(build,[n])
        loaded.append(solver)
        return solver
    return open_solver


@contextmanager
def _installed(plan,identity):
    """Check the controller's actual solver after the final physical step, outside the timers."""
    n,build = identity["cond_N"],Path(plan["build"])
    loaded,controls = [],[]
    with base._installed("compact",identity):
        original,make = base.l1.run,base.l1.make_control

        def capture(*args,**kwargs):
            ctl = make(*args,**kwargs)
            _check(len(loaded)==1 and not controls and ctl.controller.solver is loaded[0],"Solver not attached")
            controls.append(ctl)
            return ctl

        def run(*args,**kwargs):
            result = original(*args,**kwargs)
            solver, = loaded
            ctl, = controls
            _check(ctl.controller.solver is solver and solver._warm and
                   len(ctl.controller.samples)==result["nmpc"]["solves"]==base.HZ+result.get("ticks",0),
                   "Incomplete physical solver trace")
            block = study._dimension(solver._solver,n)
            _check(study._libraries(build,list(GRID))==plan["runtime"]["build"],"Solver changed during flight")
            return dict(result,condensing=_binding(plan,n,block))

        with patch.object(arc_nmpc,"open_solver",_loader(build,n,loaded)), \
                patch.object(base.l1,"make_control",capture),patch.object(base.l1,"run",run):
            yield


def _child(root,index):
    build = Path(_read(root/"plan.json")["build"])
    plan = _plan(root,build)
    row = plan["schedule"][index]
    identity = dict(**row,protocol=PROTOCOL,run_id=plan["run_id"],index=index,pid=os.getpid())
    args = base._args(dict(plan,arc_solver=str(build/str(row["cond_N"]))),row,_folder(root,row))
    with _installed(plan,identity), patch.object(sys,"argv",["l1",*args]):
        base.l1.main()


def _arm(root,plan,index,pids):
    row = plan["schedule"][index]
    folder = _folder(root,row)
    process = _read(folder.with_suffix(".process.json"))
    pid = process["pid"]
    _check(type(pid) is int and pid>0 and pid not in pids and process["returncode"]==0,
           "Failed or non-independent process")
    pids.add(pid)
    identity = dict(**row,protocol=PROTOCOL,run_id=plan["run_id"],index=index,pid=pid)
    actual = _read(folder/"result.json")
    _check(actual["trial"]==dict(identity,**base._label("compact")), "Trial identity mismatch")
    n = row["cond_N"]
    _check(actual["condensing"]==_binding(plan,n,study.N*study.NU//n),"Missing solver binding")
    arm = base._audit_arm(folder,row,identity)
    layer = folder/(arm["case"]["scene"]+".usda")
    _check(study._sha(layer)==arm["scene"]["layer_sha256"],"Scene layer mismatch")
    arm["metrics"].update(condensing=actual["condensing"],layer_sha256=arm["scene"]["layer_sha256"])
    return arm


def _replay(inputs,build,n):
    loaded = []
    with patch.object(base.compact_replay,"open_solver",_loader(build,n,loaded)):
        data = base._replay(inputs,"compact",build/str(n))
    solver, = loaded
    _check(solver._warm,"Replay solver missing")
    study._dimension(solver._solver,n)
    return data


def _proof(folder,arm,source,build):
    """Two fresh solver runs on this entire measured stream, including settling."""
    predicted,files = {},{}
    data = arm["inputs"]
    for n in GRID:
        path = folder/f"cond{n}-on-{source}.npz"
        if build is not None:
            replayed = _replay(data,build,n)
            with path.open("xb") as stream:
                np.savez_compressed(stream,data=replayed)
        predicted[n] = base._array(path,len(data),33)
        files[path.name] = study._sha(path)
    _check(base._equal(predicted[source],arm["outputs"]),f"cond{source} cannot reproduce own flight")
    error = np.abs(predicted[32]-predicted[8]).max(axis=0)
    _check(error.max()<=study.LIMIT,f"Cross-solver discrepancy {error.max()} exceeds {study.LIMIT}")
    groups = np.split(error,np.cumsum(list(study.OUTPUTS.values()))[:-1])
    return dict(source_cond_N=source,ticks=len(data),files=files,
                bitwise_equal=base._equal(predicted[32],predicted[8]),own_bitwise_equal=True,
                max_abs_delta={key:float(group.max()) for key,group in zip(study.OUTPUTS,groups,strict=True)})


def _pair(folder,arms,build=None):
    a,b = (arms[n] for n in GRID)
    _check(a["case"]==b["case"] and a["scene"]==b["scene"],"Different nominal case or scene")
    x,y = a["inputs"],b["inputs"]
    size = min(len(x),len(y))
    mismatch = np.flatnonzero(np.any(x[:size].view(np.uint64)!=y[:size].view(np.uint64),axis=1))
    prefix = int(mismatch[0]) if mismatch.size else size
    identical = len(x)==len(y)==prefix
    proofs = [_proof(folder,a,32,build)]
    if identical:
        _check(base._equal(base._array(folder/"cond8-on-32.npz",len(y),33),b["outputs"]),
               "cond8 cannot reproduce own flight")
    else:
        proofs.append(_proof(folder,b,8,build))
    p,q = a["metrics"],b["metrics"]
    outcome = all(p[k]==q[k] for k in ("success","stages","outcome","audit_passed"))
    return dict(job=p["job"],seed=p["seed"],same_inputs=identical,matched_prefix_steps=prefix,
                same_settle=a["settled"]==b["settled"],same_first_frame=base._same_frame(a,b),
                same_physical_verdict=outcome,both_full_motion=p["ticks"]==q["ticks"]==TICKS,
                same_states=p["evidence_sha256"].get("states.csv")==q["evidence_sha256"].get("states.csv")
                    if p["ticks"] and q["ticks"] else None,
                motion_timing_pair=identical and p["ticks"]>0,proofs=proofs)


def _summary(groups,matched=False):
    summary = {}
    for key,rows in groups.items():
        block = {}
        for n in GRID:
            entries = [r[n] for r in rows]
            ts = [a["timing"] for a in entries if a["timing"]]
            block[str(n)] = dict(episodes=len(entries),successes=sum(a["metrics"]["success"] for a in entries),
                motion_episodes=len(ts),ticks=sum(len(t["control"]) for t in ts),
                timings={k:base._stats(np.concatenate([t[k] for t in ts])) for k in ts[0]} if ts else {})
        if matched:
            ref,test = (np.concatenate([r[n]["timing"]["control"] for r in rows]) for n in GRID)
            block["control_change"] = dict(mean_reduction=float(1.-test.mean()/ref.mean()),
                p50_reduction=float(1.-np.median(test)/np.median(ref)),median_saving_us=float(np.median(ref-test)/1e3))
        summary[key] = block
    return summary


def audit(root,build=None):
    plan = _plan(root,build)
    records,pairs,issues = [],[],[]
    pids = set()
    groups,full,matched = defaultdict(list),defaultdict(list),defaultdict(list)
    for start in range(0,len(plan["schedule"]),2):
        arms = {}
        for i in (start,start+1):
            row = plan["schedule"][i]
            try:
                arm = _arm(root,plan,i,pids)
                records.append(arm["metrics"])
                arms[row["cond_N"]] = arm
            except _EXPECTED as exc:
                issues.append(dict(**row,error=str(exc)))
        if len(arms)!=2:
            continue
        try:
            pair = _pair(_folder(root,row).parent,arms,build)
            pairs.append(pair)
            for group in ("all",row["job"]):
                groups[group].append(arms)
                if pair["both_full_motion"]:
                    full[group].append(arms)
                if pair["motion_timing_pair"]:
                    matched[group].append(arms)
        except _EXPECTED as exc:
            issues.append(dict(job=row["job"],seed=row["seed"],backend="pair",error=str(exc)))
    return dict(protocol=PROTOCOL,plan_sha256=study._sha(root/"plan.json"),complete=not issues,
                independent_flights=len(records),verified_pairs=len(pairs),episodes=records,pairs=pairs,issues=issues,
                closed_loop=_summary(groups),full_motion=_summary(full),matched_inputs=_summary(matched,matched=True))


def run(args):
    root,build = args.output.resolve(),args.build.resolve()
    schedule = _schedule(args.jobs,args.seed)
    plan = dict(protocol=PROTOCOL,jobs=args.jobs,seeds=args.seed,schedule=schedule,build=str(build),
                runtime=_runtime(build),kit_root=str(args.kit_root.resolve()),run_id=uuid4().hex)
    root.mkdir(parents=True)
    _save(root/"plan.json",plan)
    for i,row in enumerate(schedule):
        folder = _folder(root,row)
        folder.parent.mkdir(exist_ok=True)
        command = [sys.executable,"-m",MODULE,"_child",str(root),str(i)]
        print(f"{i+1}/{len(schedule)} {folder}",flush=True)
        with folder.with_suffix(".log").open("xb") as log:
            with subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT) as child:
                rc = child.wait()
        _save(folder.with_suffix(".process.json"),dict(pid=child.pid,returncode=rc))
    report = audit(root,build)
    _save(root/"comparison.json",report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    batch = sub.add_parser("run")
    batch.add_argument("--jobs",nargs="+",choices=base.JOBS,default=list(base.JOBS))
    batch.add_argument("--seed",type=int,nargs="+",required=True)
    for key in ("build","kit-root","output"):
        batch.add_argument("--"+key,type=Path,required=True)
    sub.add_parser("verify").add_argument("--input",type=Path,required=True)
    child = sub.add_parser("_child")
    child.add_argument("root",type=Path)
    child.add_argument("index",type=int)
    args = parser.parse_args(argv)
    if args.mode=="_child":
        return _child(args.root,args.index)
    if args.mode=="run":
        report = run(args)
    else:
        report = audit(args.input)
        _check(report==_read(args.input/"comparison.json"),"Audit differs from comparison.json")
    print(json.dumps({k:report[k] for k in ("complete","independent_flights","verified_pairs","issues","matched_inputs")},
                     allow_nan=False,indent=2))
    if not report["complete"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
