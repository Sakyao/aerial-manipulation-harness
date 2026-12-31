"""K1 clocked recovery. Reach the same clock tick, ask once, score the displacement afterwards."""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import x650_agent_trial as agent
from ambench_harness.x650 import (delivery, feedback_observation, recover_isolated as ipc,
    recover_protocol as p, recover_run as runner, recover_vlm_worker as worker,
    transfer_recovery as transfer)
from ambench_harness.x650.model import X650Model

VERSION = "x650-clocked-k1-v1"
# Fixed before simulation. Distances are world-frame millimetres. Do not fit offsets to observed failures.
MM = {1001:(-90,-170), 1002:(90,-170), 1003:(-150,-160), 1004:(150,-160),
      1005:(-190,-140), 1006:(190,-140)}
ARMS = {"rules":("continue","feedback"), "model":("compact",)}
CONDITIONS = ("nominal","diagonal")


def require(test, message):
    if not test:
        raise ValueError(message)


def clock(_case, _scene, samples, _condition):
    """Only certify the 120 Hz decision window. Never inspect state, condition, or an object."""
    require(len(samples) == p.HANDOFF+1, "Wrong clock")
    return dict(verified=True, scope="elapsed_time_only", tick=p.HANDOFF)


def path(seed, plan, condition, delta=(0.,0.)):
    require(seed in MM and condition in CONDITIONS, "Unexpected perturbation")
    refs = p.path(plan, "nominal", delta)
    sec, _, pos, vel, _, _ = refs
    carry = slice(p.START, p.HANDOFF+p.EXTRA)
    if condition == "diagonal":
        pos[:,:2] += delivery._blend(sec, p.START/p.HZ, 31.75)[:,None]*np.array(MM[seed])/1000
        vel[carry] = np.gradient(pos, 1/p.HZ, axis=0)[carry]
    require(np.all(np.linalg.norm(vel[carry],axis=1) <= .15), "Speed limit exceeded")
    return refs


@contextmanager
def context(seed):
    # Protocol functions are bound to this one fresh Kit process or offline reader.
    def route(plan, condition, delta=(0.,0.)):
        return path(seed, plan, condition, delta)
    adapted = SimpleNamespace(**dict(vars(p), path=route, classify=clock))
    with patch.object(runner,"protocol",adapted), patch.object(runner,"observation",feedback_observation):
        yield


def schedule(arm, build, info=None, checkpoint=None):
    require(arm in ARMS and (info is not None)==(arm=="model"), "Wrong model arm")
    require((checkpoint is not None)==(info is not None), "Missing or extra checkpoint")
    require(agent.point._is_digest(build), "Missing solver identity")
    if info is not None:
        worker.validate_info(info)
    with context(min(MM)):
        cfg=runner._config("cpu", True, True)
    del cfg["short_m"]
    sources=hashlib.sha256((agent._signature()+runner.digest(Path(__file__))).encode()).hexdigest()
    cfg.update(protocol=VERSION, execution="fresh_kit_per_episode", query="clock_only", arm=arm,
               solver_sha256=build, sources_sha256=sources, offsets_mm={str(k):list(v) for k,v in MM.items()})
    if info is not None:
        cfg["model"]=info
        cfg["checkpoint"]=agent.point._protocol(agent.point._identity(info), checkpoint)["checkpoint"]
    rows=[dict(seed=s, condition=c, agent=a)
          for s,c,a in itertools.product(MM, CONDITIONS, ARMS[arm])]
    random.Random(1097).shuffle(rows)
    return dict(config=cfg, episodes=rows)


def read_plan(root):
    plan=runner.load(root/"schedule.json")
    cfg=plan["config"]
    original=schedule(cfg["arm"], cfg["solver_sha256"], cfg.get("model"), cfg.get("checkpoint"))
    require(json.dumps(plan,sort_keys=True)==json.dumps(original,sort_keys=True), "Schedule mismatch")
    return plan


def child(args):
    plan=read_plan(Path(args[0]))
    cfg=plan["config"]
    require(transfer._build(Path(args[2]))==cfg["solver_sha256"], "Build mismatch")
    i=int(args[3])
    with context(plan["episodes"][i]["seed"]):
        ipc.main(args)


def command(root, cache, solver, i):
    return [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "_child",
            str(root),str(cache),str(solver),str(i)]


class Compact:
    def __init__(self, session):
        self.session=session

    def decide(self, public, name):
        require(name=="compact", "Unexpected policy")
        return agent._decision(public,name,self.session.info,worker=self.session)


def run(args):
    root,cache,solver=map(Path.resolve,(args.output,args.kit_root,args.arc_solver))
    require(not root.exists() and root!=cache,"New output directory required")
    build=transfer._build(solver)
    ctx=nullcontext()
    fingerprint=None
    if args.arm=="model":
        require((args.model/"config.json").is_file() and args.threads>0,"Missing local model")
        lock=agent.point._checkpoint_files(args.model)
        fingerprint=agent.point._checkpoint(args.model,lock)
        ctx=worker.Worker(sys.executable,args.model,args.threads)
    root.mkdir(parents=True)
    cache.mkdir(parents=True,exist_ok=True)
    with ctx as session, patch.object(ipc,"_command",command):
        plan=schedule(args.arm,build,session.info if session else None,fingerprint)
        runner.save_json(root/"schedule.json",plan)
        decision=Compact(session) if session else None
        for i,item in enumerate(plan["episodes"]):
            if session:
                require(agent.point._checkpoint_files(args.model)==lock, "Checkpoint changed")
                session.ensure_alive()
            ipc.launch(root,cache,solver,i,item["agent"],decision)
        if session:
            require(agent.point._checkpoint_files(args.model)==lock, "Checkpoint changed")
    result=verify([root],partial=True)
    runner.save_json(root/"clocked.json",result)
    return result


def post_measure(folder, trace):
    """Run only in the offline reader. Never influence whether to ask or what action to take."""
    case=runner.load(folder/"case.json")
    scene=runner.load(folder/(case["scene"]+".json"))
    first=p.classify(case,scene,trace["states"][:p.HANDOFF+1],"nominal")
    return dict(held=first["held"], pre_zone=first["transport"],
                pre_error_mm=float(np.linalg.norm(first["offset_xy_m"])*1000))


def audit_pair(left,right,tick):
    if left is None or right is None:
        return dict(paired=False, commands_equal=False, missing=True)
    match=p.compare(left,right,tick)
    u=left["flight"][:tick,22:29]
    v=right["flight"][:tick,22:29]
    require(u.shape==v.shape==(tick,7),"Missing command history")
    return dict(paired=match["passed"], commands_equal=np.array_equal(u,v), missing=False,
                peak_delta=np.max(np.abs(u-v),axis=0).tolist(), state_check=match)


def metrics(rows):
    results={}
    for (condition,policy) in sorted({(r["condition"],r["agent"]) for r in rows}):
        group=[r for r in rows if r["condition"]==condition and r["agent"]==policy]
        require(len(group)==len(MM) and set(r["seed"] for r in group)==set(MM),"Incomplete group")
        selected=[r for r in group if r["asked"]]
        results[condition+"-"+policy]=dict(n=len(group),asked=len(selected),
            valid=sum(r["valid"] for r in group), interventions=sum(r["moved"] for r in group),
            held=sum(r["held"] for r in selected), in_zone_before=sum(r["pre_zone"] is True for r in selected),
            actual_mm=[round(r["pre_error_mm"],4) for r in selected],
            success=sum(r["success"] for r in group), valid_success=sum(r["valid"] and r["success"] for r in group),
            outcomes=dict(Counter(r["outcome"] for r in group)))
    return results


def verify(roots,*,partial=False):
    require(len(roots)==(1 if partial else 2),"Expected rules and model roots")
    plans={}
    for root in roots:
        plan=read_plan(root)
        cfg=plan["config"]
        require(cfg["arm"] not in plans,"Duplicate arm")
        ipc.check_processes(root,len(plan["episodes"]))
        plans[cfg["arm"]]=(root,plan)
    require(len({plan["config"]["solver_sha256"] for _,plan in plans.values()})==1,"Solver changed")
    agents=[a for k,v in ARMS.items() if k in plans for a in v]
    rows,blocks=[],[]
    model=X650Model("tilt")
    for seed in MM:
        traces,packets={}, {}
        for root,plan in plans.values():
            cfg=plan["config"]
            replay=agent.Replay(cfg["model"]) if "model" in cfg else None
            for i,item in enumerate(plan["episodes"]):
                if item["seed"]!=seed:
                    continue
                k=item["condition"],item["agent"]
                folder=root/f"item_{i:04d}"
                require(folder.is_dir() and not folder.is_symlink() and not any(x.is_symlink() for x in folder.iterdir()),
                        "Missing or linked evidence")
                with context(seed):
                    rec,trace=runner._read_episode(folder,item,cfg,model,experiment=replay)
                require(rec["excluded"] in (None,"no_grasp"),"Unexpected private gate")
                asked=trace is not None
                require(asked==(rec["excluded"] is None),"Missing queried flight")
                valid=bool(asked and (replay is None or rec["decision"]["valid"]))
                final=rec.get("final",{})
                row=dict(**item,asked=asked,valid=valid,moved=bool(final.get("intervened")),
                         success=bool(final.get("success")),outcome=final.get("outcome",rec["excluded"]),
                         receipt_sha256=runner.digest(folder/"recovery.json"))
                if asked:
                    row.update(post_measure(folder,trace))
                    packets[k]=runner.digest(folder/"public.json")
                rows.append(row)
                traces[k]=trace
        pairs=[]
        for c,a in itertools.product(CONDITIONS,agents):
            for d,b,step in [(c,other,p.HANDOFF) for other in agents if a<other]+(
                    [("diagonal",a,p.START)] if c=="nominal" else []):
                result=audit_pair(traces[c,a],traces[d,b],step)
                if c==d:
                    result["same_public"]=bool((c,a) in packets and packets.get((c,a))==packets.get((d,b)))
                pairs.append(dict(conditions=[c,d],agents=[a,b],**result))
        require(len(pairs)==len(agents)**2,"Incomplete comparisons")
        paired=all(r["paired"] for r in pairs)
        blocks.append(dict(seed=seed,paired=paired,identical_commands=all(r["commands_equal"] for r in pairs),
                           same_public=all(r.get("same_public",True) for r in pairs) if len(agents)>1 else None,
                           checks=pairs))
    return dict(version=VERSION,partial=partial,metrics=metrics(rows),rows=rows,blocks=blocks,
                paired=sum(r["paired"] for r in blocks))


def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if argv[:1]==["_child"]:
        return child(argv[1:])
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="command",required=True)
    live=cmd.add_parser("run")
    live.add_argument("--arm",choices=ARMS,required=True)
    live.add_argument("--kit-root",type=Path,required=True)
    live.add_argument("--arc-solver",type=Path,required=True)
    live.add_argument("--threads",type=int,default=10)
    live.add_argument("--model",type=Path,default=worker.MODEL)
    live.add_argument("--output",type=Path,required=True)
    check=cmd.add_parser("verify")
    check.add_argument("--input",type=Path,nargs=2,required=True)
    check.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(argv)
    if args.command=="run":
        result=run(args)
    else:
        result=verify(args.input)
        with args.output.open("x",encoding="utf-8") as out:
            json.dump(result,out,ensure_ascii=False,allow_nan=False,indent=2)
    print(json.dumps(result["metrics"],indent=2))


if __name__=="__main__":
    main()
