"""Matched live feedback with two external policies and one isolated, local RGB model.

The simulator's trusted adapter submits the public packet over a private local
socket. The model process receives only one RGB frame and a fresh prompt. There
is no persistent dialogue, observation lookup or second attempt.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import select
import socketserver
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from threading import Thread

from ambench_harness.recovery import motion_language as agent
from ambench_harness.unified.stages import digest
from ambench_harness.x650 import recovery_decision as trial, tabletop_wire as wire
from scripts import x650_parallel as parallel

PROTOCOL = "x650-motion-tool-ablation"
ARMS = dict(zip(trial.EXTERNAL,agent.MODES,strict=True))
CHANNEL = "X650_MOTION_CHANNEL"
MAX_BYTES = 2**21
MODULE = "scripts.x650_motion_model"
require = agent.require


def save(f, data):
    with f.open("x") as out:
        out.write(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False)+"\n")


def read(f):
    require(f.is_file() and not f.is_symlink(),"Missing regular file")
    return json.loads(f.read_bytes())


def adapter(mode):
    """The two client scripts differ only by their declared experimental arm."""
    require(mode in agent.ALL_MODES,"Unknown experiment arm")
    return f'''import os,socket,sys
packet = sys.stdin.buffer.readline({MAX_BYTES+1})
if not packet.endswith(b"\\n") or len(packet) > {MAX_BYTES}:
    raise ValueError("Bad request")
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
    conn.settimeout(50)
    conn.connect(os.environ["{CHANNEL}"])
    conn.sendall(b"{mode}\\n"+packet)
    data=conn.makefile("rb").readline(2048)
    if not data.endswith(b"\\n"):
        raise ValueError("Bad response")
    sys.stdout.buffer.write(data)
'''


def _sources():
    paths = map(Path, (__file__,wire.__file__,agent.__file__,trial.__file__,trial.io.__file__,parallel.__file__))
    return {p.name:digest(p) for p in paths}


def _serve(checkpoint):
    """Load weights before a policy is called. Keep stdout reserved for the protocol."""
    with os.fdopen(os.dup(1),"wb") as out:
        os.dup2(2,1)
        start = time.monotonic()
        print("Loading local model", checkpoint.name, file=sys.stderr, flush=True)
        wire._load_model(checkpoint)
        print("Resident model ready in %.2f s" % (time.monotonic()-start), file=sys.stderr, flush=True)
        out.write(b"READY\n")
        out.flush()
        wire._serve_batch(sys.stdin.buffer,out,checkpoint)


@contextmanager
def model_process(checkpoint, uuid):
    env = {k:v for k,v in os.environ.items() if k in ("PATH","HOME","PYTHONPATH","LANG","LC_ALL","LD_LIBRARY_PATH")}
    env.update(CUDA_VISIBLE_DEVICES=uuid,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    cmd = [sys.executable,"-uB","-m",MODULE,"_serve",str(checkpoint)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env) as proc:
        def recv(timeout):
            require(select.select([proc.stdout],[],[],timeout)[0],"Model did not respond")
            line=proc.stdout.readline(16384)
            require(line.endswith(b"\n"),"Truncated model response")
            return line
        try:
            require(recv(wire.MODEL_STARTUP_S)==b"READY\n","Model not ready")
            def ask(prompt,rgb):
                request=wire._pack(dict(prompt=prompt),dict(rgb=rgb))
                proc.stdin.write(len(request).to_bytes(4,"big")+request)
                proc.stdin.flush()
                return json.loads(recv(35))
            yield ask
            proc.stdin.close()
            require(proc.wait(timeout=40)==0,"Model worker did not exit cleanly")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()


def request_id(mode,packet,prompt,image):
    return dict(mode=mode,packet_sha256=agent.signature(packet),prompt=prompt,
                rgb_sha256=sha256(image.tobytes()).hexdigest())


def record(mode,packet,ask):
    prompt,image=agent.question(packet,mode)
    request=request_id(mode,packet,prompt,image)
    prediction=ask(prompt,image)
    return dict(request=request,prediction=prediction,response=agent.decode(prediction["raw"]))


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            self.connection.settimeout(15)
            mode=self.rfile.readline(32).decode().strip()
            message=self.rfile.readline(MAX_BYTES+1)
            require(message.endswith(b"\n") and len(message)<=MAX_BYTES,"Malformed public packet")
            require(self.server.count<self.server.limit,"Model request budget exceeded")
            log=record(mode,json.loads(message),self.server.ask)
            i=self.server.count
            save(self.server.root/f"reply-{i:04d}.json",log)
            self.server.count+=1
            self.wfile.write((json.dumps(log["response"],allow_nan=False)+"\n").encode())
        except Exception as exc:
            self.server.errors.append(str(exc))
            print("Unscored model service error",repr(exc),flush=True)


@contextmanager
def broker(root, ask, limit, *, parent=None, handler=Handler):
    with TemporaryDirectory(prefix="x6-",dir=parent) as tmp:
        name=str(Path(tmp)/"model.sock")
        require(len(os.fsencode(name))<=100,"Channel path is too long")
        with socketserver.UnixStreamServer(name,handler) as server:
            os.chmod(name,0o600)
            server.ask,server.count,server.limit,server.root,server.errors=ask,0,limit,root,[]
            thread=Thread(target=server.serve_forever,kwargs={"poll_interval":.1},daemon=True)
            thread.start()
            old=os.environ.get(CHANNEL)
            os.environ[CHANNEL]=name
            try:
                yield server
            finally:
                if old is None:
                    os.environ.pop(CHANNEL,None)
                else:
                    os.environ[CHANNEL]=old
                server.shutdown()
                thread.join()
            require(not server.errors,"One or more live requests failed. Retain the unscored evidence")


def plan(seeds,solver,checkpoint,config,comparison="basic"):
    require(comparison in agent.COMPARISONS,"Unknown model comparison")
    modes=agent.COMPARISONS[comparison]
    require(0 < len(seeds) <= 4 and len(set(seeds)) == len(seeds)
            and all(type(s) is int and s>=0 for s in seeds),"Expected one to four unique seeds")
    budget=len(seeds)*len(modes)*len(trial.CONDITIONS)*trial.QUESTIONS
    require(budget<=512,"Too many prompts for a model process")
    return dict(protocol=PROTOCOL,solver=solver,checkpoint=checkpoint,config_sha256=config,seeds=seeds,
                sources=_sources(),model_budget=budget,cells=[["matched","K3",s] for s in seeds],
                comparison=comparison,arms=dict(zip(trial.EXTERNAL,modes,strict=True)),
                adapters={k:sha256(adapter(k).encode()).hexdigest() for k in modes})


def command(args,cell,kit):
    root=args.output
    first,second=agent.COMPARISONS[getattr(args,"comparison","basic")]
    return [sys.executable,"-uB","-m",trial.__name__,"run","--seed",str(cell[2]),
            "--kit-root",str(kit),"--arc-solver",str(args.arc_solver),"--output",str(parallel.folder(root,cell)),
            "--policy",str(root/(first+".py")),"--comparison-policy",str(root/(second+".py"))]


def _cell(root,cell):
    folder=parallel.folder(root,cell)
    manifest=read(folder/"manifest.json")
    config=read(root/"plan.json")
    first,second=agent.COMPARISONS[config["comparison"]]
    expected=trial._manifest([cell[2]],config["solver"],config["adapters"][first],config["adapters"][second])
    require(manifest==expected,"Wrong motion study, solver or client")
    return folder,read(folder/"summary.json")


def inspected(root,cell,_track):
    folder,result=_cell(root,cell)
    rows=result["flights"]
    require(len(rows)==8 and trial.summarize(rows)==result["summary"],"Missing feedback arms")
    return dict(job=cell[1],seed=cell[2],outcome="verified",flights=len(rows))


def inventory(root,config,rows):
    """Re-derive the prompt of every request. Match by content, preserving multiplicity."""
    records=sorted(root.glob("reply-*.json"))
    require(len(records)<=config["model_budget"],"Exceeded registered model budget")
    actual,expected=Counter(),Counter()
    latency=[]
    for i,path in enumerate(records):
        require(path.name==f"reply-{i:04d}.json","Non-contiguous model responses")
        item=read(path)
        pred=item["prediction"]
        require(set(item)=={"request","prediction","response"} and pred["checkpoint"]==config["checkpoint"]
                and pred["config_sha256"]==config["config_sha256"] and pred["dtype"]=="bfloat16"
                and pred["decoding"]=="greedy" and pred["max_tokens"]==56
                and type(pred["inference_s"]) in (float,int) and 0 < pred["inference_s"] < float("inf")
                and item["response"]==agent.decode(pred["raw"]),"Incompatible or altered generation")
        actual[agent.signature([item["request"],item["response"]])]+=1
        latency.append(pred["inference_s"])
    for row in rows:
        mode=config["arms"].get(row["policy"])
        if mode is None:
            continue
        folder=root/row["relative"]
        for i in range(row["questions"]):
            public=read(folder/f"input_{i:02d}.json")
            sent=read(folder/f"answer_{i:02d}.json")
            prompt,image=agent.question(public,mode)
            expected[agent.signature([request_id(mode,public,prompt,image),sent["response"]])]+=1
    require(expected==actual and len(records)>0,"Unmatched model replies or missing public observations")
    return dict(model_calls=len(records),inference_s=sum(latency),
                evidence=agent.signature([digest(f) for f in records]))


def verify(root):
    config=read(root/"plan.json")
    require(config==plan(config["seeds"],config["solver"],config["checkpoint"],config["config_sha256"],config["comparison"]),
            "Motion plan changed")
    for label,sha in config["adapters"].items():
        require(digest(root/(label+".py"))==sha,"Different external policy")
    rows=[]
    for cell in config["cells"]:
        folder,saved=_cell(root,cell)
        checked=trial.verify(folder)
        require(checked==saved and len(saved["flights"])==8,"Trial scores changed")
        rows.extend(dict(r,relative=str((folder/r["folder"]).relative_to(root)),
                         arm=config["arms"].get(r["policy"],r["policy"])) for r in checked["flights"])
    calls=inventory(root,config,rows)
    summary={config["arms"].get(k,k):v for k,v in trial.summarize(rows).items()}
    return dict(protocol=PROTOCOL,comparison=config["comparison"],flights=rows,summary=summary,**calls)


def run(args):
    root=args.output.resolve()
    kit=args.kit_roots=[k.resolve() for k in args.kit_roots]
    args.output=root
    args.per_gpu=1
    args.arc_solver=args.arc_solver.resolve()
    args.model=args.model.resolve()
    require(args.model_gpu>=0 and args.model_gpu not in args.gpu and min(args.gpu)>=0
            and len(set(args.gpu))==len(args.gpu) and len(set(kit))==len(kit)
            and 0 < args.min_disk_gib < float("inf") and not root.exists()
            and all(not (p.is_relative_to(root) or root.is_relative_to(p)) for p in [*kit,args.arc_solver,args.model]),
            "Expected a fresh output, independent GPU, and separate source and Kit directories")
    config=plan(args.seed,trial.io._build(args.arc_solver),args.model.name,digest(args.model/"config.json"),args.comparison)
    if args.dry_run:
        print(json.dumps(config,indent=2))
        return
    ram,_,disk,cards=parallel.resources(root.parent)
    device,free=cards[args.model_gpu]
    require(free>=19500 and ram>=30 and disk>=args.min_disk_gib and set(args.gpu)<=set(cards),
            "Insufficient resources for dedicated inference")
    root.mkdir()
    (root/"matched").mkdir()
    for k in kit:
        k.mkdir(parents=True,exist_ok=True)
    save(root/"plan.json",config)
    for label in config["adapters"]:
        (root/(label+".py")).write_text(adapter(label))
    with model_process(args.model,device) as ask,broker(root,ask,config["model_budget"],parent="/dev/shm"):
        code=parallel.schedule(args,config["cells"],launch_command=command,inspect_result=inspected)
        require(not code,"One or more simulations did not finish")
    result=verify(root)
    save(root/"summary.json",result)
    print(json.dumps(result["summary"],indent=2))


def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if argv[:1]==["_serve"]:
        return _serve(Path(argv[1]))
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=cli.add_subparsers(dest="action",required=True)
    sub.add_parser("verify").add_argument("--input",type=Path,required=True)
    launch=sub.add_parser("run")
    for key in ("model","output","arc-solver"):
        launch.add_argument("--"+key,type=Path,required=True)
    launch.add_argument("--kit-roots",type=Path,nargs="+",required=True)
    for key in ("seed","gpu"):
        launch.add_argument("--"+key,type=int,nargs="+",required=True)
    launch.add_argument("--comparison",choices=agent.COMPARISONS,default="basic")
    launch.add_argument("--model-gpu",type=int,required=True)
    launch.add_argument("--min-disk-gib",type=float,default=8.)
    launch.add_argument("--dry-run",action="store_true")
    args=cli.parse_args(argv)
    if args.action=="run":
        return run(args)
    result=verify(args.input)
    require(result==read(args.input/"summary.json"),"Changed model evaluation summary")
    print(json.dumps(result["summary"],indent=2))


if __name__=="__main__":
    main()
