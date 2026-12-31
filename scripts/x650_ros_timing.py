"""I1 direct vs synchronous local ROS 2, same native fast ARC and 42-second visual plan."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT/"integrations/arc_x650"
PROBE = ROOT/"scripts/x650_ros_probe.py"
if not __package__:
    sys.path[:0] = [str(ROOT/"src"),str(ROOT/"benchmarks/ambench/source/ambench_learn")]
from ambench_harness.x650 import arc_native, check_l1, l1, feedback_observation, ros_i1
from ambench_harness.x650.delivery import TICKS, HZ, SECONDS
from ambench_harness.x650.fast_replay import _stats
from ambench_harness.x650.timing import StepTiming

VERSION = "x650-i1-ros-fast-arc-v1"
READY = "X650 tilt simulation, position_cmd, UDP 46500/46501"
ARMED = "X650 I1 probe imports ready"
# Source only the designated ROS environment. Positional parameters avoid interpolating shell code.
SHELL = """set -e
setup_file="$1"
source_ros_environment() { source "$setup_file"; }
source_ros_environment >&2
export ROS_DOMAIN_ID="$2" ROS_LOCALHOST_ONLY=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export PYTHONPATH="$3:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 ROS_LOG_DIR="$4"
unset ROS_DISCOVERY_SERVER ROS_STATIC_PEERS
shift 4
exec "$@"
"""
PROBE_MAIN = ("import sys,runpy,rclpy; from arcmsgs.msg import PositionCommand; "
              f"print({ARMED!r},flush=True); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")


def _check(ok,why):
    if not ok:
        raise ValueError(why)


def _sha(file):
    _check(file.is_file() and not file.is_symlink(),f"Missing or linked evidence: {file}")
    return sha256(file.read_bytes()).hexdigest()


def _save(file,value):
    with file.open("x",encoding="utf8") as stream:
        json.dump(value,stream,allow_nan=False,indent=2)


def _read(file):
    return json.loads(file.read_bytes())


def _schedule(seeds,domain):
    _check(seeds and len(set(seeds))==len(seeds) and all(type(s) is int and s in (101,104) for s in seeds),
           "Expected I1 seeds 101 and/or 104")
    _check(type(domain) is int and 1<=domain<=102-len(seeds),"Choose consecutive private ROS domains in 1..101")
    return [dict(seed=s,mode=mode,domain=domain+i if mode=="ros" else None) for i,s in enumerate(seeds)
            for mode in (("direct","ros") if s==101 else ("ros","direct"))]


def _runtime(build):
    spec = _read(build/"x650_arc.json")
    opts = spec["solver_options"]
    _check(opts["qp_solver"]=="PARTIAL_CONDENSING_HPIPM" and opts["qp_solver_cond_N"]==32
           and opts["qp_solver_warm_start"]==1 and opts["nlp_solver_type"]=="SQP_RTI"
           and spec["dims"]["N"]==32 and opts["tf"]==.64,"Expected the original 32-stage ARC solver")
    files = ["x650_arc.json",arc_native._LIB,"c_generated_code/libacados_ocp_solver_x650_arc"+Path(arc_native._LIB).suffix]
    src = Path(l1.__file__).parent
    sources = [Path(__file__),PROBE,BRIDGE/"arc_x650/bridge.py",BRIDGE/"arc_x650/endpoint.py",
               *(src/f"{name}.py" for name in ("l1","flight","delivery","ros_i1","arc_native","fast_control","timing"))]
    return dict(solver={f:_sha(build/f) for f in files},sources={p.name:_sha(p) for p in sources})


def _commands(plan,row):
    ros = row["mode"]=="ros"
    parent = Path(plan["output"])/f"I1-{row['seed']}"
    out = parent/row["mode"]
    sim = [plan["python"],"-m","ambench_harness.x650.l1","--job","I1","--seed",str(row["seed"]),
           "--output",str(out),"--device","cpu","--kit-root",plan["kit_root"],"--observation-policy","feedback",
           "--arc-solver",plan["arc_solver"],"--arc-native","--fast-control","--no-active-view",
           "--slew-reference","--compensation-limit-n","6","--timing"]
    if not ros:
        return {"direct":sim}
    prefix = ["/bin/bash","--noprofile","--norc","-c",SHELL,"ros",plan["ros_env"],str(row["domain"]),
              plan["bridge"],str(parent/"ros-logs"),plan["ros_python"],"-u"]
    return dict(bridge=prefix+["-m","arc_x650.bridge","--ros-args","-r","__ns:=/x650","-p","variant:=tilt",
                 "-p","input_mode:=arc","-p","require_synced_joints:=true","-p","publish_clock:=true"],
                probe=prefix+["-c",PROBE_MAIN,plan["probe"],"--timeout",str(plan["timeout"]),"--arc","--i1-plan",
                              str(out/"ros_plan.csv")],ros=sim+["--ros"])


def _environment(role,plan):
    if role in ("bridge","probe"):
        # No inherited venv, Kit PYTHONPATH or loader paths in the system ROS interpreter.
        env = {k:os.environ[k] for k in ("HOME","USER","LANG","LC_ALL","LOGNAME","TMPDIR") if k in os.environ}
        return dict(env,PATH="/usr/local/bin:/usr/bin:/bin")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT/"src"),plan["bridge"],env.get("PYTHONPATH","")])
    return env


def _stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def _ports():
    # A domain separates ROS topics only. Both UDP ports must be unused as well.
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as a,socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as b:
        a.bind(("127.0.0.1",46500))
        b.bind(("127.0.0.1",46501))


def _wait(children,until,ready=None):
    while True:
        for name,child in children.items():
            rc = child.poll()
            if rc is not None and (name=="bridge" or rc!=0 or ready is not None):
                raise RuntimeError(f"{name} exited early or failed ({rc})")
        if ready is not None:
            if ready[1] in ready[0].read_text(errors="replace"):
                return
        elif all(p.poll()==0 for name,p in children.items() if name!="bridge"):
            return
        elif "ros" in children and children["ros"].poll()==0 and children["probe"].poll() is None:
            # The final state was sent before saving the result. Allow ROS to drain callbacks.
            until = min(until,time.monotonic()+10.)
        if time.monotonic()>=until:
            raise TimeoutError("Timed out waiting for startup or completion")
        time.sleep(.1)


def _dispatch(plan,row):
    folder = Path(plan["output"])/f"I1-{row['seed']}"
    folder.mkdir(exist_ok=True)
    commands = _commands(plan,row)
    receipt = dict(row=row,commands=commands,error=None)
    children = {}
    try:
        if row["mode"]=="ros":
            _ports()
        until = time.monotonic()+plan["timeout"]
        for role,cmd in commands.items():
            file = folder/(role+".log")
            with file.open("xb") as log:
                children[role] = subprocess.Popen(cmd,env=_environment(role,plan),stdin=subprocess.DEVNULL,
                                                   stdout=log,stderr=subprocess.STDOUT)
            if role in ("bridge","probe"):
                _wait(children,min(until,time.monotonic()+45.),(file,READY if role=="bridge" else ARMED))
        _wait(children,until)
    except (OSError,RuntimeError) as exc:
        receipt["error"] = str(exc)
    finally:
        for child in reversed(list(children.values())):
            _stop(child)
        receipt["processes"] = {role:dict(pid=p.pid,returncode=p.returncode) for role,p in children.items()}
        _save(folder/(row["mode"]+".process.json"),receipt)


def _references(inputs):
    # Reorder the exact 38-column controller input into the reference wire format.
    return np.column_stack((np.arange(TICKS)/HZ,inputs[HZ:,27:30],inputs[HZ:,35:38],inputs[HZ:,30:35]))


def _transport(folder,refs):
    plan = check_l1._csv(folder/"ros_plan.csv",ros_i1.HEADER,TICKS)
    got = check_l1._csv(folder/"ros_received.csv",ros_i1.HEADER+",seq,stamp",TICKS)
    seq,stamp = got[:,12:].T
    _check(np.all(seq>=0) and np.all(seq==np.floor(seq)) and np.all(np.diff(seq)>0),"Invalid ROS sequence")
    check_l1._timeline("sent vs received",got[:,:12],plan,1.e-9)
    check_l1._timeline("applied ROS command",got[:,:12],refs,0.)
    check_l1._timeline("received timestamp",stamp,np.arange(TICKS)/HZ,1.e-8)
    _check(READY in (folder.parent/"bridge.log").read_text(errors="replace"),"Missing bridge startup evidence")
    lines = (folder.parent/"probe.log").read_text(errors="replace").splitlines()
    entries = [json.loads(line) for line in lines if line.startswith("{") and '"unique_ticks"' in line]
    _check(ARMED in lines and len(entries)==1,"Missing or ambiguous ROS probe")
    probe = entries[0]
    _check(probe["unique_ticks"]==TICKS and probe["monotone"] is True and probe["last_t"]==SECONDS
           and type(probe["sent"]) is int and probe["sent"]>=TICKS and seq[-1]<probe["sent"]
           and probe["odometry"]==probe["sent"]+1 and probe["joints"]>0,"Invalid probe coverage")
    for key,ref,tol in (("arm",plan[-1,8:11],.015),("fingers",np.repeat(plan[-1,11],2),.002)):
        actual = np.asarray(probe[key],float)
        _check(actual.shape==ref.shape and np.max(np.abs(actual-ref))<tol,"Invalid terminal joints")
    pos = np.asarray(probe["last_position"],float)
    _check(pos.shape==(3,) and np.linalg.norm(pos-plan[-1,1:4])<.03 and
           abs(probe["error_mm"]-1000*np.linalg.norm(pos-plan[-1,1:4]))<1.e-7,"Invalid terminal position")
    return dict(probe=probe,received_ticks=len(got),resends=probe["sent"]-TICKS,last_seq=int(seq[-1]),
                max_stamp_error_s=float(np.abs(stamp-refs[:,0]).max()),
                max_plan_error=float(np.max(np.abs(plan-got[:,:12]))))


def _timing(folder,raw,ros):
    header = ",".join(k+"_ns" for k in StepTiming.fields)
    a = check_l1._csv(folder/"timing.csv",header,TICKS)
    _check(np.all((a>=0)&(a<2**53)&(a==np.floor(a))),"Invalid step times")
    axis,mpc,alloc,control,physics,wait,total = a.astype(np.int64).T
    solve = check_l1._csv(folder/"nmpc.csv","tick,status,solve_ns",HZ+TICKS)[HZ:,2]
    _check(np.all((axis==0)&(mpc>=solve)&(solve>0)&(alloc>0)&(physics>0)&(control>=mpc+alloc)
                  &(total>=control+physics+wait)&((wait>0) if ros else (wait==0))),"Invalid timing nesting")
    wall = float(total.sum()/1e9)
    stats = {}
    for name,column in zip(StepTiming.fields,a.T):
        ms = column/1.e6
        stats[name] = dict(zip(("p50","p95","p99"),np.percentile(ms,[50,95,99]).tolist()),
                           mean=float(ms.mean()),over_period=int(np.sum(ms>1000/HZ)))
    check_l1._match("timing",raw["timing"],dict(ticks=TICKS,period_ms=1000/HZ,ros=ros,video=False,
                    ms=stats,wall_s=wall,real_time_factor=SECONDS/wall))
    return dict(solve=solve,mpc_wrench=mpc,allocation=alloc,control=control,plant_step=physics,
                ros_exchange=wait,tick=total,other=total-control-physics-wait)


def _table(folder,name,cols,rows=TICKS):
    data = np.loadtxt(folder/name,delimiter=",",skiprows=1,ndmin=2)
    _check(data.shape==(rows,cols) and np.isfinite(data).all(),f"Malformed {name}")
    return data


def _arm(root,plan,row,pids):
    mode = row["mode"]
    ros = mode=="ros"
    folder = root/f"I1-{row['seed']}"/mode
    receipt = folder.with_suffix(".process.json")
    run = _read(receipt)
    commands = _commands(plan,row)
    _check(run["error"] is None and run["commands"]==commands and run["row"]==row
           and set(run["processes"])==set(commands),f"Invalid process record: {run['error']}")
    hashes = {receipt.name:_sha(receipt)}
    for name,entry in run["processes"].items():
        pid = entry["pid"]
        _check(type(pid) is int and pid>0 and pid not in pids and entry["returncode"] in
               ((0,-signal.SIGTERM) if name=="bridge" else (0,)),f"Failed or reused process {name}")
        pids.add(pid)
        hashes[name+".log"] = _sha(folder.parent/(name+".log"))
    info = check_l1.check_episode(folder)
    raw = _read(folder/"result.json")
    check_l1._match("profile",info,dict(job="I1",seed=row["seed"],observation_policy=feedback_observation.POLICY,
        fast_control=True,controller="arc_nmpc",solver_interface="native",settle_checked=True,carry_offset_m=0.,
        viewpoint_mode="single",compensation_limit_n=6.,finger_slew_from="reference"))
    check_l1._match("runtime",raw,dict(device="cpu",ticks=TICKS,observation_count=1,
           nmpc=dict(solver="acados",interface="native",algorithm="SQP_RTI",qp="PARTIAL_CONDENSING_HPIPM",
                     horizon_steps=32,horizon_s=.64,solves=HZ+TICKS,failures=0)))
    _check((info.get("ros_reference_ticks")==TICKS if ros else "ros_reference_ticks" not in info)
           and not (folder/"overview.mp4").exists() and not (folder/"video_ticks.csv").exists()
           and raw.get("video_frames",0)==0, "Wrong transport mode or video")
    case = _read(folder/"case.json")
    scene = _read(folder/(case["scene"]+".json"))
    _check(_sha(folder/(case["scene"]+".usda"))==scene["layer_sha256"],"Wrong scene layer")
    with np.load(folder/"control_inputs.npz",allow_pickle=False) as trace:
        data = trace["data"]
    _check(data.shape==(HZ+TICKS,38) and data.dtype==np.float64 and np.isfinite(data).all(),"Invalid input stream")
    refs = _references(data)
    transport = _transport(folder,refs) if ros else None
    times = _timing(folder,raw,ros)
    hashes.update({p.name:_sha(p) for p in sorted(folder.iterdir()) if p.suffix in (".npz",".json",".csv",".usda")})
    metrics = dict(**row,success=info["success"],outcome=info["outcome"],stages=info["stages"],
                   audit_passed=info["audit_passed"],nmpc=info["nmpc"],transport=transport,
                   timings={k:_stats(v) for k,v in times.items()},sha256=hashes)
    return dict(metrics=metrics,case=case,scene=scene,times=times,refs=refs,data=data,
                states=_table(folder,"states.csv",17),flight=_table(folder,"flight.csv",29),
                allocation=_table(folder,"allocation.csv",18,HZ+TICKS))


def _peak(a,b):
    return float(np.abs(a-b).max())


def _position(a,b):
    return float(1000*np.max(np.linalg.norm(a-b,axis=1)))


def _angle(a,b):
    a = a/np.linalg.norm(a,axis=1,keepdims=True)
    b = b/np.linalg.norm(b,axis=1,keepdims=True)
    chord = np.minimum(np.linalg.norm(a-b,axis=1),np.linalg.norm(a+b,axis=1))
    return float(np.degrees(4*np.arcsin(chord.max()/2)))


def _pair(a,b):
    _check(a["case"]==b["case"] and a["scene"]==b["scene"],"Mismatched initial configuration")
    x,y = a["metrics"],b["metrics"]
    matches = {k:x["sha256"][k]==y["sha256"][k] for k in
               ("settle.json","grasp.json","flight.csv","states.csv","allocation.csv")}
    equal = np.array_equal(a["data"].view(np.uint64),b["data"].view(np.uint64))
    refs = _peak(a["refs"],b["refs"])
    alloc = _peak(a["allocation"],b["allocation"])
    thrust = _peak(a["flight"][:,22:26],b["flight"][:,22:26])
    if equal:
        _check(max(alloc,thrust)<=1.e-7,"Different control on identical inputs")
    f,g = (r["allocation"].reshape(-1,3,6) for r in (a,b))
    return dict(seed=x["seed"],same_file=matches,same_control_inputs=equal,
            same_verdict=all(x[k]==y[k] for k in ("success","outcome","stages","audit_passed")),
            same_references=refs==0.,max_rotor_thrust_delta_n=thrust,
            max_force_n=_peak(f[:,:,:3],g[:,:,:3]),max_torque_nm=_peak(f[:,:,3:],g[:,:,3:]),
            max_ref_mm=_position(a["refs"][:,1:4],b["refs"][:,1:4]),
            max_ref_v_mps=_peak(a["refs"][:,4:7],b["refs"][:,4:7]),
            max_ref_yaw_arm_rad=_peak(a["refs"][:,7:11],b["refs"][:,7:11]),
            max_ref_finger_m=_peak(a["refs"][:,11],b["refs"][:,11]),
            max_base_deg=_angle(a["flight"][:,5:9],b["flight"][:,5:9]),
            max_object_deg=_angle(a["states"][:,4:8],b["states"][:,4:8]),
            max_base_mm=_position(a["flight"][:,2:5],b["flight"][:,2:5]),
            max_object_mm=_position(a["states"][:,1:4],b["states"][:,1:4]),
            max_tcp_mm=_position(a["states"][:,8:11],b["states"][:,8:11]),
            max_finger_m=_peak(a["states"][:,15:],b["states"][:,15:]),
            mean_tick_change_ms=float((b["times"]["tick"].mean()-a["times"]["tick"].mean())/1e6))


def audit(root):
    plan = _read(root/"plan.json")
    _check(plan["protocol"]==VERSION and plan["schedule"]==_schedule(plan["seeds"],plan["domain_id"]),
           "Invalid schedule or protocol")
    grouped,pids = {},set()
    for row in plan["schedule"]:
        grouped[row["seed"],row["mode"]] = _arm(root,plan,row,pids)
    pairs = [_pair(grouped[s,"direct"],grouped[s,"ros"]) for s in plan["seeds"]]
    modes = {}
    for mode in ("direct","ros"):
        trials = [grouped[s,mode] for s in plan["seeds"]]
        modes[mode] = dict(successes=sum(x["metrics"]["success"] for x in trials),episodes=len(trials),
              timings={k:_stats(np.concatenate([x["times"][k] for x in trials])) for k in trials[0]["times"]})
    return dict(protocol=VERSION,plan_sha256=_sha(root/"plan.json"),episodes=[x["metrics"] for x in grouped.values()],
                pairs=pairs,modes=modes)


def run(args):
    root = args.output.resolve()
    env = args.ros_env.resolve(strict=True)
    build = args.arc_solver.resolve(strict=True)
    plan = dict(protocol=VERSION,seeds=args.seed,domain_id=args.domain_id,schedule=_schedule(args.seed,args.domain_id),
        output=str(root),arc_solver=str(build),kit_root=str(args.kit_root.resolve()),runtime=_runtime(build),
        ros_python=str(args.ros_python.resolve(strict=True)),ros_env=str(env),ros_env_sha256=_sha(env),
        python=sys.executable,bridge=str(BRIDGE),probe=str(PROBE),timeout=args.timeout)
    _check(0<args.timeout<1e6,"Invalid timeout")
    _ports()  # Reject an occupied loopback before the first flight and re-check per ROS launch.
    root.mkdir(parents=True)
    _save(root/"plan.json",plan)
    for row in plan["schedule"]:
        print(f"I1-{row['seed']} {row['mode']}",flush=True)
        _check(_runtime(build)==plan["runtime"] and _sha(env)==plan["ros_env_sha256"],"Changed sources or solver")
        _dispatch(plan,row)
    report = audit(root)
    _save(root/"comparison.json",report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    batch = sub.add_parser("run")
    batch.add_argument("--seed",type=int,nargs="+",default=[101,104])
    batch.add_argument("--domain-id",type=int,default=93)
    batch.add_argument("--timeout",type=float,default=1800.)
    batch.add_argument("--ros-python",type=Path,default=Path("/usr/bin/python3"))
    for flag in ("ros-env","arc-solver","kit-root","output"):
        batch.add_argument("--"+flag,type=Path,required=True)
    sub.add_parser("verify").add_argument("--input",type=Path,required=True)
    args = parser.parse_args(argv)
    try:
        if args.mode=="run":
            report = run(args)
        else:
            report = audit(args.input)
            _check(report==_read(args.input/"comparison.json"),"Audit differs from comparison.json")
    except (ValueError,OSError,RuntimeError,TypeError,KeyError,IndexError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(pairs=report["pairs"],modes=report["modes"]),indent=2,allow_nan=False))
    return 0


if __name__=="__main__":
    def interrupt(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    sys.exit(main())
