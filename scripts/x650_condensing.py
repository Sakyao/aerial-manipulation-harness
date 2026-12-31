"""Offline X650 compact ARC replay. Vary only the number of HPIPM condensing stages.

build  --output SOLVERS [--cond-n 32 16 8 4]
run    --build SOLVERS --input EPISODE/control_inputs.npz ... --output REPORT [--repeats 3]
verify --input REPORT
"""
import argparse
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import numpy as np

if not __package__:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src"), str(root/"benchmarks/ambench/source/ambench_learn")]

VERSION = "x650-compact-condensing-v1"
HZ, N, NU, LIMIT = 120, 32, 6, 1.e-7
TIMES = ("control", "mpc_wrench", "solve", "allocation", "time_qp", "time_qp_solver_call", "time_qp_xcond")
STATUS = ("index", "solver", "qp", "qp_iter", "nlp_iter", "max_box_violation")
OUTPUTS = dict(thrust_n=4, tilt_rad=4, arm_rad=3, finger_m=1, raw_force_n=3, raw_torque_nm=3,
               corrected_force_n=3, corrected_torque_nm=3, allocated_force_n=3, allocated_torque_nm=3,
               bias_fz_n=1, bias_moment_nm=2)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sha(path):
    _require(path.is_file() and not path.is_symlink(), f"Expected regular file {path}")
    return sha256(path.read_bytes()).hexdigest()


def _dump(data):
    return json.dumps(data, indent=2, allow_nan=False)+"\n"


def _save(path, data):
    with path.open("x", encoding="utf8") as f:
        f.write(_dump(data))


def _grid(values):
    _require(2 <= len(values) <= 4 and values[0] == N and len(set(values)) == len(values)
             and all(type(n) is int and n in (32,16,8,4) for n in values),
             "Start with 32 and supply distinct candidates from 16, 8, 4")
    return list(values)


@contextmanager
def _configured(folder, n):
    """Keep the production generator and its reuse check. Scope the single override to this call."""
    from ambench_harness.x650 import arc_ocp
    original = arc_ocp.build_ocp

    def problem(path):
        _require(Path(path).resolve() == folder, "Unexpected solver directory")
        value = original(path)
        value.solver_options.qp_solver_cond_N = n
        return value

    with patch.object(arc_ocp, "build_ocp", problem):
        yield arc_ocp


def _normalized(folder, n):
    """Compare every exported option and all C/header sources except paths, derived hash and cond_N."""
    spec = json.loads((folder/"x650_arc.json").read_bytes())
    spec.pop("hash",None)
    code = spec.get("code_gen_options",spec)
    generated = folder/"c_generated_code"
    _require(Path(code.pop("code_export_directory")).resolve() == generated, "Stale generated path")
    code.pop("json_file",None)
    opts = spec["solver_options"]
    _require(opts.pop("qp_solver_cond_N") == n and opts["qp_solver_warm_start"] == 1
             and opts["nlp_solver_type"] == "SQP_RTI" and opts["qp_solver"] == "PARTIAL_CONDENSING_HPIPM"
             and spec["dims"]["N"] == N and opts["tf"] == .64, "Unexpected OCP configuration")
    sources = {}
    for file in generated.rglob("*"):
        if file.suffix not in (".c",".h"):
            continue
        data = file.read_bytes()
        if file.name == "acados_solver_x650_arc.c":
            literal = f"qp_solver_cond_N_ori = {n};".encode()
            _require(data.count(literal) == 1, "Unexpected generated condensing option")
            data = data.replace(literal,b"qp_solver_cond_N_ori = N;")
        sources[file.relative_to(generated).as_posix()] = sha256(data).hexdigest()
    _require("acados_solver_x650_arc.c" in sources, "Missing generated solver")
    return sha256(json.dumps([spec,sources], sort_keys=True, allow_nan=False).encode()).hexdigest()


def _libraries(root, grid):
    from ambench_harness.x650 import arc_native
    lib = "c_generated_code/libacados_ocp_solver_x650_arc"+Path(arc_native._LIB).suffix
    rows = {}
    for n in grid:
        folder = root/str(n)
        rows[str(n)] = dict(config=_sha(folder/"x650_arc.json"), normalized=_normalized(folder,n),
                            solver=_sha(folder/lib), adapter=_sha(folder/arc_native._LIB))
    _check_libraries(rows,grid)
    return dict(version=VERSION, grid=grid, libraries=rows,
                adapter_source=_sha(Path(arc_native.__file__).with_suffix(".c")))


def _check_libraries(rows,grid):
    _require(set(rows)==set(map(str,grid)), "Incomplete solver library list")
    _require(len({r["normalized"] for r in rows.values()}) == 1, "Generated OCPs differ outside cond_N")
    _require(len({r["solver"] for r in rows.values()}) == len(grid), "Duplicate solver libraries")


def _load(root, grid):
    from ambench_harness.x650 import arc_native
    solvers = []
    for n in grid:
        folder = root/str(n)
        with _configured(folder,n):
            s = arc_native.load_native(folder)
        expected = folder/"c_generated_code"/("libacados_ocp_solver_x650_arc"+Path(arc_native._LIB).suffix)
        _require(Path(s._solver.shared_lib._name).resolve() == expected, "Loaded the wrong solver library")
        solvers.append(s)
    _require(len({ct.cast(s._solve,ct.c_void_p).value for s in solvers}) == len(grid),
             "Solver functions were aliased")
    return solvers


def _dimension(solver, n):
    block = solver.get_from_qp_in(0,"pcond_R")
    _require(block.shape == (N*NU//n,)*2 and np.isfinite(block).all(), "Wrong runtime condensed QP block")
    return block.shape[0]


def build(root, grid=(32,8)):
    from ambench_harness.x650 import arc_native
    root, grid = root.resolve(), _grid(grid)
    root.mkdir(parents=True)
    for n in grid:
        folder = root/str(n)
        with _configured(folder,n) as ocp:
            ocp.generate(folder)
        arc_native.build(folder)
    plan = _libraries(root,grid)
    # Probe the actual compiled dimension after a hover solve, independent of JSON or file names.
    params = ocp.build_ocp(root/str(N)).parameter_values
    for n,s in zip(grid,_load(root,grid),strict=True):
        s.reset()
        status,_,_ = s.solve_native(params[10:23],params[10:23],params[0],params[1:10].reshape(3,3),
                                    params[23:],1./HZ)
        _require(status == 0, "Compiled solver failed the hover probe")
        _dimension(s._solver,n)
    _save(root/"build.json",plan)
    return plan


def _input(path):
    from ambench_harness.x650 import check_l1, control_replay
    file = path/"control_inputs.npz" if path.is_dir() else path
    _require(file.name == "control_inputs.npz", "Expected an L1 episode or its control_inputs.npz")
    key = _sha(file)
    meta = check_l1.check_episode(file.parent)
    count = json.loads((file.parent/"result.json").read_bytes())["ticks"]
    with np.load(file, allow_pickle=False) as saved:
        data = saved["data"]
    _require(count > 0 and data.dtype == np.float64 and key == _sha(file), "Invalid or altered controller trace")
    control_replay.validate_trace(file.parent,data,count)
    data.flags.writeable = False
    info = {k:meta[k] for k in ("job","seed","finger_slew_from","compensation_limit_n","observation_policy")}
    return dict(info,source=str(file.resolve()),input_sha256=key,ticks=len(data)),data


def _replay(root, grid, repeats, info, data):
    from ambench_harness.x650 import compact_replay as c
    _require(c.HZ == HZ and c.benchmark.OUTPUTS == OUTPUTS, "Controller output schema changed")
    model, timer = c.X650Model("tilt"), c.StepTiming()
    bounds = json.loads((root/str(N)/"x650_arc.json").read_bytes())["constraints"]
    lo,hi = np.asarray(bounds["lbu"]),np.asarray(bounds["ubu"])
    shape = (repeats,len(data),len(grid))
    times,commands,stats = (np.empty((*shape,k)) for k in (len(TIMES),sum(OUTPUTS.values()),len(STATUS)))
    blocks = np.empty((repeats,len(grid)),int)
    for r in range(repeats):
        paths = [c.CompactFlightControl(c.benchmark._Sink(),model,
                 c.CompactCompensation(c.DT,force_limit=info["compensation_limit_n"]),
                 slew_reference=info["finger_slew_from"]=="reference",arc_solver=s) for s in _load(root,grid)]
        for tick,row in enumerate(data):
            args = c.unpack(row)
            for offset in range(len(grid)):
                k = (r+tick+offset)%len(grid)
                ctl = paths[k]
                timer.reset()
                try:
                    ctl.step(*args,timer=timer)
                    index,status,solve = ctl.controller.samples[-1]
                    native = ctl.controller.solver
                    _require(native._warm and len(ctl.controller.actuation)==tick+1, "Invalid warm start or output count")
                    cmd,arm,finger = ctl.plant.command
                    commands[r,tick,k] = np.concatenate((cmd.thrust,cmd.tilt,arm,[finger],
                                                         ctl.controller.actuation[-1],ctl.compensation.bias))
                    s = native._solver
                    if tick == 0:
                        blocks[r,k] = _dimension(s,grid[k])
                    ns = timer.elapsed
                    times[r,tick,k] = (ns["control"],ns["mpc_wrench"],solve,ns["allocation"],
                                       *(1.e9*s.get_stats(field) for field in TIMES[4:]))
                    q = s.get_stats("statistics")
                    _require(np.isfinite(q).all() and np.all(q[1]==0), "Nonzero QP status")
                    u = native._primal[-N*NU:].reshape(N,NU)
                    stats[r,tick,k] = (index,status,q[1,-1],q[2,-1],s.get_stats("nlp_iter"),
                                       max(0.,(lo-u).max(),(u-hi).max()))
                except Exception as exc:
                    raise RuntimeError(f"run={r}, tick={tick}, cond_N={grid[k]}: {exc}") from exc
    return dict(ns=times, commands=commands, delta=commands-commands[:,:,:1], stats=stats, blocks=blocks)


def _distribution(ns):
    values = ns.ravel()/1000.
    return dict(mean=round(float(values.mean()),6),p50=round(float(np.median(values)),6),
                p95=round(float(np.percentile(values,95)),6),p99=round(float(np.percentile(values,99)),6),
                maximum=float(values.max()), over_120hz=int((ns>1.e9/HZ).sum()))


def _summary(grid,repeats,ticks,*,ns,commands,delta,stats,blocks):
    shape = (repeats,ticks,len(grid))
    _require(type(repeats) is int and repeats>0 and type(ticks) is int and ticks>HZ, "Invalid run size")
    for array,width in ((ns,len(TIMES)),(commands,sum(OUTPUTS.values())),(delta,sum(OUTPUTS.values())),(stats,len(STATUS))):
        _require(array.dtype==np.float64 and array.shape==(*shape,width) and np.isfinite(array).all(),
                 "Invalid raw replay data")
    _require(blocks.shape==(repeats,len(grid)) and np.all(blocks==N*NU//np.array(grid)),
             "Unexpected condensed dimensions")
    _require(np.array_equal(delta,commands-commands[:,:,:1]), "Reported command difference disagrees")
    maximum = np.max(np.abs(delta))
    _require(maximum<=LIMIT, f"Maximum output difference {maximum} exceeds {LIMIT}")
    idx,status,qp,iters,nlp,box = np.moveaxis(stats,-1,0)
    _require(np.all(idx==np.arange(ticks)[:,None]) and not status.any() and not qp.any() and np.all(nlp==1)
             and np.all((iters>=0)&(iters==np.floor(iters))) and np.all(box>=0), "Invalid solve or QP status")
    total,wrench,solve,alloc = np.moveaxis(ns[...,:4],-1,0)
    _require(np.all(ns>=0) and np.all(solve>0) and np.all(alloc>0) and np.all(wrench>=solve)
             and np.all(total>=wrench+alloc), "Invalid timing")
    report = {}
    for k,n in enumerate(grid):
        t = ns[:,HZ:,k]
        peak = np.abs(delta[:,:,k]).max(axis=(0,1))
        groups = np.split(peak,np.cumsum(list(OUTPUTS.values()))[:-1])
        saved = total[:,HZ:,0]-total[:,HZ:,k]
        report[str(n)] = dict(timings_us={name:_distribution(t[...,i]) for i,name in enumerate(TIMES)},
            runs_control_us=[_distribution(r[:,0]) for r in t], median_paired_saving_us=float(np.median(saved)/1000.),
            max_abs_delta={name:float(x.max()) for name,x in zip(OUTPUTS,groups,strict=True)},
            bitwise_equal=np.array_equal(commands[:,:,k].view(np.uint64),commands[:,:,0].view(np.uint64)),
            max_box_violation=float(box[:,:,k].max()),max_qp_iterations=int(iters[:,:,k].max()),failures=0)
    return dict(timed_per_setting=(ticks-HZ)*repeats,solves_per_setting=ticks*repeats,settings=report)


def _protocol():
    return dict(version=VERSION,path="compact",hz=HZ,warmup=HZ,steps=N,dt=.02,limit=LIMIT,
                timing_ns=list(TIMES), outputs=OUTPUTS,status=list(STATUS),order="(repeat+tick+offset)%count")


def _review(out):
    plan = json.loads((out/"plan.json").read_bytes())
    _require(plan["protocol"]==_protocol() and plan["build"]["version"]==VERSION and plan["inputs"],
             "Invalid replay protocol")
    grid = _grid(plan["build"]["grid"])
    _check_libraries(plan["build"]["libraries"],grid)
    seen,results = set(),[]
    for i,info in enumerate(plan["inputs"]):
        raw = out/f"trace-{i:03d}.npz"
        key = info["input_sha256"]
        _require(key not in seen and _sha(raw)==info["raw_sha256"], "Repeated input or changed replay file")
        seen.add(key)
        with np.load(raw,allow_pickle=False) as record:
            row = _summary(grid,plan["repeats"],info["ticks"],**record)
        results.append(dict(input=info,**row))
    return dict(plan_sha256=_sha(out/"plan.json"),episodes=results)


def verify(out):
    result = _review(out)
    _require((out/"summary.json").read_text(encoding="utf8")==_dump(result), "Summary disagrees with raw data")
    return result


def run(root,inputs,out,repeats=3):
    root = root.resolve()
    _require(type(repeats) is int and repeats>0 and inputs, "Specify inputs and positive repetitions")
    build_info = json.loads((root/"build.json").read_bytes())
    grid = _grid(build_info["grid"])
    _require(_libraries(root,grid)==build_info,"Solver files changed since build")
    plan = dict(protocol=_protocol(),build=build_info,repeats=repeats,inputs=[],platform=platform.platform(),
                python=platform.python_version(),numpy=np.__version__,script_sha256=_sha(Path(__file__)),
                threads={k:os.getenv(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS")})
    out.mkdir(parents=True)
    for i,path in enumerate(inputs):
        info,data = _input(path)
        _require(all(x["input_sha256"]!=info["input_sha256"] for x in plan["inputs"]), "Duplicate input")
        print("Replay",info["source"],flush=True)
        raw = out/f"trace-{i:03d}.npz"
        try:
            np.savez(raw,**_replay(root,grid,repeats,info,data))
        except Exception as exc:
            _save(out/"failure.json",dict(input=info,error=str(exc)))
            raise
        plan["inputs"].append(dict(info,raw_sha256=_sha(raw)))
    _save(out/"plan.json",plan)
    _save(out/"summary.json",_review(out))
    return verify(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode",required=True)
    compile_cmd = sub.add_parser("build")
    compile_cmd.add_argument("--output",type=Path,required=True)
    compile_cmd.add_argument("--cond-n",type=int,nargs="+",default=[32,8])
    replay = sub.add_parser("run")
    replay.add_argument("--build",type=Path,required=True)
    replay.add_argument("--input",type=Path,nargs="+",required=True,action="extend")
    replay.add_argument("--output",type=Path,required=True)
    replay.add_argument("--repeats",type=int,default=3)
    sub.add_parser("verify").add_argument("--input",type=Path,required=True)
    args = parser.parse_args(argv)
    try:
        if args.mode=="build":
            print(_dump(build(args.output,args.cond_n)))
            return 0
        report = run(args.build,args.input,args.output,args.repeats) if args.mode=="run" else verify(args.input)
        for row in report["episodes"]:
            print(row["input"]["source"],"control P50 (us)",
                  {n:d["timings_us"]["control"]["p50"] for n,d in row["settings"].items()})
        return 0
    except (ValueError,OSError,RuntimeError,TypeError,KeyError,IndexError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    sys.exit(main())
