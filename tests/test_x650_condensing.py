"""No simulator, CasADi or acados. Substitute only the compiler, solver and L1 episode score."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import x650_condensing as tool
from ambench_harness.x650 import arc_native, check_l1, compact_replay as c
from ambench_harness.x650.delivery import ARM


def generated(root,n):
    folder = root/str(n)
    code = folder/"c_generated_code"
    code.mkdir(parents=True)
    opts = dict(qp_solver_cond_N=n,qp_solver_warm_start=1,nlp_solver_type="SQP_RTI",
                qp_solver="PARTIAL_CONDENSING_HPIPM",tf=.64,qp_solver_iter_max=50)
    tool._save(folder/"x650_arc.json",dict(hash=str(n),dims=dict(N=32),solver_options=opts,
               code_gen_options=dict(code_export_directory=str(code)),constraints=dict(lbu=[-3.]*6,ubu=[3.]*6)))
    (code/"acados_solver_x650_arc.c").write_text(f"qp_solver_cond_N_ori = {n};")
    (code/("libacados_ocp_solver_x650_arc"+Path(arc_native._LIB).suffix)).write_bytes(str(n).encode())
    (folder/arc_native._LIB).write_bytes(b"stub")


@pytest.mark.parametrize("values",[[],[32],[8,32],[32,8,8],[32,0],[32,2],[32,8.]])
def test_invalid_grids(values):
    with pytest.raises(ValueError,match="distinct candidates"):
        tool._grid(values)


def test_configuration_and_loaded_dimensions(tmp_path):
    grid = [32,16,8,4]
    for n in grid:
        generated(tmp_path,n)
    tool._libraries(tmp_path,grid)
    for n in grid:
        s = SimpleNamespace(get_from_qp_in=lambda *_: np.eye(192//n))
        assert tool._dimension(s,n)==192//n
        with pytest.raises(ValueError,match="runtime condensed"):
            tool._dimension(s,8 if n==32 else 32)
    path = tmp_path/"8/x650_arc.json"
    doc = json.loads(path.read_bytes())
    doc["solver_options"]["qp_solver_iter_max"] = 100
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match="outside cond_N"):
        tool._libraries(tmp_path,grid)
    doc["solver_options"]["qp_solver_iter_max"] = 50
    path.write_text(json.dumps(doc))
    (tmp_path/"8/c_generated_code/acados_solver_x650_arc.c").write_text("qp_solver_cond_N_ori = 32;")
    with pytest.raises(ValueError,match="Unexpected generated"):
        tool._libraries(tmp_path,grid)


@pytest.fixture
def experiment(tmp_path,monkeypatch):
    root = tmp_path/"solvers"
    for n in [32,8]:
        generated(root,n)
    tool._save(root/"build.json",tool._libraries(root,[32,8]))
    order,created = [],[]
    def load(root,grid):
        group = []
        for n in grid:
            s = SimpleNamespace(n=n,_warm=False,_primal=np.zeros(192))
            s._solver = SimpleNamespace(get_from_qp_in=lambda *args,n=n:np.eye(192//n),
                    get_stats=lambda key:np.array([[0,1],[0,0],[0,3]]) if key=="statistics"
                              else 1 if key=="nlp_iter" else 1.e-6)
            group.append(s)
        created.append(group)
        return group

    class Compact:
        def __init__(self,sink,model,compensation,*,slew_reference,arc_solver):
            self.plant,self.compensation = sink,compensation
            self.controller = SimpleNamespace(samples=[],actuation=[],solver=arc_solver)
            assert slew_reference and not arc_solver._warm

        def step(self,*args,timer):
            ctl = self.controller
            tick = len(ctl.samples)
            n = ctl.solver.n
            order.append(n)
            ctl.solver._warm = True
            cost = 1000*n if tick>=120 else 1000000
            timer.elapsed.update(control=cost,mpc_wrench=cost-300,allocation=200)
            ctl.samples.append((tick,0,cost-800))
            ctl.actuation.append(np.zeros(18))
            self.plant.step(SimpleNamespace(thrust=np.full(4,float(tick)+n*1.e-13),
                            tilt=np.zeros(4)),np.zeros(3),0.)

    def episode(path):
        return dict(job="K1",seed=int(path.name),finger_slew_from="reference",compensation_limit_n=6.,
                    observation_policy="depth_evidence_v2")

    paths = []
    for seed in [1,2]:
        folder = tmp_path/str(seed)
        folder.mkdir()
        data = np.zeros((124,38))
        data[:,3:12] = np.eye(3).ravel()
        data[:,31:34] = ARM
        data[:,0] = seed
        np.savez(folder/"control_inputs.npz",data=data)
        tool._save(folder/"result.json",dict(ticks=4))
        for name,width in [("states",17),("flight",29)]:
            x = np.zeros((4,width))
            x[:,0] = np.arange(4)/120
            if name=="flight":
                x[:,2],x[:,8] = seed,1.
            np.savetxt(folder/f"{name}.csv",x,delimiter=",",header="header")
        paths.append(folder if seed==1 else folder/"control_inputs.npz")
    monkeypatch.setattr(tool,"_load",load)
    monkeypatch.setattr(check_l1,"check_episode",episode)
    monkeypatch.setattr(c,"CompactFlightControl",Compact)
    return root,paths,tmp_path/"out",order,created


def test_multi_input_interleaving_optimized_offline_verify_and_no_overwrite(experiment):
    root,paths,out,order,created = experiment
    assert tool.main(["run","--build",str(root),"--input",*map(str,paths),"--output",str(out),"--repeats","2"])==0
    assert len(created)==4 and len({id(s) for row in created for s in row})==8
    assert order==([32,8,8,32]*62+[8,32,32,8]*62)*2
    report = tool.verify(out)
    assert [r["input"]["seed"] for r in report["episodes"]]==[1,2]
    row = report["episodes"][0]
    assert row["timed_per_setting"]==8 and row["solves_per_setting"]==248
    eight = row["settings"]["8"]
    assert eight["median_paired_saving_us"]==24. and eight["timings_us"]["control"]["p50"]==8.
    assert not eight["bitwise_equal"] and 0<eight["max_abs_delta"]["thrust_n"]<1.e-7
    args = [sys.executable,"-B","-O",tool.__file__,"verify","--input",str(out)]
    subprocess.run(args,check=True)
    with pytest.raises(FileExistsError):
        tool.run(root,paths,out)
    (out/"summary.json").write_text("{}")
    result = subprocess.run(args,capture_output=True,text=True)
    assert result.returncode!=0 and "Summary disagrees" in result.stderr


@pytest.mark.parametrize("fault,reason",[
    ("preheat","difference .* exceeds"),("time","Invalid timing"),("index","Invalid solve"),
    ("solver","Invalid solve"),("qp","Invalid solve"),("block","condensed dimensions"),
    ("delta","difference disagrees"),("nan","Invalid raw"),("digest","changed replay")])
def test_reject_corrupt_or_inconsistent_evidence_even_after_rehash(experiment,fault,reason):
    root,paths,out,_,_ = experiment
    tool.run(root,paths[:1],out,1)
    raw = out/"trace-000.npz"
    with np.load(raw) as data:
        rows = dict(data)
    if fault=="preheat":
        rows["commands"][0,0,1,0] += .01
        rows["delta"] = rows["commands"]-rows["commands"][:,:,:1]
    elif fault=="time":
        rows["ns"][0,122,0,0] = 100.
    elif fault=="block":
        rows["blocks"][0,1] = 6
    elif fault=="delta":
        rows["delta"][0,121,1,2] = 2.
    elif fault=="nan":
        rows["commands"][0,122,1,2] = np.nan
    elif fault=="digest":
        rows["ns"][0,121,0,0] += 1.
    else:
        rows["stats"][0,121,0,tool.STATUS.index(fault)] = -1.
    np.savez(raw,**rows)
    if fault!="digest":
        plan = json.loads((out/"plan.json").read_bytes())
        plan["inputs"][0]["raw_sha256"] = tool._sha(raw)
        (out/"plan.json").write_text(tool._dump(plan))
    with pytest.raises(ValueError,match=reason):
        tool.verify(out)


def test_missing_trace_mismatch_or_replaced_library(experiment):
    root,paths,out,_,_ = experiment
    with pytest.raises(ValueError,match="Duplicate input"):
        tool.run(root,[paths[0],paths[0]],out,1)
    with np.load(paths[1]) as z:
        trace = z["data"]
    trace[120,0] += .5
    np.savez(paths[1],data=trace)
    with pytest.raises(ValueError,match="Mismatched controller trace"):
        tool._input(paths[1])
    (root/"8"/arc_native._LIB).write_bytes(b"other")
    with pytest.raises(ValueError,match="changed since build"):
        tool.run(root,paths,out.parent/"run2",1)
