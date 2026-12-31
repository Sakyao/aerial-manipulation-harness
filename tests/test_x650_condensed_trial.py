"""Exercise deployment, solver attachment, evidence and timing separation without invoking Isaac Lab."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.x650 import condensed_trial as live
from test_x650_compact_trial import Solver,inputs,record

base = live.base


def runtime():
    rows = {str(n):dict(normalized="same",solver=f"solver-{n}") for n in live.GRID}
    return dict(build=dict(version=live.study.VERSION,grid=list(live.GRID),libraries=rows))


def plan(root):
    return dict(build=str(root),runtime=runtime(),protocol=live.PROTOCOL,jobs=["K1"],seeds=[601],
                schedule=live._schedule(["K1"],[601]),kit_root="kit",run_id="run")


def test_preflight_and_frozen_command(tmp_path,monkeypatch):
    data = plan(tmp_path)
    live._save(tmp_path/"plan.json",data)
    monkeypatch.setattr(live,"_runtime",lambda _:runtime())
    called = []
    monkeypatch.setattr(base.l1,"main",lambda:called.append(sys.argv.copy()))
    for i,n in enumerate(live.GRID):
        live._child(tmp_path,i)
        argv = called[i]
        assert argv[argv.index("--arc-solver")+1]==str(tmp_path/str(n))
        assert argv[argv.index("--observation-policy")+1]=="feedback" and "--fast-control" not in argv
        assert {"--timing","--active-view","--arc-native","--slew-reference"} <= set(argv)
        assert argv[argv.index("--compensation-limit-n")+1]=="6"
    assert [r["cond_N"] for r in live._schedule(["K1","I1"],[1,2])]==[32,8,8,32,8,32,32,8]
    monkeypatch.setattr(live,"_runtime",lambda _:dict())
    with pytest.raises(ValueError,match="Changed code"):
        live._child(tmp_path,0)


@pytest.mark.parametrize("cond,dim,ok",[(32,6,True),(8,24,True),(8,6,False)])
def test_runtime_probe_on_physical_controller_no_kit(tmp_path,monkeypatch,cond,dim,ok):
    before = base.l1.run,base.l1.make_control,live.arc_nmpc.open_solver
    machine = Solver()
    machine._solver = SimpleNamespace(get_from_qp_in=lambda stage,name:np.eye(dim))
    machine._warm = True
    monkeypatch.setattr(live.study,"_load",lambda root,grid:[machine])
    monkeypatch.setattr(live.study,"_libraries",lambda root,grid:runtime()["build"])
    def episode(plant,model,case,home,out,video,control,*args):
        assert control.controller.solver is machine
        for _ in range(base.HZ):
            control.step(*base.unpack(inputs()))
        return dict(ticks=0)
    monkeypatch.setattr(base.l1,"_episode",episode)
    identity = dict(backend="compact",cond_N=cond)
    with live._installed(plan(tmp_path),identity):
        loader = live.arc_nmpc.open_solver
        with pytest.raises(ValueError,match="Wrong"):
            loader(tmp_path/"other",native=True)
        solver = loader(tmp_path/str(cond),native=True)
        with pytest.raises(ValueError,match="repeated"):
            loader(tmp_path/str(cond),native=True)
        args = (base.compact_replay.benchmark._Sink(),base.l1.X650Model("tilt"),
                dict(job="K1"),None,tmp_path,False)
        if ok:
            result = base.l1.run(*args,timing=True,arc_solver=solver)
            assert result["condensing"]["pcond_R"]==dim and result["trial"]["cond_N"]==cond
            assert result["trial"]["control_class"]=="CompactFlightControl"
            assert base._array(tmp_path/"trial_outputs.npz",base.HZ,33).shape==(base.HZ,33)
        else:
            with pytest.raises(ValueError,match="condensed QP"):
                base.l1.run(*args,timing=True,arc_solver=solver)
    assert (base.l1.run,base.l1.make_control,live.arc_nmpc.open_solver)==before


def estimate(data,build,n):
    cmd = np.zeros((len(data),33))
    cmd[:,0] = data[:,0]+(1.e-12 if n==8 else 0.)
    return cmd


def arms():
    pair = {n:record() for n in live.GRID}
    for n,item in pair.items():
        item["outputs"] = estimate(item["inputs"],None,n)
    return pair


def test_distinct_flight_inputs_require_full_dual_replay(tmp_path,monkeypatch):
    pair = arms()
    pair[8] = record(0)
    pair[8]["inputs"][2,0] += .1
    pair[8]["outputs"] = estimate(pair[8]["inputs"],None,8)
    pair[8]["metrics"]["success"] = True
    calls = []
    def run(data,build,n):
        calls.append((len(data),n))
        return estimate(data,build,n)
    monkeypatch.setattr(live,"_replay",run)
    actual = live._pair(tmp_path,pair,"solver")
    assert actual["matched_prefix_steps"]==2 and not actual["same_physical_verdict"]
    assert not actual["motion_timing_pair"] and not actual["both_full_motion"]
    assert calls==[(122,32),(122,8),(120,32),(120,8)] and len(actual["proofs"])==2
    assert live._pair(tmp_path,pair)==actual and len(calls)==4
    (tmp_path/"cond32-on-8.npz").unlink()
    with pytest.raises(FileNotFoundError):
        live._pair(tmp_path,pair)


def test_strict_own_reproduction_and_existing_cross_error_threshold(tmp_path,monkeypatch):
    pair = arms()
    monkeypatch.setattr(live,"_replay",estimate)
    result = live._pair(tmp_path,pair,"solver")
    assert result["motion_timing_pair"] and not result["proofs"][0]["bitwise_equal"]
    assert result["proofs"][0]["max_abs_delta"]["thrust_n"]==1.e-12
    pair[8]["outputs"][0,0] = 0.
    with pytest.raises(ValueError,match="cannot reproduce"):
        live._pair(tmp_path,pair)
    pair[8]["outputs"][0,0] = 1.e-5
    np.savez(tmp_path/"cond8-on-32.npz",data=pair[8]["outputs"])
    with pytest.raises(ValueError,match="Cross-solver"):
        live._pair(tmp_path,pair)
    pair[8]["case"]["seed"] = 602
    with pytest.raises(ValueError,match="nominal"):
        live._pair(tmp_path,pair)


def test_dispatch_pid_binding_and_relocated_audit(tmp_path,monkeypatch):
    root = tmp_path/"run"
    monkeypatch.setattr(live,"_runtime",lambda _:runtime())
    monkeypatch.setattr(live,"_replay",estimate)
    def arm(folder,row,identity):
        result = arms()[row["cond_N"]]
        result["case"]["scene"] = "scene"
        result["scene"]["layer_sha256"] = live.study._sha(folder/"scene.usda")
        return result
    monkeypatch.setattr(base,"_audit_arm",arm)
    class Child:
        def __init__(self,cmd,**kwargs):
            assert cmd[1:4]==["-m",live.MODULE,"_child"]
            index = int(cmd[-1])
            self.pid = 1000+index
            dispatch = live._read(root/"plan.json")
            item = dispatch["schedule"][index]
            n = item["cond_N"]
            folder = live._folder(root,item)
            folder.mkdir()
            (folder/"scene.usda").write_bytes(b"scene")
            identity = dict(**item,index=index,pid=self.pid,run_id=dispatch["run_id"],protocol=live.PROTOCOL)
            live._save(folder/"result.json",dict(trial=dict(identity,**base._label("compact")),
                condensing=live._binding(dispatch,n,192//n)))

        def __enter__(self):
            return self

        def __exit__(self,*args):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(live.subprocess,"Popen",Child)
    args = SimpleNamespace(output=root,kit_root=tmp_path/"cache",build=tmp_path/"solver",seed=[601,602],jobs=["K1"])
    summary = live.run(args)
    assert summary["complete"] and summary["independent_flights"]==4 and summary["verified_pairs"]==2
    assert summary["matched_inputs"]["all"]["8"]["ticks"]==4
    assert summary["closed_loop"]["K1"]["32"]["successes"]==0 and not summary["full_motion"]
    with pytest.raises(FileExistsError):
        live.run(args)
    moved = root.rename(tmp_path/"copy")
    live.main(["verify","--input",str(moved)])
    file = moved/"K1-601/cond8/result.json"
    blob = live._read(file)
    blob["condensing"]["pcond_R"] = 6
    file.write_text(live.json.dumps(blob))
    result = live.audit(moved)
    assert not result["complete"] and "binding" in result["issues"][0]["error"]
    with pytest.raises(ValueError,match="Audit differs"):
        live.main(["verify","--input",str(moved)])


@pytest.mark.skipif(not os.getenv("X650_COND_BUILD"),reason="requires local 32/8 native solvers")
def test_compiled_replays_and_dimension(tmp_path):
    build = Path(os.environ["X650_COND_BUILD"]).resolve()
    live._runtime(build)
    pair = arms()
    for n in live.GRID:
        pair[n]["inputs"] = np.tile(inputs(),(122,1))
        pair[n]["outputs"] = live._replay(pair[n]["inputs"],build,n)
    report = live._pair(tmp_path,pair,build)
    assert report["proofs"][0]["own_bitwise_equal"] and live._pair(tmp_path,pair)==report
