"""No ROS installation or live sockets. Use real L1 time and command formats."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts import x650_ros_timing as run

N,H = run.TICKS,run.HZ


def plan(tmp_path):
    return dict(protocol=run.VERSION,seeds=[101],domain_id=93,schedule=run._schedule([101],93),output=str(tmp_path),
                python=sys.executable,kit_root="kit",arc_solver="solver",bridge=str(run.BRIDGE),probe=str(run.PROBE),
                timeout=10.,ros_env=str(tmp_path/"ros env.sh"),ros_python=sys.executable)


def test_cross_order_same_controller_and_loopback_environment(tmp_path,monkeypatch):
    config = plan(tmp_path)
    rows = run._schedule([101,104],93)
    assert [(r["seed"],r["mode"],r["domain"]) for r in rows]==[
        (101,"direct",None),(101,"ros",93),(104,"ros",94),(104,"direct",None)]
    direct = run._commands(config,rows[0])["direct"]
    cmd = run._commands(config,rows[1])
    assert cmd["ros"][-1]=="--ros"
    assert [x.replace("/direct","/ros") for x in direct]==cmd["ros"][:-1]
    assert {"--fast-control","--no-active-view","--arc-native","--slew-reference","--timing"}<=set(direct)
    assert "--video" not in direct and "require_synced_joints:=true" in cmd["bridge"]
    for seeds,domain in [([101,104],101),([101,101],1),([105],2),([],90)]:
        with pytest.raises(ValueError):
            run._schedule(seeds,domain)
    monkeypatch.setenv("LD_LIBRARY_PATH","kit")
    monkeypatch.setenv("ROS_DOMAIN_ID","10")
    monkeypatch.setenv("ROS_LOCALHOST_ONLY","0")
    Path(config["ros_env"]).write_text(
        'test "$#" = 0 || exit 1\nexport ROS_DOMAIN_ID=7 ROS_LOCALHOST_ONLY=0 PYTHONPATH=arcmsgs ROS_DISCOVERY_SERVER=remote\n')
    prefix = cmd["bridge"][:cmd["bridge"].index("-m")]
    query = "import os; print(*(os.getenv(k) for k in ['ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','PYTHONPATH','ROS_DISCOVERY_SERVER']))"
    env = run._environment("bridge",config)
    assert "LD_LIBRARY_PATH" not in env
    text = subprocess.check_output(prefix+["-c",query],env=env,text=True)
    assert text.strip()==f"93 1 {run.BRIDGE}:arcmsgs None"
    assert run._environment("ros",config)["LD_LIBRARY_PATH"]=="kit"


def test_ports_test_only_loopback_and_close_even_on_collision(monkeypatch):
    bound,closed = [],[]
    class Port:
        def __init__(self,*args):
            pass
        def __enter__(self):
            return self
        def __exit__(self,*args):
            closed.append(True)
        def bind(self,address):
            bound.append(address)
            if len(bound)==2:
                raise OSError("occupied")
    monkeypatch.setattr(run.socket,"socket",Port)
    with pytest.raises(OSError,match="occupied"):
        run._ports()
    assert len(closed)==2 and bound==[("127.0.0.1",46500),("127.0.0.1",46501)]


@pytest.mark.parametrize("failure",[None,"ports","bridge","probe","start","sim"])
def test_spawn_only_owned_children_and_teardown(tmp_path,monkeypatch,failure):
    active = []
    def ports():
        if failure=="ports":
            raise OSError("busy")
    class Child:
        def __init__(self,cmd,**kw):
            self.pid = 100+len(active)
            if self.pid==102 and failure=="start":
                raise OSError("simulation launch error")
            self.returncode = None
            self.terminated = False
            if self.pid<102:
                if ("bridge","probe")[self.pid-100]==failure:
                    self.returncode = 5
                else:
                    kw["stdout"].write((run.READY if self.pid==100 else run.ARMED).encode())
                    kw["stdout"].flush()
            else:
                self.returncode = 1 if failure=="sim" else 0
                if not failure:
                    active[1].returncode = 0
            active.append(self)
        def poll(self):
            return self.returncode
        def terminate(self):
            assert self.returncode is None
            self.returncode = -15
            self.terminated = True
        def wait(self,timeout=None):
            return self.returncode
    monkeypatch.setattr(run,"_ports",ports)
    monkeypatch.setattr(run.subprocess,"Popen",Child)
    config = plan(tmp_path)
    run._dispatch(config,config["schedule"][1])
    receipt = run._read(tmp_path/"I1-101/ros.process.json")
    assert bool(receipt["error"])==bool(failure)
    assert len(active)=={"ports":0,"bridge":1,"probe":2,"start":2}.get(failure,3)
    assert all(p.returncode is not None for p in active)
    if not failure:
        assert [p.terminated for p in active]==[True,False,False]


def transport(folder,refs):
    def csv(file,array,header):
        np.savetxt(folder/file,array,delimiter=",",header=header,comments="")
    csv("ros_plan.csv",refs,run.ros_i1.HEADER)
    seq = np.arange(N)+(np.arange(N)>=20)
    csv("ros_received.csv",np.column_stack((refs,seq,refs[:,0])),run.ros_i1.HEADER+",seq,stamp")
    data = dict(odometry=N+2,sent=N+1,joints=N,unique_ticks=N,last_t=42.,monotone=True,error_mm=0.,
                last_position=refs[-1,1:4].tolist(),arm=refs[-1,8:11].tolist(),fingers=[refs[-1,11]]*2)
    (folder.parent/"bridge.log").write_text(run.READY)
    (folder.parent/"probe.log").write_text(run.ARMED+"\n"+json.dumps(data)+"\n")


def test_ros_requires_all_received_and_actually_applied_commands(tmp_path):
    out = tmp_path/"ros"
    out.mkdir()
    data = np.zeros((N+H,38))
    data[:,27:] = np.arange(11)*.001
    refs = run._references(data)
    assert np.array_equal(refs[0,1:],np.r_[data[H,27:30],data[H,35:38],data[H,30:35]])
    transport(out,refs)
    report = run._transport(out,refs)
    assert report["resends"]==1 and report["received_ticks"]==5040
    file = out/"ros_received.csv"
    actual = np.loadtxt(file,delimiter=",",skiprows=1)
    for i,delta,error in [(12,-1,"sequence"),(13,.001,"timestamp"),(1,1.e-11,"applied ROS")]:
        bad = actual.copy()
        bad[10,i] += delta
        np.savetxt(file,bad,header=run.ros_i1.HEADER+",seq,stamp",delimiter=",",comments="")
        with pytest.raises(ValueError,match=error):
            run._transport(out,refs)
    transport(out,refs)
    probe = tmp_path/"probe.log"
    probe.write_text(probe.read_text().replace('"unique_ticks": 5040','"unique_ticks": 5039'))
    with pytest.raises(ValueError,match="coverage"):
        run._transport(out,refs)


def times(out,ros):
    t = run.StepTiming()
    t.samples = [(0,1000,100,1200,400,500 if ros else 0,2200 if ros else 1700)]*N
    raw = dict(timing=t.save(out,H,ros=ros,video=False))
    np.savetxt(out/"nmpc.csv",np.column_stack([np.arange(H+N),np.zeros(H+N),np.full(H+N,800)]),
               fmt="%d",delimiter=",",header="tick,status,solve_ns",comments="")
    return raw


def test_clock_checks_nesting_and_transport_mode(tmp_path):
    raw = times(tmp_path,True)
    assert run._timing(tmp_path,raw,True)["ros_exchange"].sum()==N*500
    with pytest.raises(ValueError,match="timing nesting"):
        run._timing(tmp_path,raw,False)
    file = tmp_path/"timing.csv"
    file.write_text(file.read_text().replace(",2200\n",",2000\n",1))
    with pytest.raises(ValueError,match="timing nesting"):
        run._timing(tmp_path,raw,True)


def test_full_offline_reinspection_and_pair_deltas(tmp_path,monkeypatch):
    config = plan(tmp_path)
    run._save(tmp_path/"plan.json",config)
    info = dict(job="I1",seed=101,observation_policy=run.feedback_observation.POLICY,fast_control=True,
        controller="arc_nmpc",solver_interface="native",settle_checked=True,carry_offset_m=0.,viewpoint_mode="single",
        compensation_limit_n=6.,finger_slew_from="reference",success=True,outcome="delivery_success",
        stages=dict(grasp=True),audit_passed=True,nmpc=dict(failures=0,solves=N+H))
    monkeypatch.setattr(run.check_l1,"check_episode",lambda f:dict(info,ros_reference_ticks=N) if f.name=="ros" else info)
    pid = 3
    for row in config["schedule"]:
        mode = row["mode"]
        ros = mode=="ros"
        out = tmp_path/"I1-101"/mode
        out.mkdir(parents=True)
        cmd = run._commands(config,row)
        processes = {}
        for role in cmd:
            pid += 1
            processes[role] = dict(pid=pid,returncode=0)
            (out.parent/(role+".log")).write_text(role)
        run._save(out.with_suffix(".process.json"),dict(row=row,commands=cmd,processes=processes,error=None))
        raw = times(out,ros)
        raw.update(device="cpu",ticks=N,observation_count=1,nmpc=dict(solver="acados",interface="native",algorithm="SQP_RTI",
                   qp="PARTIAL_CONDENSING_HPIPM",horizon_steps=32,horizon_s=.64,solves=N+H,failures=0))
        run._save(out/"result.json",raw)
        run._save(out/"case.json",{"scene":"scene"})
        (out/"scene.usda").write_bytes(b"scene")
        run._save(out/"scene.json",dict(layer_sha256=run._sha(out/"scene.usda")))
        for key in ("grasp","settle"):
            run._save(out/(key+".json"),{})
        data = np.zeros((N+H,38))
        np.savez(out/"control_inputs.npz",data=data)
        if ros:
            transport(out,run._references(data))
        for name,width in (("flight",29),("states",17),("allocation",18)):
            arr = np.zeros((N+H if name=="allocation" else N,width))
            if name=="states":
                arr[:,7] = -1 if ros else 1
                arr[:,1] = .001 if ros else 0
            if name=="flight":
                arr[:,8] = 1
            np.savetxt(out/(name+".csv"),arr,fmt="%g",delimiter=",",header="stub")
    report = run.audit(tmp_path)
    pair = report["pairs"][0]
    assert pair["same_verdict"] and pair["same_control_inputs"] and pair["max_object_deg"]==0
    assert pair["max_object_mm"]==1 and not pair["same_file"]["states.csv"]
    assert report["modes"]["ros"]["timings"]["ros_exchange"]["mean_ms"]==pytest.approx(.0005)
    run._save(tmp_path/"comparison.json",report)
    assert run.main(["verify","--input",str(tmp_path)])==0
    file = tmp_path/"I1-101/ros.process.json"
    item = run._read(file)
    item["processes"]["ros"]["pid"] = item["processes"]["bridge"]["pid"]
    file.write_text(json.dumps(item))
    with pytest.raises(ValueError,match="reused"):
        run.audit(tmp_path)
