"""CPU protocol and branch tests. No simulated flight or success claim."""
import json
from types import SimpleNamespace

import pytest

from ambench_harness.x650 import handoff_v4 as h, side_plan, side_policy


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def reference(tmp_path, job="I3"):
    folder = tmp_path/"ref"/f"{job}-1101"
    with h.v4.audit_context("geometry") as batch:
        _save(folder.parent/"manifest.json", dict(protocol=batch.PROTOCOL, jobs=[job],
              seeds=[1101], video="all", arc_solver=str((tmp_path/"build").resolve())))
    _save(folder.parent/"logs"/(folder.name+".exit.json"), dict(returncode=0))
    _save(folder/"case.json", dict(job=job, seed=1101))
    _save(folder/"result.json", dict(edition="x650-nine-v4", edition_evidence={"fake":True}))
    return SimpleNamespace(reference=folder, command="run", target=list(h.TARGETS[job]),
                           strategy=["repeat","mask"], arc_solver=tmp_path/"build")


@pytest.mark.parametrize("job,t", [("A3",2), ("A3",3), ("I3",2)])
@pytest.mark.parametrize("strategy", ["repeat","mask"])
def test_wrist_switch_and_rollback(monkeypatch, tmp_path, job, t, strategy):
    args = reference(tmp_path, job)
    env = dict(job=job, seed=1101, video=True, station_jitter=job=="I3")
    module, attr, replacement = ((h.study.lamp_vision, "evaluate", h.study.mask_baseline.lamp)
                                 if job=="I3" else
                                 (h.study.side_yaw,"_search",h.study.mask_baseline.fruit_candidate))
    original = getattr(module, attr)
    read, route, protocol = h.audit.read, side_plan.VERSION, h.study.PROTOCOL
    with h._context(args):
        cmd = h.study._child_command(env, dict(target=t,strategy=strategy), "out", "build", "kit")
        assert cmd[cmd.index("-m")+1] == h.MODULE
        assert str(args.reference) not in cmd and ("--station-jitter" in cmd) == (job=="I3")
        case = h.study.side_trial.make_case(job,1101)
        if job=="I3":
            assert case["version"] == "lamp-v4"
    seen=[]

    def exposure(i, name, second):
        assert getattr(module, attr) is original
        return {}, dict(tick=i+1)

    def cycle(model, case, report, index, selector, move, observe):
        observe(index,side_plan.targets(case)[index],False)
        seen.append(getattr(module,attr))

    def worker(method, argv):
        assert method == "geometry" and h.PROTOCOL in side_plan.VERSION
        for i in range(len(side_plan.targets(case))):
            side_policy.cycle(None, case, {}, i, "adaptive", None, exposure)
            assert getattr(module,attr) is original

    monkeypatch.setattr(side_policy,"cycle",cycle)
    monkeypatch.setattr(h.v4,"_worker",worker)
    h.main(cmd[cmd.index("_worker"):])
    assert seen == [replacement if strategy=="mask" and i+1==t else original for i in range(len(seen))]
    assert side_policy.cycle is cycle and h.audit.read is read
    assert side_plan.VERSION==route and h.study.PROTOCOL==protocol


@pytest.mark.parametrize("bad", ["job","target","duplicate","strategy","exit","solver","version","evidence"])
def test_reject_conditions_before_launch(tmp_path, monkeypatch, bad):
    args=reference(tmp_path)
    parent=args.reference.parent
    plan=json.loads((parent/"manifest.json").read_text())
    if bad=="job":
        _save(args.reference/"case.json",dict(job="A3",seed=1101))
    elif bad=="target":
        args.target=[1]
    elif bad=="duplicate":
        args.target=[2,2]
    elif bad=="strategy":
        args.strategy=["mask"]
    elif bad=="exit":
        _save(parent/"logs"/"I3-1101.exit.json",dict(returncode=False))
    elif bad=="solver":
        args.arc_solver=tmp_path/"different"
    elif bad=="version":
        plan["protocol"]["version"]="x650-nine-v3"
        _save(parent/"manifest.json",plan)
    else:
        monkeypatch.setattr(h.v4,"_evidence",lambda *a: {"changed":True})
    with pytest.raises(ValueError):
        with h._context(args):
            h.audit.read(args.reference)


def test_unreached_reference_launches_nothing_and_rechecks_original_receipt(monkeypatch,tmp_path):
    args=reference(tmp_path)
    out=tmp_path/"study"
    monkeypatch.setattr(h.v4,"_evidence",lambda *a: {"fake":True})
    monkeypatch.setattr(h.study,"_fingerprints",lambda build:dict(solver={},sources={}))

    def read(folder, cell, *, expected_protocol):
        assert expected_protocol["version"]=="x650-nine-v4"
        assert cell is None
        item=dict(target="new", observations=[],closure_commanded=False, grasp_success=None)
        row=dict(targets=[{},item], sha256={}, video="verified", success=False, outcome="old_failed",
                 setup=dict(job="I3",seed=1101,station_jitter=True))
        return dict(row=row,data={},case={},scene={})

    monkeypatch.setattr(h.audit,"read",read)
    command=["--reference",str(args.reference)]
    assert h.main(["run",*command,"--target","2","--arc-solver",str(args.arc_solver),"--output",str(out)])==0
    verify=["verify",*command,"--input",str(out)]
    assert h.main(verify)==0
    report=json.loads((out/"handoff_summary.json").read_text())
    assert report["joint"]["matched"]==0 and not list(out.glob("target-*"))
    assert all(r["status"]=="reference_not_entered" for r in report["records"])
    _save(args.reference.parent/"logs"/"I3-1101.exit.json",dict(returncode=0,changed=True))
    with pytest.raises(ValueError,match="Reference contents"):
        h.main(verify)


def test_common_denominator_excludes_single_arm_only():
    records=[dict(target=t,strategy=m,matched=(t,m)!=(3,"repeat"),
                  branch=dict(grasp=m=="mask",full_success=False))
             for t in (2,3) for m in ("mask","repeat")]
    joint=h._joint(records)
    assert joint["targets"]==[2] and joint["matched"]==1
    assert joint["mask"]["grasps"]==1 and joint["repeat"]["grasps"]==0
