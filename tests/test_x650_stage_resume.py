"""Inventory, outcome preservation and explicit infrastructure-only launch checks."""
import json

import pytest

from scripts import x650_stage_resume as resume


def write(path, data):
    path.write_text(json.dumps(data,allow_nan=False))


@pytest.fixture
def batch(tmp_path,monkeypatch):
    old,new=tmp_path/"old",tmp_path/"new"
    old.mkdir()
    cells=[["expert","K1",3],["expert","I3",3]]
    plan=dict(mode="prepare",cells=cells,solver=str(tmp_path))
    write(old/"plan.json",plan)
    sha=resume.digest(old/"plan.json")
    live,crash=[resume.parallel.folder(old,c) for c in cells]
    for path in (live,crash):
        path.mkdir(parents=True)
        (path/"input_1.npz").write_bytes(b"old observation")
    write(live/"result.json",dict(outcome="invalid_expert_view"))
    for folder,code in ((live,0),(crash,-11)):
        write(folder/"exit.json",dict(returncode=code,plan_sha256=sha,
                                      files=resume.audit.evidence_files(folder)))
    crash.with_suffix(".log").write_text("Fatal Python error: Segmentation fault\ncamera.py render_into_camera")
    issues=[dict(cell=cells[1],reason="worker exited 245")]
    write(old/"progress.json",dict(planned=2,checked=1,rows=[{}],running=[],issues=issues))
    report=dict(ready=False,issues=issues,slots=[{"status":"invalid_expert_view"},{"status":"missing"}],
                flights=[{"job":"K1"}],totals=[],mode="prepare")
    write(old/"report.json",report)
    checked=dict(report,issues=[],flights=[{"job":"K1"},{"job":"I3"}],
                 slots=[{"status":"invalid_expert_view"},{"status":"accepted"}])
    monkeypatch.setattr(resume.stage,"verify",lambda p:report if p==old else checked)
    monkeypatch.setattr(resume.parallel,"resources",lambda p:(100,0,20,{0:("GPU",20000)}))
    args=["resume","--input",str(old),"--output",str(new),"--plan-sha256",sha,"--crashed",
          "expert","I3","3","--gpu","0","--kit-roots",str(tmp_path/"kit")]
    return old,new,live,crash,args


def test_dry_run_then_only_named_crash_and_unchanged_rejection(batch,monkeypatch):
    old,new,live,crash,args=batch
    assert resume.main([*args,"--dry-run"])==0 and not new.exists()
    def fake_schedule(opts,cells,launch_command,inspect_result):
        assert (new/"expert/K1-3/result.json").read_bytes()==(live/"result.json").read_bytes()
        assert not (new/"expert/I3-3").exists()
        with pytest.raises(ValueError,match="completed"):
            launch_command(opts,cells[0],"kit")
        cmd=launch_command(opts,cells[1],"kit")
        assert cmd[-4:]==["expert","I3","3","kit"] and str(new) in cmd
        (new/"expert/I3-3").mkdir()
    monkeypatch.setattr(resume.parallel,"schedule",fake_schedule)
    assert resume.main(args)==2  # Preserved refusal, even after the missing source was prepared.
    assert (crash/"exit.json").is_file()
    assert resume.main(["verify","--input",str(new)])==2
    assert len(resume.audit.read(new/"continuation.json")["crashed"])==1
    assert (old/"plan.json").read_bytes()==(new/"plan.json").read_bytes()
    (new/"expert/K1-3/exit.json").write_text("{}")
    assert resume.audit.read(live/"exit.json")["returncode"]==0
    with pytest.raises(ValueError,match="replaced"):
        resume.verify(new)


@pytest.mark.parametrize("change", ["name","double","running","log","input","plan","nonzero",
                                     "result.json","decision.json","boundary_1.json","failure.txt","recursive"])
def test_not_a_retry_or_a_relabel(batch,change):
    old,new,_,crash,args=batch
    if change=="name":
        args[args.index("I3")]="K1"
    elif change=="double":
        args.extend(["--crashed","expert","I3","3"])
    elif change=="running":
        path=old/"progress.json"
        write(path,dict(resume.audit.read(path),running=[{}]))
    elif change=="log":
        crash.with_suffix(".log").write_text("ordinary ending")
    elif change=="plan":
        (old/"plan.json").write_text("{}")
    elif change=="input":
        (crash/"input_1.npz").write_bytes(b"edited")
    elif change=="recursive":
        write(old/"continuation.json",{})
    else:
        entry=resume.audit.read(crash/"exit.json")
        if change=="nonzero":
            entry["returncode"]=1
        else:
            (crash/change).write_text("{}")
            entry["files"]=resume.audit.evidence_files(crash)
        write(crash/"exit.json",entry)
    with pytest.raises(ValueError):
        resume.main([*args,"--dry-run"])
    assert not new.exists()


@pytest.mark.parametrize("tamper", [None, "cpu", "late", "log", "reset", "case", "decision.json",
                                    "input_1.npz", "flight.csv", "result.json", "boundary_1.json", "frame.png"])
def test_gpu_oom_only_before_initial_reset(tmp_path, tamper):
    cell = ("expert", "K1", 42)
    path = resume.parallel.folder(tmp_path, cell)
    path.mkdir(parents=True)
    write(tmp_path/"plan.json", dict(physics_device="cpu" if tamper == "cpu" else "cuda:0"))
    sha = resume.digest(tmp_path/"plan.json")
    write(path/"case.json", dict(job="K1", seed=43 if tamper == "case" else 42, scene="setup"))
    log = ("X650 import model\nPxgCudaDeviceMemoryAllocator failed to allocate memory 268435456 bytes!\n"
           "Unable to create scene. Not enough GPU memory available\n")
    path.with_suffix(".log").write_text("" if tamper == "log" else log+("X650 1 carry" if tamper == "late" else ""))
    (path/"failure.txt").write_text("plant = IsaacPlant(\nisaac_plant.py\nself.sim.reset()\n"
                                    "Failed to create articulation" if tamper != "reset" else "failed after pick")
    if tamper and "." in tamper:
        (path/tamper).write_bytes(b"observed")
    write(path/"exit.json", dict(returncode=1, plan_sha256=sha, files=resume.audit.evidence_files(path)))
    if tamper is not None:
        with pytest.raises(ValueError):
            resume.fault(tmp_path, cell, sha)
    else:
        record = resume.fault(tmp_path, cell, sha)
        assert record["reason"] == "gpu_scene_allocation"
        assert record["failure_sha256"] == resume.digest(path/"failure.txt")
