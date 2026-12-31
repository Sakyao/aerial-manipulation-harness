"""No inference, Isaac or published trials. Exercise the two public contracts."""
from concurrent.futures import ThreadPoolExecutor
import base64
from contextlib import nullcontext
from copy import deepcopy
import json
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import x650_agent_trial as a


INFO = dict(model="local-fixture", torch="test", transformers="test", device="cpu", dtype="torch.float32",
            threads=2, generation="greedy", config_sha256="0"*64, max_new_tokens=12, startup_s=.3,
            **{"class":"Qwen3VLForConditionalGeneration"})


def packet(job, delta=.26):
    states = np.zeros((a.protocol.HANDOFF+1, 17))
    states[:,8:11] = [-.45, .5-delta, 1.2] if job == "K1" else [-.45+delta,.5,1.2]
    states[:,14] = 1.
    states[:,15:17] = .022
    frame = dict(rgb=np.ones((64,64,3),np.uint8), depth=np.ones((64,64)), K=np.eye(3),
                 camera_to_world=np.eye(4))
    return a.runner.protocol.observation(states, frame, [-.45,.5,.93])


class Fake:
    info = INFO

    def __init__(self, *choices):
        self.choices, self.sent = iter(choices), []

    def ask(self, query):
        assert set(query) == {"prompt","rgb_png"}
        self.sent.append(query)
        return {"raw":next(self.choices), "inference_s":.27, "model_px":[384,384]}


def config():
    check = dict(config_sha256="0"*64, weights=dict(files=1, sha256="1"*64),
                 processor=dict(files=2, sha256="2"*64))
    return a._config(INFO,check,"3"*64)


def test_plan_and_checkpoint(tmp_path):
    plan = dict(jobs=list(a.JOBS), seeds=[911,912,913], episodes=a._items(a.JOBS,[911,912,913]),
                config=config())
    assert len(plan["episodes"]) == 54
    assert plan["config"]["observation_policy"] == "depth_evidence_v4"
    assert plan["config"]["protocol"] == "x650-rgb-agent-v2"
    assert plan["config"]["carry_profile"] == a.carry_limits.VERSION
    assert plan["config"]["offset_m"]["K1"] == [0.,-.26]
    f = tmp_path/"schedule.json"
    f.write_text(json.dumps(plan))
    assert a._plan(tmp_path) == plan
    for key in ("sources_sha256","observation_policy","short_m","carry_profile"):
        copy = deepcopy(plan)
        copy["config"][key] = "mismatch"
        f.write_text(json.dumps(copy))
        with pytest.raises(ValueError):
            a._plan(tmp_path)
    plan["episodes"].pop()
    f.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        a._plan(tmp_path)


@pytest.mark.parametrize("job", a.JOBS)
def test_carry_profile_only_active_in_joint_context(job):
    old = a.runner.protocol.path
    with a._context(job):
        assert a.runner.protocol.path is a.carry_limits.path
    assert a.runner.protocol.path is old


@pytest.mark.parametrize("jobs,seeds", [([], [1]), (["I2"],[1]), (["A1"],[-1]), (["K1"],[True]),
                                         (["A1","A1"],[1]), (["K1"],[]), (["I1"],[1,1])])
def test_no_partial_plan(jobs,seeds):
    with pytest.raises(ValueError):
        a._items(jobs,seeds)


@pytest.mark.parametrize("job",a.JOBS)
@pytest.mark.parametrize("delta", [0., .01, .26, .32])
def test_compact_keeps_skill_estimates(job,delta):
    with a._context(job):
        p = packet(job,delta)
        long, shift, size = a._request(p,"preview")
        short, other, bounds = a._request(p,"compact")
        np.testing.assert_array_equal(other,shift)
        np.testing.assert_allclose(shift,[0.,delta] if job=="K1" else [-delta,0.],atol=1e-14)
        assert size == bounds and long["rgb_png"] == short["rgb_png"]
        assert "Measurements oldest" not in short["prompt"] and "Measurements oldest" in long["prompt"]
        assert long["prompt"].split("Skill preview.")[-1] == short["prompt"].split("Skill preview.")[-1]
        assert "50 mm" in short["prompt"] and ("carried can" in short["prompt"]) == (job=="K1")
        for bad in ("seed","job","case","condition","score","mask","verified"):
            with pytest.raises(ValueError):
                a._request(dict(p, **{bad:False}),"compact")


@pytest.mark.parametrize("job",a.JOBS)
@pytest.mark.parametrize("agent", ("preview","compact"))
@pytest.mark.parametrize("choice", ("translate","continue","translate please"))
def test_choice_is_not_overridden(job,agent,choice):
    with a._context(job):
        public = packet(job)
        worker = Fake(choice)
        action, record = a._decision(public,agent,INFO,worker=worker)
        assert len(worker.sent) == 1
        assert action["skill"] == ("translate" if choice == "translate" else "continue")
        assert record["valid"] == (choice != "translate please")
        assert record["protocol"] == a.VERSION
        assert a.Replay(INFO).replay(public,agent,record)[0] == action
        with pytest.raises(ValueError):
            a.Replay(INFO).replay(public,agent,dict(record, prompt="changed"))
        with pytest.raises(ValueError):
            a.Replay(INFO).replay(packet(job,0.),agent,record)


def test_live_socket_and_withheld_mask(tmp_path,monkeypatch):
    job = "K1"
    truth = np.ones(a.point.SHAPE[:2],bool)
    depth = np.ones(truth.shape,np.float32)
    rgb = np.zeros(a.point.SHAPE,np.uint8)
    def frame():
        return dict(mask=truth,depth=depth,rgb=rgb,K=np.eye(3),frame=1,camera_to_world=np.eye(4))
    def fly():
        f = a.runner._frame()
        assert not f["mask"].any()
        np.savez(tmp_path/"wrist.npz",**f)
        (tmp_path/"first.json").write_text("{}")
        assert "mask" not in a.runner._frame()
    monkeypatch.setattr(a.runner,"_frame",frame)
    monkeypatch.setattr(a.runner,"_fly",fly)
    fake = Fake("[500,500]","translate")
    server,client = socket.socketpair()
    public = packet(job)
    with ThreadPoolExecutor(max_workers=1) as pool, server:
        task = pool.submit(a._serve, server, job, "compact", fake)
        with client, a._capture_context(client,job,tmp_path):
            a.runner._fly()
            action,_ = a.ipc.RemoteDecision(client).decide(public,"compact")
            assert action["skill"] == "translate"
        assert task.result(timeout=10) == (1,True)
    assert len(fake.sent)==2 and fake.sent[0]["prompt"] == a.point._prompt(job)
    views = a._views(tmp_path,dict(job=job),INFO)
    assert len(views)==1 and views[0]["hit"] and views[0]["proposal_pixels"] == 0
    np.save(tmp_path/"judge_1.npy", ~truth)
    with pytest.raises(ValueError,match="scoring mask"):
        a._views(tmp_path,dict(job=job),INFO)


@pytest.mark.parametrize("agent,unexpected", (("continue",False),("preview",True)))
def test_public_boundary(monkeypatch,agent,unexpected):
    raw = base64.b64encode(bytes(int(np.prod(a.point.SHAPE)))).decode()
    packets = iter(([{"rgb":raw}] if unexpected else []) + [packet("K1"), packet("K1")])
    monkeypatch.setattr(a.ipc,"_receive",lambda sock:next(packets))
    monkeypatch.setattr(a.ipc,"_send",lambda *args:None)
    with pytest.raises(ValueError,match="Unscheduled|after skill"):
        a._serve(None,"K1",agent,Fake("invalid","continue"))


def test_account_for_every_flight():
    rows = []
    for i in range(4):
        rows.append(dict(item=dict(agent="compact", condition="short"), reached=i!=0,
                         views=[dict(hit=i!=0)], valid=i>1, success=i in (1,3),
                         intervened=i>1, matched=i==3))
    cell = a._statistics(rows)["offset/compact"]
    assert (cell["scheduled"], cell["first_rgb_hit"],cell["completed"],cell["unconfirmed"]) == (4,3,2,1)
    assert cell["reached"]==dict(n=3,completed=2,valid_completed=1,interventions=2,expected_skill=2)
    assert cell["matched"]["n"]==1 and cell["matched"]["completed"]==1


@pytest.fixture
def interrupted(tmp_path, monkeypatch):
    """Use real CLI dispatch, points, exit receipts, schedule and matching. Stub physics and inference."""
    root = tmp_path/"batch"
    cmd = ["run", "--jobs", "K1", "--seed", "911", "--threads", "2", "--output", str(root),
           "--kit-root", str(tmp_path/"kit"), "--arc-solver", str(tmp_path/"solver")]
    state = SimpleNamespace(root=root, cmd=cmd, launched=[], checked=[], stop=2, starts=0,
                            build="3"*64, checkpoint=config()["perception"]["checkpoint"], info=INFO.copy())
    monkeypatch.setattr(a, "os", SimpleNamespace(getpid=lambda: 900+state.starts))
    monkeypatch.setattr(a.transfer, "_build", lambda path: state.build)
    monkeypatch.setattr(a.point, "_checkpoint_files", lambda path: {})
    monkeypatch.setattr(a.point, "_checkpoint", lambda path, lock: state.checkpoint)

    def create(*args):
        state.starts += 1
        worker = Fake(*(["NOT_VISIBLE"]*6))
        worker.info = dict(state.info, startup_s=state.starts/10)
        def check():
            if len(state.launched) == state.stop:
                raise RuntimeError("Stopped between episodes")
        worker.ensure_alive = check
        return nullcontext(worker)

    def launch(run, cache, solver, worker, i, item):
        state.launched.append(i)
        folder = run/f"item_{i:04d}"
        folder.mkdir()
        process = dict(pid=i+100, parent_pid=a.os.getpid())
        a.save_json(folder/"process.json", process)
        rec = dict(item=item, excluded="no_grasp" if i%2 == 0 else "handoff_not_realized",
                   config=a._plan(run)["config"], mass_kg=.1, files={"case.json":"a","K1_native_911.json":"b"})
        a.save_json(folder/"recovery.json", rec)
        rgb = np.zeros(a.point.SHAPE, np.uint8)
        truth = np.ones(rgb.shape[:2], bool)
        reply = a.point._decision(worker, "K1", {"rgb":base64.b64encode(rgb.tobytes()).decode()})
        np.save(folder/"judge_1.npy", truth)
        np.savez_compressed(folder/"wrist_initial.npz", rgb=rgb, depth=truth.astype(float), K=np.eye(3), mask=~truth)
        a.save_json(folder/"points.json", [dict(response=reply, reference_sha256=a.point._digest(truth.tobytes()))])
        a.save_json(run/f"exit_{i:04d}.json", dict(process, code=0, grounding_calls=1, selected=False,
                                                  sha256=a.runner.digest(folder/"recovery.json")))

    def replay(folder, item, cfg, model, *, experiment):
        state.checked.append(folder.name)
        rec = a._read(folder/"recovery.json")
        assert rec["config"] == cfg and item == rec["item"]
        if experiment is not None:
            assert experiment.info == a._read(folder/"points.json")[0]["response"]["model"]
        return rec, None

    monkeypatch.setattr(a, "Worker", create)
    monkeypatch.setattr(a, "_launch", launch)
    monkeypatch.setattr(a.runner, "_read_episode", replay)
    monkeypatch.setattr(a.benchmark_v2, "_evidence", lambda *args: {"layer_sha256":"c"})
    with pytest.raises(RuntimeError, match="Stopped between episodes"):
        a.main(cmd)
    assert state.launched == [0,1]
    return state


def test_resume_preserves_verified_failures_and_new_worker_sessions(interrupted):
    s = interrupted
    original = {f:a.runner.digest(f) for f in s.root.rglob("*") if f.is_file()}
    s.stop = 4
    with pytest.raises(RuntimeError, match="Stopped between episodes"):
        a.main(s.cmd+["--resume"])
    assert s.checked == ["item_0000","item_0001"] and s.launched == list(range(4))
    s.stop = None
    a.main(s.cmd+["--resume"])
    assert s.starts == 3 and s.launched == list(range(6))
    assert all(a.runner.digest(f) == digest for f,digest in original.items())
    assert [v["startup_s"] for v in a._prefix(s.root, a._plan(s.root))] == [.1,.1,.2,.2,.3,.3]
    out = s.root/"agent.json"
    report = a._read(out)
    assert all(cell["scheduled"] == cell["unconfirmed"] == 1 for cell in report["metrics"].values())
    assert not any(row["success"] for row in report["rows"])
    a.main(s.cmd+["--resume"])
    assert s.starts == 3 and s.launched == list(range(6)) and a._read(out) == report
    a.save_json(out, {"edited":True})
    with pytest.raises(ValueError, match="Changed aggregate"):
        a.main(s.cmd+["--resume"])
    assert a._read(out) == {"edited":True}


@pytest.mark.parametrize("change", ["item", "gap", "usd", "exit", "judge", "pid", "parent", "plan",
                                     "solver", "checkpoint", "worker", "aggregate", "no_flag", "busy"])
def test_resume_fails_closed_before_a_new_flight(interrupted, change):
    s = interrupted
    args = s.cmd+["--resume"]
    if change == "item":
        (s.root/"item_0002").mkdir()
    elif change == "gap":
        (s.root/"item_0003").mkdir()
        (s.root/"exit_0003.json").write_text("{}")
    elif change == "usd":
        (s.root/"usd_0002").mkdir()
    elif change == "exit":
        path = s.root/"exit_0001.json"
        a.save_json(path, dict(a._read(path), code=1))
    elif change == "judge":
        np.save(s.root/"item_0001"/"judge_1.npy", np.zeros(a.point.SHAPE[:2], bool))
    elif change in ("pid","parent"):
        path = s.root/"item_0001"/"process.json"
        a.save_json(path, dict(a._read(path), **({"pid":100} if change=="pid" else {"parent_pid":500})))
    elif change == "plan":
        args[args.index("911")] = "912"
    elif change == "solver":
        s.build = "4"*64
    elif change == "checkpoint":
        s.checkpoint["weights"]["sha256"] = "5"*64
    elif change == "worker":
        s.info["transformers"] = "changed"
    elif change == "aggregate":
        (s.root/"agent.json").write_text("{}")
    elif change == "no_flag":
        args = s.cmd
    original = {f:a.runner.digest(f) for f in s.root.rglob("*") if f.is_file()}
    with (s.root/"schedule.json").open() as lock:
        if change == "busy":
            a.fcntl.flock(lock, a.fcntl.LOCK_EX | a.fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError if change=="busy" else ValueError):
            a.main(args)
    assert s.launched == [0,1] and s.starts == (2 if change=="worker" else 1)
    assert original == {f:a.runner.digest(f) for f in s.root.rglob("*") if f.is_file()}


def test_resume_boundary_link_checked_before_another_restart(interrupted):
    s = interrupted
    s.stop = 3
    with pytest.raises(RuntimeError, match="Stopped between episodes"):
        a.main(s.cmd+["--resume"])
    boundary = s.root/"resume_0002.json"
    a.save_json(boundary, dict(a._read(boundary), previous_exit_sha256="0"*64))
    with pytest.raises(ValueError, match="restart boundary"):
        a.main(s.cmd+["--resume"])
    assert s.launched == [0,1,2] and s.starts == 2
