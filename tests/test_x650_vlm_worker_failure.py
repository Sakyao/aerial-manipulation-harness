"""Exercise model-process loss without starting Qwen, Kit or a physical trial."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ambench_harness.x650.recover_vlm_worker import Worker, WorkerUnavailable
from scripts import x650_agent_trial as agent, x650_clocked_recovery as clock, x650_point_trial as point
from test_x650_point_trial import Stub, checkpoint  # noqa: F401 - shared synthetic checkpoint


def model(tmp_path, code):
    worker = Worker(sys.executable, tmp_path, 1)
    hello = "import sys\nprint(sys.argv[1])\n"
    worker.command = [sys.executable, "-Bu", "-c", hello + code, json.dumps(Stub.info)]
    return worker


@pytest.mark.parametrize("stage", ["write", "flush", "read"])
def test_pipe_error_after_liveness_check_aborts_instead_of_becoming_a_spawn_error(tmp_path, stage):
    worker = Worker(sys.executable, tmp_path, 1)
    with pytest.raises(WorkerUnavailable):
        worker.ask({})
    process = worker.process = Mock()
    process.poll.side_effect = [None, -9]
    failed = process.stdout.readline if stage == "read" else getattr(process.stdin, stage)
    failed.side_effect = BrokenPipeError()
    with pytest.raises(WorkerUnavailable, match="exit -9") as error:
        worker.ask({})
    assert isinstance(error.value.__cause__, BrokenPipeError)
    assert not isinstance(error.value, OSError)
    failed.assert_called_once()


@pytest.mark.parametrize("reply", ["", '{"raw":', "bad JSON\n"])
def test_no_decision_on_an_interrupted_or_corrupt_reply(tmp_path, reply):
    with model(tmp_path, f"sys.stdin.readline()\nsys.stdout.write({reply!r})") as worker:
        with pytest.raises(WorkerUnavailable):
            worker.ask({})


def test_complete_buffered_reply_survives_worker_exit(tmp_path):
    with model(tmp_path, 'sys.stdin.readline()\nprint(\'{"raw":"NOT_VISIBLE"}\')') as worker:
        receive = worker._receive

        def after_exit():
            assert worker.process.wait(timeout=5) == 0
            return receive()

        worker._receive = after_exit
        assert worker.ask({}) == {"raw": "NOT_VISIBLE"}
        with pytest.raises(WorkerUnavailable, match="exit 0"):
            worker.ask({})


def test_point_reaps_the_waiting_child_when_inference_stops(tmp_path, monkeypatch):
    code = """
import socket, sys
import numpy as np
from scripts import x650_point_trial as point
with socket.socket(fileno=int(sys.argv[1])) as channel:
    channel.settimeout(5)
    point._request(channel, np.zeros(point.SHAPE, dtype=np.uint8))
"""
    spawn = point.subprocess.Popen
    children = []

    def stand_in(cmd, **options):
        fd = cmd[cmd.index("_child")+1]
        child = spawn([sys.executable, "-B", "-c", code, fd], **options)
        children.append(child)
        return child

    with model(tmp_path, "sys.stdin.readline()\nsys.exit(7)") as worker:
        monkeypatch.setattr(point.subprocess, "Popen", stand_in)
        with pytest.raises(WorkerUnavailable, match="incomplete response"):
            point._invoke(worker, [sys.executable, "-m", "ambench_harness.x650.l1", "--job", "K1"],
                          pass_fds=(), checkpoint_sha256="a"*64)
        assert len(children) == 1 and children[0].returncode is not None


@pytest.mark.parametrize("during_request", [False, True])
def test_point_batch_stops_and_resumes_only_unfinished_work(tmp_path, monkeypatch, checkpoint, during_request):
    root = tmp_path/"point"
    args = ["run", "--jobs", "K1", "--seed", "801", "802", "803", "--output", str(root),
            "--kit-root", str(tmp_path/"kit"), "--arc-solver", str(tmp_path/"build"), "--model", str(checkpoint)]
    attempts = []
    code = 'for line in sys.stdin:\n    print(\'{"raw":"NOT_VISIBLE"}\')'
    monkeypatch.setattr(point, "Worker", lambda *a: model(tmp_path, code))

    def invoke(worker, cmd, **kwargs):
        out = Path(cmd[cmd.index("--output")+1])
        out.mkdir()
        attempts.append(out.name)
        if during_request and len(attempts) == 2:
            monkeypatch.setattr(worker.process.stdin, "write", Mock(side_effect=BrokenPipeError()))
        assert worker.ask({}) == {"raw": "NOT_VISIBLE"}
        if not during_request and len(attempts) == 1:
            worker.process.kill()
            assert worker.process.wait(timeout=5) == -9
        (out/"result.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(point, "_invoke", invoke)
    monkeypatch.setattr(point, "_replay", lambda *a: dict(
        success=False, stages=dict(grasp=False), outcome="no_grasp",
        views=[dict(hit=False, proposal_pixels=0, answer="not_visible", inference_s=.1)]))
    with pytest.raises(WorkerUnavailable):
        point.main(args)
    assert attempts == (["K1-801", "K1-802"] if during_request else ["K1-801"])
    assert point._read(root/"logs"/"K1-801.exit.json") == {"returncode": 0}
    audit = point._read(root/"audit.json")
    assert audit["checked"] == 1 and audit["jobs"]["K1"][0]["outcome"] == "no_grasp"
    assert not (root/"metrics.json").exists() and not (root/"logs"/"K1-803.log").exists()
    if during_request:
        error = point._read(root/"logs"/"K1-802.exit.json")
        assert error["returncode"] is None and "BrokenPipeError" in error["error"]
    else:
        assert not (root/"logs"/"K1-802.log").exists()
    assert point.main([*args, "--resume"]) == 0
    assert attempts[-2:] == ["K1-802", "K1-803"] and attempts.count("K1-801") == 1
    archived = list(root.glob("infrastructure/K1-802/*/failure.json"))
    assert len(archived) == int(during_request)
    if archived:
        assert point._read(archived[0])["status"] == "infrastructure_failure"
        assert point._read(archived[0].with_name("K1-802.exit.json")) == error
    assert point._read(root/"metrics.json")["jobs"]["K1"]["started"] == 3


@pytest.mark.parametrize("trial", [agent, clock])
def test_recovery_checks_before_every_model_flight(tmp_path, monkeypatch, checkpoint, trial):
    args = SimpleNamespace(output=tmp_path/"run", kit_root=tmp_path/"kit", arc_solver=tmp_path/"build",
                           arm="model", jobs=["K1"], seed=[801], model=checkpoint, model_python=sys.executable,
                           threads=1)
    worker = Stub()
    worker.ensure_alive = Mock(side_effect=[None, WorkerUnavailable("exit -9")])
    monkeypatch.setattr(trial.transfer, "_build", lambda path: "a"*64)
    monkeypatch.setattr(agent if trial is agent else clock.worker, "Worker", lambda *a: nullcontext(worker))
    launch = Mock()
    if trial is agent:
        monkeypatch.setattr(agent, "_launch", launch)
    else:
        monkeypatch.setattr(clock.ipc, "launch", launch)
    with pytest.raises(WorkerUnavailable, match="exit -9"):
        trial.run(args)
    launch.assert_called_once()
