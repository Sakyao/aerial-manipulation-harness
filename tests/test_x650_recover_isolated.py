"""Use actual subprocesses and socket pairs, with synthetic observations instead of Kit."""
from argparse import Namespace
from contextlib import nullcontext
import os
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.x650 import recover_isolated as isolated, recover_run as run
from ambench_harness.x650 import recover_vlm as vlm, recover_vlm_worker as worker


def test_handoff_does_not_wait_for_peer_to_close():
    client, server = socket.socketpair()
    with client, server:
        client.settimeout(2)
        server.settimeout(2)
        isolated._send(client, {"public": "current frame"})
        assert isolated._receive(server) == {"public": "current frame"}
        isolated._send(server, {"skill": "continue"})
        assert isolated._receive(client) == {"skill": "continue"}


@pytest.mark.parametrize("data", [b"\0", b"\0"*4, b"\0\0\0\x05{}", b"\xff"*4,
                                 b"\0\0\0\x02[]"])
def test_handoff_rejects_corrupt_frames(data):
    client, server = socket.socketpair()
    with client, server:
        server.settimeout(2)
        client.sendall(data)
        client.close()
        with pytest.raises(ValueError):
            isolated._receive(server)


# Only replace the physical plant. The subprocess argument parser, inherited FD,
# policy boundary, reply, process markers and output checks are real.
CHILD = """
import os
import numpy as np
from ambench_harness.x650 import recover_isolated as isolated, recover_run as run
from ambench_harness.x650 import recover_protocol as p

def stand_in(root, cache, solver, config, schedule, experiment, index):
    item = schedule[index]
    folder = root/f"item_{index:04d}"
    folder.mkdir()
    run.save_json(folder/"process.json",dict(pid=os.getpid(), parent_pid=os.getppid()))
    assert cache.is_dir()
    assert config["execution"] == "fresh_kit_per_episode"
    excluded = "handoff_not_realized" if index == 1 else None
    if experiment is not None and excluded is None:
        a = np.zeros((p.HANDOFF+1,17))
        a[:,14] = 1.
        a[:,15:] = .027
        a[:,8:11] = [-.51, .27, 1.12]
        rgb = np.random.default_rng(7).integers(0,256,(384,384,3),dtype=np.uint8)
        frame = dict(rgb=rgb, depth=np.ones((384,384)), K=np.eye(3), camera_to_world=np.eye(4))
        packet = p.observation(a, frame, [-.51,.53,.932])
        action, record = experiment.decide(packet, 'POISONED_CHILD_AGENT')
        assert record["agent"] == item["agent"] and action["skill"] == "translate"
        run.save_json(folder/"decision.json",record)
    run.save_json(folder/"recovery.json",dict(excluded=excluded, config=config, item=item))
run._physics = stand_in
isolated.main()
"""


def command(root, cache, solver, index):
    return [sys.executable, "-c", CHILD, str(root), str(cache), str(solver), str(index)]


class Stub:
    def __init__(self):
        self.calls = 0

    def ask(self, request):
        assert set(request) == {"prompt", "rgb_png"}
        assert "POISONED_CHILD_AGENT" not in request["prompt"]
        assert len(request["rgb_png"]) > 400000
        self.calls += 1
        return dict(raw="translate", inference_s=.02, model_px=[384, 384])


def experiment(stub):
    info = dict(model="test", torch="test", transformers="test", device="cpu", dtype="torch.float32",
                threads=1, generation="greedy", config_sha256="0"*64, max_new_tokens=12, startup_s=.3,
                **{"class": "Qwen3VLForConditionalGeneration"})
    return vlm.Experiment(info, stub)


@pytest.mark.parametrize("use_model", [False, True])
def test_fresh_process_for_every_episode_with_one_shared_worker(tmp_path, monkeypatch, use_model):
    root = tmp_path/"output"
    args = Namespace(output=root, kit_root=tmp_path/"kit", arc_solver=tmp_path/"solver", seed=[201],
                     arc_native=True, isolated=True, device="cpu", video=False)
    monkeypatch.setattr(isolated, "_command", command)
    # Minimal artifacts from the stand-in. Verify the actual schedule and process checks.
    def read(folder, item, config, model, *, experiment):
        result = run.load(folder/"recovery.json")
        assert result["item"] == item and result["config"] == config
        return dict(result, mass_kg=.1, files={"case.json":"a","K1_native_201.json":"b"}), None

    monkeypatch.setattr(run, "_read_episode", read)
    stub = Stub()
    exp = experiment(stub) if use_model else None
    run.run(args, experiment=exp)
    assert stub.calls == (3 if use_model else 0)
    plan = run.load(root/"schedule.json")
    assert len(plan["episodes"]) == 4
    assert plan["config"]["execution"] == "fresh_kit_per_episode"
    summary = run.load(root/"recovery_summary.json")
    assert summary["metrics"]["matched_seeds"] == 0
    assert summary["metrics"]["excluded_seeds"] == [201]
    markers = [run.load(root/f"item_{i:04d}"/"process.json") for i in range(4)]
    assert {r["parent_pid"] for r in markers} == {os.getpid()}
    assert len({r["pid"] for r in markers}) == 4
    with pytest.raises(FileExistsError):
        run.run(args, experiment=exp)
    run.save_json(root/"item_0001"/"process.json", markers[0])
    with pytest.raises(ValueError, match="separate Isaac"):
        run.verify(root, experiment=exp)


def test_child_refuses_stale_output_and_missing_model_channel(tmp_path):
    config = dict(execution="fresh_kit_per_episode", model={})
    run.save_json(tmp_path/"schedule.json", dict(config=config, episodes=[{}]))
    args = [str(tmp_path)]*3+["0"]
    with pytest.raises(ValueError, match="Invalid isolated"):
        isolated.main(args)
    (tmp_path/"item_0000").mkdir()
    with pytest.raises(ValueError, match="existing output"):
        isolated.main(args+["--fd","99999"])


def test_single_image_shapes_and_generation_boundary_without_ambench_learn(tmp_path):
    events = []

    class Batch(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    class Processor:
        image_processor = SimpleNamespace(patch_size=14)

        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            assert kwargs == dict(local_files_only=True)
            return cls()

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == dict(tokenize=False, add_generation_prompt=True)
            assert messages == [dict(role="user", content=[dict(type="image"), dict(type="text",text="question")])]
            return "formatted"

        def __call__(self, text, images, return_tensors):
            assert text == ["formatted"] and images == ["wrist"] and return_tensors == "pt"
            return Batch(input_ids=np.array([[1, 2, 3]]), image_grid_thw=np.array([[1, 14, 18]]))

        def batch_decode(self, data, skip_special_tokens):
            assert skip_special_tokens and data.tolist() == [[4, 5]]
            return ["translate"]

    class Qwen:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            assert kwargs == dict(local_files_only=True, torch_dtype="fp32")
            return cls()

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

        def generate(self, max_new_tokens, do_sample, **inputs):
            assert max_new_tokens == 12 and do_sample is False
            events.append("query")
            return np.array([[1, 2, 3, 4, 5]])

    torch = SimpleNamespace(inference_mode=nullcontext, float32="fp32")
    transformers = SimpleNamespace(AutoProcessor=Processor, Qwen3VLForConditionalGeneration=Qwen)
    model = worker._SingleImage(tmp_path, torch, transformers)
    assert model._ask("wrist", "question", tokens=12) == ("translate", (252, 196))
    assert events == ["query"]


@pytest.mark.parametrize("index", [None, 2])
def test_physics_dispatch_keeps_shared_mode_and_selects_exactly_one_isolated_episode(tmp_path, monkeypatch, index):
    from ambench_harness.x650 import arc_nmpc, isaac_import, isaac_plant
    calls = []
    monkeypatch.setattr(sys, "argv", ["fixture"])
    app = SimpleNamespace(close=lambda exit_code: calls.append(("closed", exit_code)))
    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(
        AppLauncher=lambda **kwargs: SimpleNamespace(app=app)))
    monkeypatch.setattr(arc_nmpc, "open_solver", lambda path, native: native)
    monkeypatch.setattr(isaac_import, "convert", lambda model, directory: directory)
    monkeypatch.setattr(run.workcell, "compose", lambda case, folder: (folder, {}))
    monkeypatch.setattr(run.l1, "start_position", lambda *_: np.zeros(3))
    plant = SimpleNamespace(stock_mass=lambda: .2, close=lambda: None,
                            reset_table=lambda *_: calls.append("reset"))
    monkeypatch.setattr(isaac_plant, "IsaacPlant", lambda *args, **kwargs: plant)
    controller = SimpleNamespace(save=lambda folder: dict(interface="native"))
    monkeypatch.setattr(run, "FlightControl", lambda *args, **kwargs: SimpleNamespace(controller=controller))
    def fly(plant, control, case, home, folder, condition, agent, video, *, experiment):
        calls.append((folder.name, condition, agent))
        return dict(excluded="no_grasp")
    monkeypatch.setattr(run, "_fly", fly)
    monkeypatch.setattr(run, "_summary", lambda *args: calls.append("summary"))
    schedule = [dict(seed=201, condition=c, agent=a)
                for c in run.protocol.CONDITIONS for a in run.protocol.AGENTS]
    run._physics(tmp_path, tmp_path/"kit", tmp_path/"solver", run._config("cpu", True, False),
                 schedule, None, index=index)
    assert calls[-1] == ("closed", 0)
    if index is None:
        assert calls.count("reset") == 3 and calls.count("summary") == 1
        assert len(list(tmp_path.glob("item_*/recovery.json"))) == 4
        assert not list(tmp_path.glob("item_*/process.json"))
    else:
        assert calls[:-1] == [("item_0002", "short", "continue")]
        assert list(tmp_path.glob("item_*/recovery.json")) == [tmp_path/"item_0002"/"recovery.json"]
        assert "process.json" in run.load(tmp_path/"item_0002"/"recovery.json")["files"]
