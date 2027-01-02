"""Fabricated packet/transport checks, never reported as robot successes."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import (
    horizontal_trial as front, side_plan, tabletop_trial as top,
    visual_harness as agent,
)
from ambench_harness.x650.model import X650Model
from scripts import x650_visual_harness as run


@pytest.fixture(scope="module")
def model():
    return X650Model("tilt")


def camera(model, *, vertical=False):
    arm = top.skills.ARM if vertical else side_plan.posture(model)[1]
    fk = model.fk(arm=arm)
    return dict(rgb=np.zeros((384, 384, 3), np.uint8), depth=np.ones((384, 384), np.float32),
                K=np.diag([300., 300., 1.]), camera_to_world=fk["wrist_camera_optical_link"].copy())


@pytest.mark.parametrize("raw,vert,skill,reason", [
    ("A", False, "front_transfer", None), (" A\n", True, "overhead_transfer", None),
    ("B", False, "guided_transfer", None), ("B", True, "stop", "incompatible_wrist_posture"),
    ("X", False, "stop", "declined_selection"), ("A or B", False, "stop", "invalid_selection"),
    ("", True, "stop", "invalid_selection"), ("a", False, "stop", "invalid_selection")])
def test_selector_uses_only_rgb_instruction_and_gravity(model, raw, vert, skill, reason):
    calls = []
    def ask(label, prompt, rgb):
        assert label == "selection" and prompt == agent.prompt("Carry the item.")
        calls.append(rgb)
        return raw
    frame = camera(model, vertical=vert)
    selected = agent.select(model, "Carry the item.", frame, ask)
    assert selected["skill"] == skill and selected["reason"] == reason
    assert len(calls) == 1 and np.array_equal(calls[0], frame["rgb"])
    assert selected["rgb_sha256"] == sha256(frame["rgb"].tobytes()).hexdigest()
    frame["camera_to_world"][:3, 3] = [11., -17., 3.]
    frame["camera_to_world"][:3, :3] = (Rotation.from_euler("z", 2.).as_matrix() @
                                              frame["camera_to_world"][:3, :3])
    assert selected == agent.select(model, "Carry the item.", frame, ask)


@pytest.mark.parametrize("k", ["seed", "instruction", "actors", "target", "reward", "mask", "job", "id"])
def test_not_even_ignored_private_fields(model, k):
    with pytest.raises(ValueError, match="Unexpected sensor"):
        agent.select(model, "Carry.", dict(camera(model), **{k:1}), pytest.fail)


def test_intermediate_pitch_declines(model):
    packet = camera(model)
    packet["camera_to_world"][:3, :3] = (Rotation.from_euler("y", .55).as_matrix()
                                              @ packet["camera_to_world"][:3, :3])
    result = agent.select(model, "Carry.", packet, lambda *a:"A")
    assert result["reason"] == "incompatible_wrist_posture"


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected fallback, inference or actuator call")


@pytest.mark.parametrize("raw,expected", [("A", "inventory"), ("B", "survey"), ("X", None),
                                          ("B, then A", None)])
def test_shared_first_image_no_score_or_correction(model, raw, expected):
    requests = []
    views = []
    packet = dict(camera(model), tcp=np.array([.2, .3, .1]))
    def get(kind, tick):
        views.append((kind, tick))
        return packet
    def ask(label, prompt, image):
        requests.append(label)
        assert image.tobytes() == packet["rgb"].tobytes()
        return raw if label == "selection" else "[]"
    def tool(req, image):
        assert req["kind"] == expected and req["raw"] == "[]" and image is packet
        assert set(req) <= {"kind", "raw", "allow_slide"}
        return dict(skill="stop", reason="no_items"), {}
    events, ticks, starts = agent.front(
        model, "Take it out.", get, ask, forbidden, forbidden, forbidden,
        open_tool=tool if raw == "A" else forbidden, guide_tool=tool if raw == "B" else forbidden)
    assert ticks == 0 and not starts and len(events) == 1
    assert views == [("overview", 0)] and events[0]["selection"]["raw"] == raw
    assert len(requests) == 1+int(expected is not None)
    # Only after the actions are finished do distinct scene judges see the result.
    for job in ("K2", "K3", "A2", "A3", "I1", "I2", "I3"):
        with front.shelf.work_orders():
            case = front.side_trial.make_case(job, 2710)
        score = front._after_selection(case, {}, {}, events, ticks, starts)
        assert not score["success"] and score["model_calls"] == len(requests)
        assert score["entered"] == score["attempts"] == 0


def test_decline_never_grounded_or_retried(model):
    events, submitted, mask = top._protocol(
        run.TOP, lambda *a:camera(model, vertical=True), lambda:np.zeros(3),
        forbidden, forbidden, forbidden,
        selector=lambda frame:agent.select(model, "Collect.", frame, lambda *args:"X"))
    assert not submitted and mask is None and events[0]["selection"]["reason"] == "declined_selection"
    assert not top._score({}, {}, {}, events, submitted)["success"]


def test_budget_and_prompt_neutrality():
    assert len(run.cells(run.JOBS, [3])) == 9
    for params in [(["K1"]*2,[3]), (["K4"],[2]), (run.JOBS, [1,1]),
                   (run.JOBS, list(range(10))), ([],[1]), (run.JOBS,[True])]:
        with pytest.raises(ValueError):
            run.cells(*params)
    for prompt in (agent.prompt("Execute."), agent.inventory_prompt("Execute.")):
        assert all(job not in prompt for job in run.JOBS)
    assert 'bin_y,"pull"' not in agent.inventory_prompt("Execute.")
    assert len(run._sources()) > 30


def answer():
    return dict(checkpoint="vision", config_sha256="a"*64, dtype="bfloat16", decoding="greedy",
                max_tokens=56, inference_s=.3, raw="A")


def test_one_frame_stream_counts_duplicated_requests_and_detects_tampering(tmp_path, model):
    # Temporary socket path must fit the macOS sockaddr_un limit.
    frame = camera(model, vertical=True)
    plan = dict(cells=run.cells(["A1", "K1"], [8]), model_budget=12,
                model="/tmp/vision", model_config_sha256="a"*64)
    asked = []
    def model_call(prompt, rgb):
        asked.append((prompt, rgb.shape))
        return answer()
    with run.process.broker(tmp_path, model_call, plan["model_budget"], parent="/tmp", handler=run.Handler):
        for cell in plan["cells"]:
            root = run.parallel.folder(tmp_path, cell)
            root.mkdir(parents=True)
            item = run.selection(root, "Collect.", True)(frame)
            assert item["skill"] == "overhead_transfer"
            assert run.selection(root, "Collect.", False)(frame) == item
            with pytest.raises(ValueError, match="Mismatched"):
                run.selection(root, "Different!", False)(frame)
    assert asked == [(agent.prompt("Collect."), (384,384,3))]*2
    assert run.audit_calls(tmp_path, plan) == 2
    record = tmp_path/"reply-0001.json"
    obj = run.read(record)
    record.write_text(json.dumps(dict(obj, raw="B")))
    with pytest.raises(ValueError, match="differ"):
        run.audit_calls(tmp_path, plan)
    record.unlink()
    with pytest.raises(ValueError, match="differ"):
        run.audit_calls(tmp_path, plan)


def test_agent_dry_run_is_one_registered_grid_without_results(tmp_path, capsys):
    model = tmp_path/"checkpoint"
    model.mkdir()
    (model/"config.json").write_text("{}")
    out = tmp_path/"flight"
    argv = ["run", "--dry-run", "--model", str(model), "--output", str(out),
            "--kit-roots", str(tmp_path/"kit"), "--gpu", "0", "--model-gpu", "1",
            "--arc-solver", str(tmp_path/"arc"), "--seed", "2700"]
    assert run.main(argv) == 0 and not out.exists()
    result = json.loads(capsys.readouterr().out)
    assert result["cells"] == run.cells(run.JOBS, [2700])
    assert result["model_budget"] == 54
    assert result["industrial_layout"] == "fixed"
    assert run.main([*argv, "--industrial-layout", "seeded"]) == 0 and not out.exists()
    seeded = json.loads(capsys.readouterr().out)
    assert seeded == dict(result, industrial_layout="seeded")
    assert {"surface_region.py","visual_harness.py","x650_visual_harness.py"} <= result["sources"].keys()
    with pytest.raises(ValueError):
        run.main([*argv, "--model-gpu", "0"])


def test_swapped_model_starts_once_without_repeating_failed_flights(tmp_path, monkeypatch, capsys):
    model = tmp_path/"model"
    model.mkdir()
    (model/"config.json").write_text("{}")
    root = tmp_path/"run"
    argv = ["run", "--seed", "23", "--gpu", "0", "2", "--model-gpu", "3",
            "--arc-solver", str(tmp_path/"solver"), "--model", str(model), "--output", str(root),
            "--kit-roots", str(tmp_path/"kit"), "--allow-model-swap"]
    (tmp_path/"solver").mkdir()
    assert run.main([*argv, "--dry-run"]) == 0 and not root.exists()
    planned = json.loads(capsys.readouterr().out)
    run.check_assignment(planned)
    assert planned["model_gpu"] == 3 and planned["simulation_gpus"] == [0, 2]

    devices, flights = [], []
    original = run.parallel.admission
    monkeypatch.setattr(run.parallel, "admission", lambda _: original(tmp_path/"leases"))
    monkeypatch.setattr(run.parallel, "resources", lambda _: (
        88, 0, 32, {0:("a", 24000), 1:("b", 24564), 2:("c", 11000), 3:("d", 18883)}))
    monkeypatch.setattr(run.process, "model_process",
                        lambda path, device: nullcontext(devices.append(device)))
    monkeypatch.setattr(run.process, "broker", lambda *a, **kw: nullcontext())

    def schedule(args, cells, **kwargs):
        assert args.model_gpu == 0 and args.gpu == [3, 2]
        flights.append(cells)
        return 1

    monkeypatch.setattr(run.parallel, "schedule", schedule)
    with pytest.raises(ValueError, match="No model slot"):
        run.main(argv[:-1])
    assert not root.exists() and not devices
    with pytest.raises(ValueError, match="lacks valid evidence"):
        run.main(argv)
    assert devices == ["a"] and flights == [planned["cells"]]
    assert not (root/"summary.json").exists()
    actual = json.loads((root/"plan.json").read_text())
    assert actual == dict(planned, model_gpu=0, simulation_gpus=[3, 2])
    run.check_assignment(actual)
    for bad in [dict(allow_model_swap=False), dict(simulation_gpus=[0, 2]),
                dict(model_gpu=1), dict(simulation_gpus=[3, 3]), dict(model_gpu=False)]:
        with pytest.raises(ValueError, match="GPU assignment"):
            run.check_assignment(dict(actual, **bad))
    with original(tmp_path/"leases") as (held, _):
        assert not held
    with pytest.raises(ValueError):
        run.main(argv)
    assert len(flights) == 1
