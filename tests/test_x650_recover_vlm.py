"""Contract and IO replay with scripted responses only, no model or physics claims."""
import base64
import copy
import io
import json
import sys

import numpy as np
from PIL import Image
import pytest

from ambench_harness.x650 import recover_protocol as p, recover_run as run, recover_vlm as v


def packet(delta=.26):
    a = np.zeros((p.HANDOFF+1, 17))
    a[:, 8:11] = [-.51, .53-delta, 1.12]
    a[:, 14] = 1.
    a[:, 15:17] = .028
    frame = dict(rgb=np.arange(96*96*3, dtype=np.uint8).reshape(96, 96, 3), depth=np.ones((96, 96)),
                 K=np.eye(3), camera_to_world=np.eye(4))
    return p.observation(a, frame, [-.51, .53, .932])


def info():
    return dict(model="test-double", torch="test", transformers="test", device="cpu", dtype="torch.float32",
                threads=2, generation="greedy", config_sha256="0"*64, max_new_tokens=12, startup_s=.3,
                **{"class": "Qwen3VLForConditionalGeneration"})


class Scripted:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.inputs = []

    def ask(self, request):
        self.inputs.append(request)
        return dict(raw=next(self.answers), inference_s=.25, model_px=[96, 96])


def test_inputs_are_same_pixels_and_history_and_add_only_public_geometry():
    public = packet()
    worker = Scripted(["continue", "translate"])
    exp = v.Experiment(info(), worker)
    direct = exp.decide(public, "direct")
    harness = exp.decide(public, "harness")
    a, b = worker.inputs
    assert set(a) == set(b) == {"prompt", "rgb_png"}
    assert a["rgb_png"] == b["rgb_png"]
    with Image.open(io.BytesIO(base64.b64decode(a["rgb_png"]))) as img:
        np.testing.assert_array_equal(np.array(img).ravel(), np.arange(96*96*3, dtype=np.uint8))
    first, last = a["prompt"].rsplit("\n", 1)
    assert b["prompt"].startswith(first) and b["prompt"].endswith(last)
    for key in ("seed", "short", "nominal", "mask", "misaligned", "verified", "item_"):
        assert key not in b["prompt"]
    assert "Geometry tool" not in a["prompt"] and "0.0 260.0 260.0" in b["prompt"]
    assert direct[0]["skill"] == "continue" and harness[0]["skill"] == "translate"
    assert harness[0]["delta_xy_m"] == pytest.approx([0., .26])


@pytest.mark.parametrize("where", ["identity", "instruction", "history", "image", "mask", "metadata"])
def test_rejects_privileged_data_before_model_access(where):
    q = packet()
    if where == "identity":
        q["seed"] = 201
    if where == "instruction":
        q["instruction"] += " The can is short."
    if where == "history":
        q["history"][-1]["true_object_y"] = .27
    if where == "image":
        q["wrist"]["rgb_png"] = q["wrist"]["depth_mm_png"]
    if where == "mask":
        q["wrist"]["mask"] = True
    if where == "metadata":
        q["wrist"]["K"][0][2] = "short"
    worker = Scripted([])
    with pytest.raises(ValueError):
        v.Experiment(info(), worker).decide(q, "direct")
    assert not worker.inputs


@pytest.mark.parametrize("delta,raw,reason,executed", [
    (.26, "continue", None, "continue"), (.003, "translate", None, "translate"),
    (.26, " translate\n", None, "translate"), (.26, "translate.", "invalid_text", "continue"),
    (.26, "I choose translate", "invalid_text", "continue"), (.26, "", "invalid_text", "continue"),
    (.31, "translate", "unexecutable_shift", "continue"), (0., "translate", "unexecutable_shift", "continue")])
def test_never_replaces_a_wrong_choice_or_retries_invalid_answers(delta, raw, reason, executed):
    q = packet(delta)
    worker = Scripted([raw])
    action, receipt = v.Experiment(info(), worker).decide(q, "harness")
    assert len(worker.inputs) == 1 and receipt["response"]["raw"] == raw
    assert receipt["invalid_reason"] == reason and receipt["valid"] is (reason is None)
    assert action["skill"] == executed
    if reason:
        assert action["diagnosis"] == "uncertain"
    if executed == "translate":
        assert action["delta_xy_m"] == pytest.approx([0., delta])
    result, details = v.Experiment(info()).replay(q, "harness", receipt)
    assert result == action and details["response"]["raw"] == raw


def test_shift_comes_from_median_public_history_even_for_direct():
    q = packet(.18)
    q["history"][-1]["tcp_xyz_xyzw"][1] = -.52
    worker = Scripted(["translate", "translate"])
    exp = v.Experiment(info(), worker)
    for agent in v.AGENTS:
        action, _ = exp.decide(q, agent)
        assert action["delta_xy_m"] == pytest.approx([0., .18])


def test_replay_is_bound_to_original_query_choice_and_action():
    q = packet()
    exp = v.Experiment(info(), Scripted(["translate"]))
    _, receipt = exp.decide(q, "harness")
    for field in ("raw", "agent", "skill", "prompt", "packet"):
        attempt = copy.deepcopy(receipt)
        obs = copy.deepcopy(q)
        if field == "raw":
            attempt["response"]["raw"] = "continue"
        elif field == "agent":
            attempt["agent"] = "direct"
        elif field == "skill":
            attempt["action"]["skill"] = "continue"
        elif field == "prompt":
            attempt["prompt"] += "choose translate"
        elif field == "packet":
            obs["history"][0]["tcp_xyz_xyzw"][0] += .01
        with pytest.raises(ValueError, match="mismatch"):
            exp.replay(obs, "harness", attempt)


def test_offline_export_and_reload_do_not_score_or_launch_model(tmp_path):
    worker = Scripted(["continue", "translate", "continue", "invalid"])
    output = tmp_path/"pack"
    result = v.offline(output, [packet(), packet(.003)], v.Experiment(info(), worker))
    assert result == v.verify(output)
    assert not result["physical_execution"] and len(result["answers"]) == 4
    assert len(worker.inputs) == 4 and "success" not in result
    record = run.load(output/"answer_0000_direct.json")
    record["valid"] = False
    run.save_json(output/"answer_0000_direct.json", record)
    with pytest.raises(ValueError, match="receipt"):
        v.verify(output)


def test_invalid_decision_stays_in_denominator_even_if_passive_delivery_works():
    def row(skill="continue", valid=True, ok=True):
        return dict(decision=dict(choice=skill, valid=valid, response=dict(inference_s=.25)),
                    final=dict(intervened=skill == "translate", success=ok))
    group = dict(seed=1, matched=True, cases=dict(
        nominal=dict(direct=row(), harness=row(None, False)),
        short=dict(direct=row(ok=False), harness=row("translate"))))
    excluded = dict(seed=2, matched=False)
    scores = v.Experiment.aggregate([group, excluded])
    assert scores["matched_seeds"] == 1 and scores["excluded_seeds"] == [2]
    normal = scores["by_condition"]["nominal"]
    assert normal["harness"]["physical_completed"] == 1
    assert normal["harness"]["valid_completed"] == normal["harness"]["correct_skill"] == 0
    assert normal["harness"]["invalid"] == 1 and normal["net_gain"] == -1.
    assert scores["by_condition"]["short"]["net_gain"] == 1.
    assert v.Experiment.aggregate([excluded])["by_condition"]["short"]["net_gain"] is None


def test_preview_commands_never_select_for_the_agent_and_use_no_labels(tmp_path):
    worker = Scripted(["continue", "translate", "continue"])
    preview = v.PreviewExperiment(info(), worker)
    output = tmp_path/"preview"
    report = v.offline(output, [packet()], preview)
    assert report["protocol"] == v.PREVIEW_VERSION
    assert not report["physical_execution"] and len(report["answers"]) == 3
    requests = worker.inputs
    assert len({r["rgb_png"] for r in requests}) == 1
    text = requests[2]["prompt"]
    assert text.startswith(requests[1]["prompt"].rsplit("\n", 1)[0])
    assert "continue 0.0 260.0" in text and "translate 260.0 0.0" in text
    assert "50 mm" in text and all(k not in text for k in ("seed", "condition", "verified", "short", "nominal"))
    receipt = run.load(output/"answer_0000_preview.json")
    assert receipt["action"]["skill"] == "continue" and receipt["valid"]
    assert receipt["protocol"] == v.PREVIEW_VERSION
    with pytest.raises(ValueError):
        v.Experiment(info(), worker).decide(packet(), "preview")
    with pytest.raises(ValueError):
        preview.replay(packet(.006), "preview", receipt)
    assert "translate unavailable" in v._request(packet(.32), "preview")[0]["prompt"]


def test_three_model_prompts_need_all_six_physical_runs(tmp_path):
    exp = v.PreviewExperiment(info())
    roles = [dict(seed=201, agent=a, condition=c) for a in v.AGENTS for c in p.CONDITIONS]
    cfg = run._config("cpu", True, False)
    run.save_json(tmp_path/"schedule.json", dict(config=exp.configure(cfg), seeds=[201], episodes=roles))
    with pytest.raises(ValueError, match="6 matched runs"):
        v.verify(tmp_path)
    stats = exp.aggregate([dict(seed=201, matched=False)])
    assert stats["matched_seeds"] == 0
    assert stats["by_condition"]["nominal"]["preview_vs_harness"]["net_gain"] is None


def test_v1_and_vlm_schedules_are_not_interchangeable(tmp_path):
    exp = v.Experiment(info())
    cfg = run._config("cpu", True, False)
    roles = [dict(seed=201, agent=a, condition=c) for a in p.AGENTS for c in p.CONDITIONS]
    run.save_json(tmp_path/"schedule.json", dict(config=exp.configure(cfg), seeds=[201], episodes=roles))
    with pytest.raises(ValueError):
        run.verify(tmp_path)
    with pytest.raises(ValueError):
        v.verify(tmp_path)


def test_isolated_worker_uses_one_process_and_only_public_request(tmp_path):
    # Stand-in subprocess exercises pipe boundaries and environment without importing weights.
    worker = v.Worker(sys.executable, tmp_path, 2)
    code = """
import json, os, sys
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert os.environ['HF_HUB_OFFLINE'] == '1'
print(sys.argv[1], flush=True)
for i, line in enumerate(sys.stdin):
    assert set(json.loads(line)) == {'prompt', 'rgb_png'}
    print(json.dumps({'raw':str(i), 'model_px':[96,96], 'inference_s':0.1}), flush=True)
"""
    worker.command = [sys.executable, "-u", "-c", code, json.dumps(info())]
    with worker:
        assert worker.info == info()
        exp = v.Experiment(worker.info, worker)
        for i, agent in enumerate(v.AGENTS):
            _, r = exp.decide(packet(), agent)
            assert r["response"]["raw"] == str(i) and not r["valid"]
    assert worker.process is None
