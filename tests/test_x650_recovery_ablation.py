"""Public-only ablation contract. Scripted decisions have no model or physics evidential value."""
import base64
from collections import Counter
import io
import json

import numpy as np
from PIL import Image
import pytest

from scripts.diagnostics import x650_recovery_ablation as study


def packet(offset):
    p = study.vlm.p
    states = np.zeros((p.HANDOFF+1, 17))
    states[:, 8:11] = [-.51, .53-offset, 1.12]
    states[:, 14] = 1.
    states[:, 15:17] = .028
    frame = dict(rgb=np.full((64, 96, 3), [12, 123, 234], dtype=np.uint8), depth=np.ones((64, 96)),
                 K=np.eye(3), camera_to_world=np.eye(4))
    return p.observation(states, frame, [-.51, .53, .932])


class Scripted:
    info = dict(model="test-double", torch="test", transformers="test", device="cpu", dtype="torch.float32",
                threads=2, generation="greedy", config_sha256="0"*64, max_new_tokens=12, startup_s=.3,
                **{"class":"Qwen3VLForConditionalGeneration"})

    def __init__(self, *args):
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def ask(self, request):
        self.calls.append(request)
        return dict(raw="translate" if study.RULE in request["prompt"] else "?", model_px=[96,64], inference_s=.2)


def test_factorial_has_original_controls_and_gray_changes_pixels_only():
    source = packet(.26)
    prompts = {arm: study._request(source, arm)[0] for arm in study.ARMS}
    assert prompts["C3"] == study.vlm._request(source, "harness")[0]
    assert prompts["C4"] == study.vlm._request(source, "preview")[0]
    for low, high in (("C3", "C3_threshold"), ("C3_preview", "C4")):
        assert prompts[high]["prompt"].replace(study.RULE+"\n", "") == prompts[low]["prompt"]
    for arm in study.ARMS:
        assert ("Skill preview." in prompts[arm]["prompt"]) == (arm in ("C3_preview","C4","C4_gray"))
    assert len({prompts[k]["rgb_png"] for k in study.ARMS[:-1]}) == 1
    assert prompts["C4_gray"]["prompt"] == prompts["C4"]["prompt"]
    with Image.open(io.BytesIO(base64.b64decode(prompts["C4_gray"]["rgb_png"]))) as im:
        assert im.mode == "RGB" and im.size == (96,64) and np.all(np.asarray(im) == 128)


def test_balanced_order_and_no_replacement():
    plan = study._plan([packet(i*.01) for i in range(20)], [[True, True]]*10)
    questions = plan["questions"]
    assert len(questions) == 100
    assert len({(q["packet"], q["arm"]) for q in questions}) == 100
    for field in (0,1):
        for k in range(5):
            assert Counter(q["arm"] for q in questions[k::5] if q["packet"]%2 == field) == dict.fromkeys(study.ARMS, 2)


def test_exclusion_and_blind_worker_and_rebuild(tmp_path, monkeypatch, capsys):
    root = tmp_path/"out"
    files = [tmp_path/f"private_{i}_501.json" for i in range(2)]
    for path, delta in zip(files, (.004, .26)):
        study._save(path, packet(delta))
    reg = tmp_path/"paths.tsv"
    reg.write_text(f"do-not-read.json\t-\n{files[0].name}\t{files[1].name}\n")
    args = ["--pairs", str(reg), "--expected-pairs", "2"]
    study.main(["plan", *args])
    lock = tmp_path/"lock.json"
    lock.write_text(capsys.readouterr().out)
    (tmp_path/"config.json").write_text("{}")
    instances = []

    def make(*args):
        worker = Scripted()
        instances.append(worker)
        return worker

    monkeypatch.setattr(study.vlm, "Worker", make)
    study.main(["offline", *args, "--lock", str(lock), "--output", str(root), "--model", str(tmp_path)])
    assert len(instances) == 1 and len(instances[0].calls) == 10
    for q in instances[0].calls:
        assert set(q) == {"prompt", "rgb_png"}
        assert all(token not in q["prompt"] for token in ("private_", "nominal", "short", "C4", "seed", "501"))
    report = study.verify(root, lock=lock)
    assert report["physical_execution"] is False and report["excluded_rows"] == [1] and report["included_rows"] == [2]
    assert report["by_condition"]["nominal"]["arms"]["C3"]["invalid"] == 1
    assert report["by_condition"]["nominal"]["arms"]["C4"]["translate"] == 1
    assert report["by_condition"]["short"]["contrasts"]["rule_without_preview"]["gained"] == 1
    assert report["by_condition"]["both_correct"]["arms"]["C4"] == 0
    study.main(["verify", "--input", str(root), "--pairs", str(reg)])
    assert len(instances) == 1
    with pytest.raises(ValueError, match="source paths"):
        study.verify(root, originals=[None, None, *reversed(files)])
    with pytest.raises(ValueError, match="locked"):
        study._check_lock(lock, study._plan([packet(.1), packet(.2)], [[True, True]]))
    with pytest.raises(FileExistsError):
        study.offline(root, [packet(.1), packet(.2)], [[True, True]], Scripted())


@pytest.mark.parametrize("change", ["prompt", "sent_rgb_pixels_sha256", "raw", "whitespace", "summary", "schedule", "removed"])
def test_replay_detects_altered_records(tmp_path, change):
    root = tmp_path/"out"
    study.offline(root, [packet(.004), packet(.26)], [[True, True]], Scripted())
    file = root/{"summary":"summary.json", "schedule":"plan.json"}.get(change, "answer_0000.json")
    row = json.loads(file.read_text())
    if change == "removed":
        file.rename(root/"omitted.json")
    else:
        if change == "summary":
            row["physical_execution"] = True
        elif change == "schedule":
            row["questions"].reverse()
        elif change == "raw":
            row["response"]["raw"] = "continue"
        elif change == "whitespace":
            row["response"]["raw"] += " "
        else:
            row[change] = "tampered"
        file.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        study.verify(root)


def test_out_of_range_invalid_answers_and_input_guards(tmp_path):
    p = packet(.31)
    query = study._request(p, "C4")
    rec = study._receipt(p, "C4", query, Scripted().ask(query[0]), Scripted.info)
    assert rec["invalid_reason"] == "unexecutable_shift"
    assert not rec["valid"] and rec["choice"] == "translate"
    path = tmp_path/"public.json"
    study._save(path, p)
    with pytest.raises(ValueError, match="Repeated"):
        study._registered([path,path])
    with pytest.raises(ValueError):
        study._registered([path,None])
    with pytest.raises(ValueError):
        study._registered([path,path], expected=10)
    p["history"][0]["seed"] = 602
    with pytest.raises(ValueError):
        study._request(p, "C3")
