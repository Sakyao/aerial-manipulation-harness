"""Synthetic RGB archives and scripted answers only. No actual model or simulation."""
import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from scripts import x650_pointing as point


@pytest.mark.parametrize("raw,expected", [
    ("[0,1000]", ("point", [0, 383])),
    (" [ 1000, 0 ]\n", ("point", [383, 0])),
    ("[500,500]", ("point", [192, 192])),
    ("NOT_VISIBLE", ("not_visible", None)),
    ("[500,500] or [500,400]", ("invalid", None)),
    ("[1001,0]", ("invalid", None)),
    ("[-1,0]", ("invalid", None)),
    ("[true,200]", ("invalid", None)),
    ("[0.5,0.5]", ("invalid", None)),
    ("I cannot see it", ("invalid", None)),
])
def test_point_syntax_and_pixel_convention(raw, expected):
    assert point._parse(raw, 384, 384) == expected


def _archive(path, *, visible=True, second=False):
    rgb = np.full((384, 384, 3), 255 if second else 7, np.uint8)
    mask = np.zeros((384, 384), bool)
    mask[192, 192] = visible
    np.savez_compressed(path, rgb=rgb, mask=mask, depth=np.full(mask.shape, 1234.5),
                        camera_to_world=np.eye(4), private_label="must stay private")


@pytest.fixture
def matrix(tmp_path, monkeypatch):
    # Each task represented. Two held-out slots, an invalid fruit start,
    # one physically empty mask and two episodes with second exposures.
    monkeypatch.setattr(point.benchmark, "SEEDS", (901,))
    grid = tuple((job, 901) for job in point.benchmark.JOBS)
    monkeypatch.setattr(point.benchmark, "GRID", grid)
    source = tmp_path / "server"
    folders = [source/"one", source/"two"]
    templates = []
    for job, seed in grid:
        shard = int(job.startswith("I"))
        folder = folders[shard] / f"{job}-{seed}"
        folder.mkdir(parents=True)
        targets = len(point.TARGETS[job])
        actual = {"K3": 0, "A3": 2}.get(job, targets)
        spans = []
        for i in range(1, actual+1):
            second = i == 1 and job in ("K1", "A3")
            spans.append(dict(views=2 if second else 1, invalid_start=job == "A2"))
            if point.benchmark.batch.top_entry(job):
                filename = "wrist_initial.npz" if second else "wrist.npz"
                if second:
                    _archive(folder / "wrist.npz", second=True)
            else:
                filename = f"wrist_{i}.npz"
                if second:
                    _archive(folder / f"wrist_{i}_second.npz", second=True)
            _archive(folder / filename, visible=job != "A1")
        templates.append(dict(job=job, seed=seed, spans=spans, targets=targets, status="verified",
                              shard=shard, name=folder.name))

    def collect(inputs, roots, partial, digests):
        assert len(inputs) == 2 and not partial
        for path in inputs:
            digests[str(path)] = Path(path).name
        return [dict(r, directory=str(Path(inputs[r["shard"]])/r["name"])) for r in templates]

    monkeypatch.setattr(point.benchmark, "collect", collect)
    model = tmp_path / point.MODEL.name
    model.mkdir()
    (model/"config.json").write_text("{}")
    root = tmp_path/"diagnostic"
    calls = []

    class Worker:
        def __init__(self, python, checkpoint, threads):
            assert checkpoint == model and threads == 12 and python == "model-python"
            self.info = dict(model=model.name, **{"class": "Qwen3VLForConditionalGeneration"},
                             torch="mock", transformers="mock", device="cpu", dtype="torch.float32",
                             generation="greedy", max_new_tokens=12, threads=threads,
                             config_sha256="0"*64, startup_s=.5)

        def __enter__(self):
            assert not calls
            calls.append("open")
            return self

        def ask(self, request):
            assert set(request) == {"prompt", "rgb_png"}
            with Image.open(io.BytesIO(base64.b64decode(request["rgb_png"], validate=True))) as im:
                assert im.mode == "RGB" and not im.info and im.format == "PNG"
                assert np.all(np.asarray(im) == 7)  # No overlays. Never take a second exposure.
            prompt = request["prompt"]
            assert all(x not in prompt for x in (*point.benchmark.JOBS, "901", ".npz", "mask", "/World/"))
            assert "private_label" not in prompt and "must stay private" not in prompt
            assert "depth" not in prompt and "1234.5" not in prompt
            calls.append(prompt)
            raw = {"the loose yellow lemon": "NOT_VISIBLE", "the meat can on the shelf": "invalid answer",
                   "the old lamp": "[0,0]"}
            return dict(raw=next((v for k, v in raw.items() if k in prompt), "[500,500]"),
                        inference_s=.25, model_px=[384, 384])

        def __exit__(self, *exc):
            calls.append("closed")

    original = point._judge

    def judge(*args):
        assert calls[-1] == "closed"
        return original(*args)

    monkeypatch.setattr(point, "_judge", judge)
    monkeypatch.setattr(point, "Worker", Worker)
    args = SimpleNamespace(model=model, model_python="model-python", threads=12, output=root, input=folders)
    return args, calls, templates


def test_all_requested_first_observations_one_load_and_relocated_replay(matrix, monkeypatch):
    args, calls, _ = matrix
    data = point.run(args)
    assert calls[0] == "open" and calls[-1] == "closed" and len(calls) == 12
    assert sum("the old lamp" in p for p in calls) == 2
    assert sum("replacement lamp" in p for p in calls) == 2
    assert data["unobserved"] == [dict(job="K3", seed=901, target_index=1),
                                  dict(job="A3", seed=901, target_index=3)]
    counts = data["totals"]
    assert (counts["observed"], counts["valid"], counts["points"], counts["hits"]) == (10, 9, 8, 6)
    assert counts["point_coverage"] == .8 and counts["observation_coverage"] == pytest.approx(10/12)
    assert counts["not_visible_empty_mask"] == 1 and counts["nonempty_masks"] == 9
    assert data["by_job"]["K3"]["hit_per_observation"] is None
    assert data["by_job"]["K2"]["hit_per_observation"] == 0.
    assert data["by_job"]["I3"]["hits"] == 1
    source = args.input[0].parent
    moved = source.rename(source.with_name("mac"))
    monkeypatch.setattr(point, "Worker", lambda *a: pytest.fail("replay attempted inference"))
    assert point.verify(args.output, [(source, moved)]) == data


@pytest.mark.parametrize("edit", ["rgb", "mask", "prompt", "answer", "missing", "summary"])
def test_replay_rejects_altered_sources_or_predictions(matrix, edit):
    args, _, _ = matrix
    point.run(args)
    root = args.output
    if edit in ("rgb", "mask"):
        file = args.input[0] / "K1-901" / "wrist_initial.npz"
        with np.load(file, allow_pickle=False) as z:
            images = dict(z)
        images[edit][0, 0] = 1
        np.savez_compressed(file, **images)
    elif edit == "summary":
        (root/"report.json").write_text("{}")
    else:
        file = root/"answers"/"0000.json"
        if edit == "missing":
            file.rename(root/"other.json")
        else:
            row = json.loads(file.read_text())
            if edit == "prompt":
                row["prompt"] += "extra"
            else:
                row["response"]["raw"] = "[123,123]"
            file.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        point.verify(root)


def test_incomplete_matrix_never_runs_predictions(matrix):
    args, calls, rows = matrix
    rows.pop()
    with pytest.raises(ValueError, match="Incomplete"):
        point.run(args)
    assert not calls and not args.output.exists()
