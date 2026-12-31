"""One independent model call per admitted grasp image. Save all replies before scoring.

The RGB-only model worker is separate from the simulator and all judges.
A click, its predicted depth region and physical grasp are different metrics.
"""
import argparse
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import grasp_stage as stage, grasp_stage_audit as audit
from ambench_harness.x650 import point_object, side_plan, tabletop_wire as wire
from scripts import x650_grasp_stage as entry, x650_parallel as parallel, x650_pointing as questions


PROTOCOL = "x650-admitted-rgb-single-point"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _source(root, plan, slot):
    job, seed, i = (slot[k] for k in ("job","seed","index"))
    label = f"{job}-{seed}"
    parent = (root/f"expert-{i}"/label if label in plan.get("wall_starts", {}) else
              audit.expert_folder(root, label, plan))
    path = parent/f"input_{i}.npz"
    require(slot["status"] == "accepted" and path.is_file() and not path.is_symlink()
            and digest(path) == slot["sha256"], "Changed or unqualified exposure")
    rgb = questions._rgb(path)
    record = dict(key=f"{label}-{i}", prompt=questions.PROMPT.format(target=questions.TARGETS[job][i-1]),
                  rgb_sha256=sha256(rgb.tobytes()).hexdigest(), source_sha256=slot["sha256"])
    return path, record, rgb


def _sources():
    paths = [Path(f) for f in (__file__, questions.__file__, point_object.__file__,
             point_object.point_region.__file__, wire.__file__)]
    return {p.name:digest(p) for p in paths}


def validate(file, root, plan, slots):
    """Rebind every answer to exactly one validated exposure and instruction."""
    batch = audit.read(file)
    require(isinstance(batch.get("checkpoint"), str) and batch["checkpoint"]
            and isinstance(batch.get("config_sha256"), str)
            and len(batch["config_sha256"]) == 64
            and all(c in "0123456789abcdef" for c in batch["config_sha256"])
            and batch["protocol"] == PROTOCOL and batch["sources"] == _sources()
            and batch["plan_sha256"] == digest(root/"plan.json") and plan["mode"] == "prepare"
            and len(slots) == len(batch["rows"]) == plan["planned"],
            "Incompatible source or incomplete response batch")
    bound = {}
    for request, slot in zip(batch["rows"], slots, strict=True):
        _, expected, _ = _source(root, plan, slot)
        require(request["question"] == expected and set(request) == {"question", "answer"},
                "Mismatched image or instruction")
        response = request["answer"]
        require(set(response) == {"raw", "checkpoint", "config_sha256", "transformers", "torch",
                                  "load_s", "inference_s", "device", "dtype", "decoding", "max_tokens"}
                and all(isinstance(response[k], str) and response[k]
                        for k in ("torch", "transformers", "device"))
                and all(type(response[k]) in (int, float) and math.isfinite(response[k]) and response[k] >= 0
                        for k in ("load_s", "inference_s"))
                and isinstance(response["raw"], str) and len(response["raw"]) <= 4096 and
                response["checkpoint"] == batch["checkpoint"] and
                response["config_sha256"] == batch["config_sha256"] and
                response["decoding"] == "greedy" and response["dtype"] == "bfloat16" and
                response["max_tokens"] == 56 and 0 < response["inference_s"] < float("inf"),
                "Mismatched model or decoding setup")
        require(expected["key"] not in bound, "Duplicate response")
        bound[expected["key"]] = dict(rgb_sha256=expected["rgb_sha256"], raw=response["raw"])
    return bound


def run(root, plan, slots, checkpoint, gpu_index, output):
    inputs = [_source(root, plan, slot)[1:] for slot in slots]
    # Reorder by image bytes only. No trial name, command path, seed, or index
    # enters the model worker. Equal images are still separate calls.
    indices = sorted(range(len(inputs)), key=lambda i: inputs[i][0]["rgb_sha256"])
    messages = [(inputs[i][0]["prompt"], inputs[i][1]) for i in indices]
    ram, _, free, cards = parallel.resources(output)
    device, available = cards[gpu_index]
    require(available >= 19500 and ram >= 20 and free >= 8, "Insufficient model resources")
    print("Model exposures", len(messages), flush=True)
    answers = wire.batch_ground(messages, checkpoint, device)
    by_index = dict(zip(indices, answers, strict=True))
    rows = [dict(question=q, answer=by_index[i]) for i,(q, _) in enumerate(inputs)]
    requests = dict(protocol=PROTOCOL, sources=_sources(), plan_sha256=digest(root/"plan.json"),
                    checkpoint=checkpoint.name, config_sha256=digest(checkpoint/"config.json"),
                    gpu_index=gpu_index, rows=rows)
    questions._write(output/"responses.json", requests)


def _measure(frame, truth, raw):
    sensor, receipt = point_object.predict(frame, raw, 2*side_plan.OPEN)
    xy = receipt["pixel"]
    predicted = sensor["mask"]
    size = np.count_nonzero(predicted | truth)
    require(size > 0 and truth.any(), "Missing judge mask")
    return dict(**receipt, hit=bool(xy is not None and truth[xy[1],xy[0]]),
                iou=float(np.count_nonzero(predicted & truth)/size))


def score(root, plan, slots, output):
    answers = validate(output/"responses.json", root, plan, slots)
    rows = []
    for slot in slots:
        path, q, _ = _source(root, plan, slot)
        packet = stage.load_packet(path, slot["sha256"])
        camera = {k:packet[k] for k in ("depth", "rgb", "K", "camera_to_world")}
        truth = packet["mask"].astype(bool)
        raw = answers[q["key"]]["raw"]
        rows.append(dict(key=q["key"], job=slot["job"], seed=slot["seed"], index=slot["index"],
                         vlm=_measure(camera, truth, raw), center=_measure(camera, truth, "[500,500]")))
    totals = []
    for job in [*plan["jobs"], "all"]:
        selected = [r for r in rows if job in ("all",r["job"])]
        for method in ("vlm","center"):
            group = [r[method] for r in selected]
            totals.append(dict(job=job, method=method, observed=len(group),
                               replies=sum(r["status"] == "point" for r in group),
                               hit=sum(r["hit"] for r in group),
                               proposed=sum(r["pixels"] > 0 for r in group),
                               iou50=sum(r["iou"] >= .5 for r in group),
                               mean_iou=sum(r["iou"] for r in group)/len(group)))
    return dict(mode="offline_rgb_grounding", protocol=PROTOCOL, totals=totals, rows=rows,
                response_sha256=digest(output/"responses.json"))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=["run", "verify"])
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--model-gpu", type=int)
    args = cli.parse_args(argv)
    root, output = args.input.resolve(), args.output.resolve()
    plan = audit.read(root/"plan.json")
    require(plan["mode"] == "prepare" and not output.is_relative_to(root)
            and not root.is_relative_to(output), "Expected an independent source directory")
    admitted = entry.verify(root)
    require(admitted["ready"], "Incomplete expert inputs")
    if args.action == "run":
        if args.model is None or args.model_gpu is None:
            cli.error("Provide a dedicated model GPU and a local checkpoint")
        output.mkdir(exist_ok=False)
        with (output/"model.lock").open("x") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(root, plan, admitted["slots"], args.model.resolve(), args.model_gpu, output)
    result = score(root, plan, admitted["slots"], output)
    if args.action == "run":
        questions._write(output/"pointing.json", result)
    else:
        require(result == audit.read(output/"pointing.json"), "Stored scores changed")
    print(json.dumps(result["totals"][-2:], indent=2))


if __name__ == "__main__":
    main()
