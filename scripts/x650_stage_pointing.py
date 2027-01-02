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
import shutil

import numpy as np

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import grasp_stage as stage, grasp_stage_audit as audit
from ambench_harness.x650 import point_object, side_plan, surface_region, tabletop_wire as wire
from ambench_harness.x650.evaluation import localization
from scripts import x650_grasp_stage as entry, x650_parallel as parallel, x650_pointing as questions


PROTOCOL = "x650-admitted-rgb-close-point"

# Public object names for the isolated close-up task. A robot should not
# need to see the room, a support, or other unrequested parts of the scene.
TARGETS = {
    "K1": ("the food can",),
    "K2": ("the food can",),
    "K3": ("the food can",),
    "A1": ("a ripe yellow lemon",),
    "A2": ("a ripe yellow lemon",),
    "A3": ("a ripe yellow lemon",)*3,
    "I1": ("the light bulb",),
    "I2": ("the light bulb",),
    "I3": ("the light bulb",)*2,
}
PROMPT = ("Point to the center of {target} in this close-up wrist camera image. "
          "The view may be rotated. Ignore the robot fingers. "
          "Use integer image coordinates from 0 to 1000, origin at the top left. "
          "Reply only [x,y]. If the object is absent, reply NOT_VISIBLE.")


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
    record = dict(key=f"{label}-{i}", prompt=PROMPT.format(target=TARGETS[job][i-1]),
                  rgb_sha256=sha256(rgb.tobytes()).hexdigest(), source_sha256=slot["sha256"])
    return path, record, rgb


def _sources():
    paths = [Path(f) for f in (__file__, questions.__file__, point_object.__file__,
             point_object.point_region.__file__, wire.__file__, surface_region.__file__, localization.__file__)]
    return {p.name:digest(p) for p in paths}


def replay_receipt(original, response_hash):
    """Bind a new parser to a complete frozen batch without restamping any model output."""
    responses, scores = original/"responses.json", original/"pointing.json"
    require(responses.is_file() and scores.is_file() and not responses.is_symlink()
            and not scores.is_symlink() and response_hash == digest(responses),
            "Expected original unmodified responses")
    prior, batch = audit.read(scores), audit.read(responses)
    require(prior["mode"] == "offline_rgb_grounding" and prior["protocol"] == PROTOCOL
            and prior["response_sha256"] == response_hash
            and len(prior["rows"]) == len(batch["rows"]) > 0
            and all(r["vlm"]["raw"] == q["answer"]["raw"] and r["key"] == q["question"]["key"]
                    for r, q in zip(prior["rows"], batch["rows"], strict=True)),
            "Original score not bound to frozen responses")
    return dict(mode="frozen_response_replay", original=str(original.resolve()),
                response_sha256=response_hash, original_score_sha256=digest(scores),
                scoring_sources=_sources(), additional_model_calls=0)


def _check_sources(file, batch):
    path = file.with_name("replay.json")
    current = _sources()
    if not path.exists():
        return current == batch["sources"]
    record = audit.read(path)
    original = Path(record["original"])
    # Inference code and the archived inputs must still match. Only the parser
    # and reporting program may differ, and the source bytes must stay available.
    changed = {"point_object.py", Path(__file__).name}
    return (file.parent.resolve() != original.resolve() and not path.is_symlink()
            and not file.is_symlink() and set(batch["sources"]) == set(current)
            and all(batch["sources"][k] == current[k] for k in current.keys()-changed)
            and record == replay_receipt(original, digest(file)))


def validate(file, root, plan, slots):
    """Rebind every answer to exactly one validated exposure and instruction."""
    batch = audit.read(file)
    require(isinstance(batch.get("checkpoint"), str) and batch["checkpoint"]
            and isinstance(batch.get("config_sha256"), str)
            and len(batch["config_sha256"]) == 64
            and all(c in "0123456789abcdef" for c in batch["config_sha256"])
            and batch["protocol"] == PROTOCOL and _check_sources(file, batch)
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
    surface, _ = surface_region.predict(frame, raw, 2*side_plan.OPEN)
    # Both region tools consume exactly the frozen public answer. The judge
    # mask enters only after both predictions have been computed.
    errors = {method: localization.surface_error(frame["depth"], frame["K"], mask, truth)
              for method, mask in (("pointed", predicted), ("surface", surface["mask"]))}
    return dict(**receipt, localization=errors, hit=bool(xy is not None and truth[xy[1],xy[0]]),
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
    cli.add_argument("action", choices=["run", "verify", "replay"])
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--model-gpu", type=int)
    cli.add_argument("--original", type=Path, help="Frozen pointing directory for parser replay")
    cli.add_argument("--response-sha256", help="Pre-registered hash of the original responses.json")
    args = cli.parse_args(argv)
    root, output = args.input.resolve(), args.output.resolve()
    plan = audit.read(root/"plan.json")
    require(plan["mode"] == "prepare" and not output.is_relative_to(root)
            and not root.is_relative_to(output), "Expected an independent source directory")
    admitted = entry.verify(root)
    require(admitted["ready"], "Incomplete expert inputs")
    if args.action != "replay" and (args.original is not None or args.response_sha256 is not None):
        cli.error("Only replay can take a frozen source")
    if args.action == "replay":
        if not args.original or not args.response_sha256 or args.model or args.model_gpu is not None:
            cli.error("Provide the original directory and response digest only, no model")
        original = args.original.resolve()
        require(not original.is_relative_to(output) and not output.is_relative_to(original),
                "Keep replay and original separate")
        receipt = replay_receipt(original, args.response_sha256)
        output.mkdir(exist_ok=False)
        shutil.copyfile(original/"responses.json", output/"responses.json")
        questions._write(output/"replay.json", receipt)
    elif args.action == "run":
        if args.model is None or args.model_gpu is None:
            cli.error("Provide a dedicated model GPU and a local checkpoint")
        output.mkdir(exist_ok=False)
        with (output/"model.lock").open("x") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(root, plan, admitted["slots"], args.model.resolve(), args.model_gpu, output)
    result = score(root, plan, admitted["slots"], output)
    if args.action in ("run", "replay"):
        questions._write(output/"pointing.json", result)
    else:
        require(result == audit.read(output/"pointing.json"), "Stored scores changed")
    print(json.dumps(result["totals"][-2:], indent=2))


if __name__ == "__main__":
    main()
