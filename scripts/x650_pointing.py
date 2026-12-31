"""RGB-only pointing diagnostic for the complete frozen X650 main matrix.

run --input SHARD_A SHARD_B --model-python PY_QWEN --output NEW
verify --input NEW [--map-root ORIGINAL LOCAL]
"""
import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

from ambench_harness.x650.recover_vlm_worker import MODEL, Worker, validate_info

if __package__:
    from . import export_x650_benchmark as benchmark
else:
    import export_x650_benchmark as benchmark


PROTOCOL = "x650-first-rgb-point-v1"
TARGETS = {
    "K1": ("the food can on the kitchen island",),
    "K2": ("the meat can on the shelf",),
    "K3": ("the meat can on the shelf",),
    "A1": ("the loose yellow lemon on the sorting table",),
    "A2": ("a ripe yellow lemon on the tree",),
    "A3": ("a ripe yellow lemon on the tree",)*3,
    "I1": ("the old lamp module in the wall socket",),
    "I2": ("the replacement lamp module in the supply rack",),
    "I3": ("the old lamp module in the wall socket", "the replacement lamp module in the supply rack"),
}
PROMPT = ("This is a robot wrist camera image. Point to one visible spot on {target} "
          "where the gripper could grasp it. If the target is not visible, reply only NOT_VISIBLE. "
          "Otherwise reply only [x,y] with two integers from 0 to 1000. "
          "Use 0 at the left edge and 1000 at the right edge for x. "
          "Use 0 at the top edge and 1000 at the bottom edge for y.")


def _write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False, ensure_ascii=False)
        file.write("\n")


def _hash(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _questions(rows):
    """The parent, and only the parent, joins task slots and recorded files."""
    if [(r["job"], r["seed"]) for r in rows] != list(benchmark.GRID):
        raise ValueError("Incomplete or reordered frozen matrix")
    questions, missing = [], []
    for row in rows:
        job, seed, spans = row["job"], row["seed"], row["spans"]
        folder = Path(row["directory"])
        if (row["status"] != "verified" or not len(spans) <= row["targets"] == len(TARGETS[job])
                or folder.name != f"{job}-{seed}"):
            raise ValueError("Unverified episode or inconsistent target count")
        # Include an actual image even if adjudication later found an invalid start.
        for index, target in enumerate(TARGETS[job], 1):
            key = dict(job=job, seed=seed, target_index=index)
            if index > len(spans):
                missing.append(key)
                continue
            views = spans[index-1]["views"]
            if views not in (1, 2):
                raise ValueError("Unexpected number of observations")
            if benchmark.batch.top_entry(job):
                filename = "wrist_initial.npz" if views == 2 else "wrist.npz"
            else:
                filename = f"wrist_{index}.npz"
            path = folder / filename
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Missing or linked first view: {path}")
            questions.append((dict(key, file=filename, prompt=PROMPT.format(target=target)), path))
    if not questions:
        raise ValueError("No actual wrist views")
    return questions, missing


def _rgb(path):
    # The archive name, raw NPZ, depth, mask, camera pose and metadata stay here.
    with np.load(path, allow_pickle=False) as data:
        rgb = data["rgb"]
    if rgb.dtype != np.uint8 or rgb.shape != (384, 384, 3):
        raise ValueError("Expected an unmodified 384 by 384 RGB wrist image")
    return rgb


def _request(prompt, rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return dict(prompt=prompt, rgb_png=base64.b64encode(stream.getvalue()).decode("ascii"))


def _parse(raw, width, height):
    text = raw.strip()
    if text == "NOT_VISIBLE":
        return "not_visible", None
    match = re.fullmatch(r"\[\s*(0|[1-9][0-9]{0,3})\s*,\s*(0|[1-9][0-9]{0,3})\s*\]", text)
    if match:
        x, y = map(int, match.groups())
        if x <= 1000 and y <= 1000:
            # Nearest original pixel, half ties towards the larger index.
            return "point", [(x*(width-1)+500)//1000, (y*(height-1)+500)//1000]
    return "invalid", None


def _receipt(question, rgb, response):
    if (set(response) != {"raw", "inference_s", "model_px"} or not isinstance(response["raw"], str)
            or type(response["inference_s"]) not in (int, float) or not 0 < response["inference_s"] < float("inf")
            or len(response["model_px"]) != 2 or response["model_px"][0] != response["model_px"][1]
            or not all(type(v) is int and v > 0 for v in response["model_px"])):
        raise ValueError("Malformed model response")
    return dict(question, rgb_sha256=sha256(rgb.tobytes()).hexdigest(),
                source_px=list(rgb.shape[1::-1]), response=response)


def _judge(question, path, saved):
    rgb = _rgb(path)
    receipt = _receipt(question, rgb, saved["response"])
    if _hash(receipt) != _hash(saved):
        raise ValueError("Question, original RGB or receipt changed")
    with np.load(path, allow_pickle=False) as data:
        mask = data["mask"]
    if mask.dtype != bool or mask.shape != rgb.shape[:2]:
        raise ValueError("Invalid instance mask")
    answer, pixel = _parse(receipt["response"]["raw"], *receipt["source_px"])
    hit = pixel is not None and bool(mask[pixel[1], pixel[0]])
    return dict(receipt, answer=answer, pixel_xy=pixel, hit=hit, mask_pixels=int(mask.sum()),
                mask_sha256=sha256(mask.tobytes()).hexdigest())


def _metrics(items, planned):
    def rate(num, den):
        return num/den if den else None

    n = len(items)
    visible = sum(r["mask_pixels"] > 0 for r in items)
    points = sum(r["answer"] == "point" for r in items)
    hidden = sum(r["answer"] == "not_visible" for r in items)
    hits = sum(r["hit"] for r in items)
    return dict(planned=planned, observed=n, unobserved=planned-n, observation_coverage=rate(n, planned),
                nonempty_masks=visible, points=points, not_visible=hidden, invalid=n-points-hidden,
                valid=points+hidden, valid_rate=rate(points+hidden, n), point_coverage=rate(points, n),
                not_visible_empty_mask=sum(r["answer"] == "not_visible" and not r["mask_pixels"] for r in items),
                hits=hits, hit_per_observation=rate(hits, n), hit_given_point=rate(hits, points),
                hit_given_nonempty_mask=rate(hits, visible),
                inference_s=sum(r["response"]["inference_s"] for r in items))


def _score(root, plan, questions, missing):
    answers = root / "answers"
    paths = [answers/f"{i:04d}.json" for i in range(len(questions))]
    if set(answers.glob("*.json")) != set(paths):
        raise ValueError("Missing or extra predictions")
    rows = [_judge(q, path, benchmark._load(answer)) for (q, path), answer in zip(questions, paths)]
    by_job = {}
    for job in benchmark.JOBS:
        selected = [r for r in rows if r["job"] == job]
        by_job[job] = _metrics(selected, len(benchmark.SEEDS)*len(TARGETS[job]))
    return dict(protocol=PROTOCOL, plan_sha256=_hash(plan), physical_execution=False,
                totals=_metrics(rows, len(rows)+len(missing)), by_job=by_job,
                unobserved=missing, predictions=rows)


def _sources(inputs, roots=()):
    digests = {}
    rows = benchmark.collect(inputs, roots, partial=False, digests=digests)
    questions, missing = _questions(rows)
    return questions, missing, list(digests.values())


def _model(info):
    if validate_info(info)["model"] != MODEL.name:
        raise ValueError("Expected Qwen3-VL-8B-Instruct")
    return info


def run(args):
    root = args.output.resolve()
    if root.exists() or args.threads < 1 or not (args.model / "config.json").is_file():
        raise ValueError("Provide a new output, a local checkpoint and positive CPU thread count")
    inputs = [str(p.resolve()) for p in args.input]
    questions, missing, digests = _sources(inputs)
    root.mkdir(parents=True, exist_ok=False)
    (root/"answers").mkdir()
    print("Verified active matrix. First observations:", len(questions), "unreached:", len(missing), flush=True)
    # No source path or benchmark metadata is passed in the worker command or messages.
    with Worker(args.model_python, args.model, args.threads) as worker:
        plan = dict(protocol=PROTOCOL, model=_model(worker.info), inputs=inputs, audit_sha256=digests)
        _write(root/"plan.json", plan)
        for i, (question, path) in enumerate(questions):
            rgb = _rgb(path)
            response = worker.ask(_request(question["prompt"], rgb))
            _write(root/"answers"/f"{i:04d}.json", _receipt(question, rgb, response))
            print(i+1, "/", len(questions), "seconds", round(response["inference_s"], 3), flush=True)
    # Never use any hit or earlier prediction in a subsequent prompt.
    report = _score(root, plan, questions, missing)
    _write(root/"report.json", report)
    return report


def verify(root, roots=()):
    plan = benchmark._load(root/"plan.json")
    if plan["protocol"] != PROTOCOL:
        raise ValueError("Unexpected visual diagnostic")
    _model(plan["model"])
    inputs = [benchmark._mapped(p, roots) for p in plan["inputs"]]
    questions, missing, digests = _sources(inputs, roots)
    if plan["audit_sha256"] != digests:
        raise ValueError("Original audit changed")
    report = _score(root, plan, questions, missing)
    if _hash(report) != _hash(benchmark._load(root/"report.json")):
        raise ValueError("Recorded predictions, masks or metrics changed")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest="mode", required=True)
    launch = subs.add_parser("run")
    launch.add_argument("--input", type=Path, nargs="+", action="extend", required=True)
    launch.add_argument("--output", type=Path, required=True)
    launch.add_argument("--model", type=Path, default=MODEL)
    launch.add_argument("--model-python", default=sys.executable)
    launch.add_argument("--threads", type=int, default=12)
    replay = subs.add_parser("verify")
    replay.add_argument("--input", type=Path, required=True)
    replay.add_argument("--map-root", type=Path, nargs=2, action="append", default=[], metavar=("OLD", "LOCAL"))
    args = parser.parse_args(argv)
    if args.mode == "run":
        report = run(args)
    else:
        roots = [(old, new.resolve()) for old, new in args.map_root]
        if len(set(old for old, _ in roots)) != len(roots) or not all(old.is_absolute() for old, _ in roots):
            parser.error("Expected unique absolute source roots")
        roots.sort(key=lambda pair: -len(pair[0].parts))
        report = verify(args.input, roots)
    print(json.dumps(dict(totals=report["totals"], by_job=report["by_job"]), indent=2))


if __name__ == "__main__":
    main()
