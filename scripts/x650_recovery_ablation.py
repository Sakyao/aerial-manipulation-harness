"""Offline paired K1 skill-choice ablation. No simulator, private files, or physical scores."""
import argparse
import base64
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from ambench_harness.x650 import recover_vlm as vlm


PROTOCOL = "x650-k1-offline-public-c0-factorial-v1"
ARMS = ("C3", "C3_threshold", "C3_preview", "C4", "C4_gray")
RULE = ("Prefer a final horizontal error within 50 mm. "
        "Among choices within that margin prefer less movement.")
CONDITIONS = ("nominal", "short")
EXPECTED = ("continue", "translate")
CONTRASTS = {
    "preview_without_rule": ("C3", "C3_preview"),
    "preview_with_rule": ("C3_threshold", "C4"),
    "rule_without_preview": ("C3", "C3_threshold"),
    "rule_with_preview": ("C3_preview", "C4"),
    "real_rgb_vs_gray": ("C4_gray", "C4"),
    "combined": ("C3", "C4"),
}


def _require(test, message):
    if not test:
        raise ValueError(message)


def _save(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, allow_nan=False, ensure_ascii=False, indent=2)
        stream.write("\n")


def _request(packet, arm):
    """Only alter the preview paragraph, its single preference line or the RGB raster."""
    _require(arm in ARMS, "Unknown arm")
    use_preview = arm in ("C3_preview", "C4", "C4_gray")
    message, shift, size = vlm._request(packet, "preview" if use_preview else "harness")
    lines = message["prompt"].split("\n")
    _require(lines.count(RULE) == int(use_preview), "Existing C3/C4 preference line has changed")
    if arm == "C3_threshold":
        lines.insert(-1, RULE)
    elif arm == "C3_preview":
        lines.remove(RULE)
    elif arm == "C4_gray":
        message["rgb_png"] = vlm.p._png(np.full((size[1], size[0], 3), 128, np.uint8))
    message["prompt"] = "\n".join(lines)
    return message, shift, size


def _receipt(packet, arm, query, response, info):
    message, shift, size = query
    # Reuse the original strict answer parser, including unexecutable translations.
    receipt = vlm._receipt(info, arm, packet, message, shift, size, response)
    receipt["protocol"] = PROTOCOL
    receipt["source_rgb_sha256"] = receipt.pop("rgb_sha256")
    with Image.open(io.BytesIO(base64.b64decode(message["rgb_png"], validate=True))) as im:
        _require(im.mode == "RGB" and im.size == size, "Invalid model pixels")
        receipt["sent_rgb_pixels_sha256"] = sha256(im.tobytes()).hexdigest()
    return receipt


def _packets(paths, expected=None):
    _require(paths and len(paths) % 2 == 0 and (expected is None or len(paths) == 2*expected),
             "Supply one nominal and one short C0 packet per pair")
    packets = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        vlm._check_public(data)
        packets.append(data)
    seen = {vlm._fingerprint(p) for p in packets}
    _require(len(seen) == len(paths), "Repeated public packet")
    return packets


def _registered(paths, expected=None):
    _require(paths and len(paths) % 2 == 0 and (expected is None or len(paths) == 2*expected),
             "Expected one nominal and one short C0 slot per registered pair")
    present = []
    complete = []
    for i in range(0, len(paths), 2):
        pair = paths[i:i+2]
        present.append([p is not None and p != Path("-") for p in pair])
        if all(present[-1]):
            complete.extend(pair)
    _require(complete, "No complete public C0 pair")
    return _packets(complete), present


def _plan(packets, present):
    # Balance prompt order within each condition. No dependence on measured error, response or score.
    pairs = len(packets)//2
    _require(len(packets) == 2*pairs and type(present) is list and all(type(r) is list and len(r) == 2
             and all(type(x) is bool for x in r) for r in present)
             and sum(all(r) for r in present) == pairs and pairs > 0, "Invalid registration")
    eligible = [i for i,r in enumerate(present, 1) if all(r)]
    questions = []
    order = sorted(range(2*pairs), key=lambda i: sha256(f"{PROTOCOL}-{i}".encode()).digest())
    for i in order:
        offset = (i//2 + 2*(i % 2)) % len(ARMS)
        questions.extend(dict(packet=i, arm=a) for a in ARMS[offset:]+ARMS[:offset])
    return dict(protocol=PROTOCOL, physical_execution=False, paired_conditions=list(CONDITIONS),
                slots_present=present, included_rows=eligible,
                excluded_rows=[i for i,r in enumerate(present, 1) if not all(r)],
                pair_count=pairs, public_sha256=[vlm._fingerprint(p) for p in packets],
                questions=questions)


def _check_lock(lock, plan):
    if lock is not None:
        _require(vlm._fingerprint(vlm.runner.load(lock)) == vlm._fingerprint(plan),
                 "Source list, packet or schedule differs from the locked plan")


def _contrast(left, right):
    wins = sum(not a and b for a,b in zip(left, right))
    losses = sum(a and not b for a,b in zip(left, right))
    return dict(n=len(left), gained=wins, lost=losses, delta=(wins-losses)/len(left))


def _score(rows, plan):
    summary, correctness = {}, {}
    for index, label in enumerate(CONDITIONS):
        arm_scores, correct = {}, {}
        cases = rows[index::2]
        for arm in ARMS:
            answers = [r[arm] for r in cases]
            correct[arm] = [x["valid"] and x["choice"] == EXPECTED[index] for x in answers]
            choices = Counter(x["choice"] if x["valid"] else "invalid" for x in answers)
            arm_scores[arm] = dict(correct=sum(correct[arm]), **{k: choices[k] for k in (*EXPECTED, "invalid")})
        correctness[label] = correct
        summary[label] = dict(n=len(cases), expected=EXPECTED[index], arms=arm_scores,
                              contrasts={k: _contrast(correct[a], correct[b]) for k,(a,b) in CONTRASTS.items()})
        summary[label]["preview_rule_interaction"] = (
            summary[label]["contrasts"]["preview_with_rule"]["delta"]
            - summary[label]["contrasts"]["preview_without_rule"]["delta"])
    both = {arm: [a and b for a,b in zip(correctness["nominal"][arm], correctness["short"][arm])]
            for arm in ARMS}
    summary["both_correct"] = dict(n=len(rows)//2, arms={k:sum(v) for k,v in both.items()},
                                 contrasts={k: _contrast(both[a], both[b]) for k,(a,b) in CONTRASTS.items()})
    flips = {}
    for k,(a,b) in CONTRASTS.items():
        valid = [r for r in rows if r[a]["valid"] and r[b]["valid"]]
        flips[k] = dict(before=a, after=b, both_valid=len(valid),
                        changed_choice=sum(r[a]["choice"] != r[b]["choice"] for r in valid),
                        validity_changed=sum(r[a]["valid"] != r[b]["valid"] for r in rows))
    return dict(physical_execution=False, protocol=PROTOCOL, packets=len(rows),
                plan_sha256=vlm._fingerprint(plan), receipts_sha256=vlm._fingerprint(rows),
                registered_pairs=len(plan["slots_present"]), included_rows=plan["included_rows"],
                excluded_rows=plan["excluded_rows"],
                questions=len(rows)*len(ARMS), by_condition=summary, paired_choices=flips)


def verify(root, *, originals=None, lock=None):
    """Regenerate every question from public pixels and telemetry. Never start a model on replay."""
    archive = vlm.runner.load(root/"plan.json")
    n = archive["pair_count"]
    _require(type(n) is int and n > 0, "Invalid pair count")
    sources = [root/f"packet_{i:03d}.json" for i in range(2*n)]
    packets = _packets(sources)
    plan = _plan(packets, archive["slots_present"])
    _check_lock(lock, plan)
    info = vlm.validate_info(archive["model"])
    _require(vlm._fingerprint(archive) == vlm._fingerprint(dict(plan, model=info)), "Modified input or schedule")
    if originals is not None:
        _require(_plan(*_registered(originals)) == plan, "C0 source paths do not match archive")
    rows = [{} for _ in packets]
    names = [root/f"answer_{k:04d}.json" for k in range(len(plan["questions"]))]
    _require(set(root.glob("packet_*.json")) == set(sources) and set(root.glob("answer_*.json")) == set(names),
             "Missing or extra archived input or answer")
    for path, q in zip(names, plan["questions"]):
        record = vlm.runner.load(path)
        i, arm = q["packet"], q["arm"]
        query = _request(packets[i], arm)
        replay = _receipt(packets[i], arm, query, record["response"], info)
        _require(vlm._fingerprint(record) == vlm._fingerprint(replay), f"{path.name} mismatch")
        rows[i][arm] = replay
    for answers in rows:
        _require(len({tuple(a["response"]["model_px"]) for a in answers.values()}) == 1,
                 "Changed image preprocessing across arms")
    summary = _score(rows, plan)
    _require(vlm._fingerprint(summary) == vlm._fingerprint(vlm.runner.load(root/"summary.json")),
             "Summary mismatch")
    return summary


def offline(root, packets, present, worker):
    info = vlm.validate_info(worker.info)
    plan = _plan(packets, present)
    root.mkdir(parents=True, exist_ok=False)
    _save(root/"plan.json", dict(plan, model=info))
    for i, packet in enumerate(packets):
        _save(root/f"packet_{i:03d}.json", packet)
    rows = [{} for _ in packets]
    for k, q in enumerate(plan["questions"]):
        i, arm = q["packet"], q["arm"]
        query = _request(packets[i], arm)
        response = worker.ask(query[0])
        receipt = _receipt(packets[i], arm, query, response, info)
        _save(root/f"answer_{k:04d}.json", receipt)
        rows[i][arm] = receipt
        print(f"offline {k+1}/{len(plan['questions'])}", flush=True)
    _save(root/"summary.json", _score(rows, plan))
    return verify(root)


def _paths(args):
    if args.pairs is None:
        return args.public
    paths = []
    for line in args.pairs.read_text(encoding="utf-8").splitlines():
        pair = line.split("\t")
        _require(len(pair) == 2 and all(pair), "Use two tab-separated public paths per line, without header")
        paths.extend(args.pairs.parent/p if p != "-" else None for p in pair)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("plan", "offline", "verify"):
        sub = commands.add_parser(name)
        files = sub.add_mutually_exclusive_group(required=name != "verify")
        files.add_argument("--pairs", type=Path, help="TSV: nominal C0 then short C0 per line. '-' marks missing")
        files.add_argument("--public", type=Path, nargs="+", help="C0 paths: nominal short, nominal short, ...")
        if name == "verify":
            sub.add_argument("--input", type=Path, required=True)
        else:
            sub.add_argument("--expected-pairs", type=int, default=10)
        if name != "plan":
            sub.add_argument("--lock", type=Path, help="Check against JSON from the plan subcommand")
        if name == "offline":
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--model-python", default=sys.executable)
            sub.add_argument("--model", type=Path, default=vlm.MODEL)
            sub.add_argument("--threads", type=int, default=10)
    args = parser.parse_args(argv)
    paths = _paths(args)
    if args.mode == "verify":
        report = verify(args.input, originals=paths, lock=args.lock)
    else:
        packets, present = _registered(paths, args.expected_pairs)
        if args.mode == "plan":
            report = _plan(packets, present)
        else:
            _check_lock(args.lock, _plan(packets, present))
            if args.output.exists() or args.threads < 1 or not (args.model/"config.json").is_file():
                parser.error("Use a new output directory, a local Qwen3-VL checkpoint and positive thread count")
            with vlm.Worker(args.model_python, args.model, args.threads) as worker:
                report = offline(args.output, packets, present, worker)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
