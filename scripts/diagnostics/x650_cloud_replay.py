"""Check first-exposure pose proposals and reference sweeps on archived wrist frames.

No physics, ground-truth grasp, contact score, retry, or simulated continuation.
Each available exposure is a separate fixed input including later targets.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ambench_harness.x650 import benchmark as protocol
from ambench_harness.x650 import cloud_execution, side_plan, side_policy, side_stages
from ambench_harness.x650.model import X650Model


def _first(path, index, top):
    if not top:
        return path / f"wrist_{index+1}.npz"
    initial = path / "wrist_initial.npz"
    return initial if initial.exists() else path / "wrist.npz"


def _audit_source(folder, reference):
    """Explain a shortened recording only with independently verified original evidence.

    Original outcomes belong to the input ledger, never to the proposal policy.
    A missing exposure alone cannot prove that a target was never reached.
    """
    case = json.loads((reference / "case.json").read_text())
    job, seed = case["job"], case["seed"]
    root = folder.parent
    with protocol.audit_context("geometry") as batch:
        plan = batch._manifest(root)
        if folder.name != f"{job}-{seed}" or job not in plan["jobs"] or seed not in plan["seeds"]:
            raise ValueError("Wrong source episode")
        checked = batch._inspect(root, plan, job, seed)
        if not checked["verified"]:
            raise ValueError(f"Unverified source {folder.name}: {checked.get('error')}")
        top = batch.top_entry(job)
        for name in (["case.json"] if top else ["case.json", "scene.json"]):
            if (folder/name).read_bytes() != (reference/name).read_bytes():
                raise ValueError(f"Source does not match replay input: {name}")
        if top:
            return [dict(file=_first(folder, 0, True))]
        with protocol.scene(job, "geometry"), np.load(folder/"states.npz", allow_pickle=False) as data:
            stages = side_stages._manifest(folder, case, json.loads((folder/"scene.json").read_text()),
                                           dict(data), checked["score"],
                                           json.loads((folder/"observations.json").read_text()))
    slots = []
    for item in stages:
        if item["observations"]:
            slots.append(dict(file=folder/item["observations"][0]["file"]))
            continue
        if item["grasp_status"] != "not_entered" or checked["success"]:
            raise ValueError("Missing exposure for a reached target")
        last = next((s for s in reversed(stages[:len(slots)]) if s["observations"]), None)
        slots.append(dict(file=None, source_outcome=checked["outcome"],
                          last_observed_index=last["index"] if last else None,
                          reason=(last["observations"][-1]["refusal"] if last else None) or checked["outcome"]))
    return slots


def _resolve(file, slot):
    if slot is None:
        if not file.is_file():
            raise ValueError(f"Missing exposure {file}. Supply --evidence to verify a possible early stop.")
        return file
    source = slot["file"]
    if source is None:
        if file.exists():
            raise ValueError(f"Unexpected exposure for an unreached target: {file}")
        return None
    if file.name == source.name and file.is_file() and file.read_bytes() != source.read_bytes():
        raise ValueError(f"Exposure differs from original: {file}")
    # Prefer the verified first frame, even if only a later view was copied.
    return source


def replay(model, frames, reference, method, *, slots=None):
    case = json.loads((reference / "case.json").read_text())
    job, seed = case["job"], case["seed"]
    if frames.name != f"{job}-{seed}" or reference.name != frames.name:
        raise ValueError("Inconsistent trial identity")
    selector = protocol.SELECTORS[method]
    top = job in ("K1", "A1")
    report = None if top else json.loads((reference / "scene.json").read_text())
    count = 1 if top else len(protocol.high_lamp.targets(case) if job in protocol.LAMPS else side_plan.targets(case))
    if slots is not None and len(slots) != count:
        raise ValueError("Inconsistent number of source targets")
    with protocol.installed(), protocol.scene(job, method):
        for index in range(count):
            slot = slots[index] if slots is not None else None
            file = _resolve(_first(frames, index, top), slot)
            row = dict(job=job, seed=seed, target_index=index+1, method=method,
                       input=file.name if file else None, **protocol._labels(method))
            if file is None:
                yield dict(row, status="not_entered", **{k:v for k,v in slot.items() if k != "file"})
                continue
            record = {}
            with np.load(file, allow_pickle=False) as frame:
                if top:
                    _, decision, reason = cloud_execution.top(
                        model, frame, np.array(case["base_init_m"]), selector)
                else:
                    def observe(i, name, second):
                        if i != index or second or record:
                            raise ValueError("Unexpected exposure")
                        return frame, record

                    _, reason = side_policy.cycle(model, case, report, index, selector,
                                                   lambda route: None, observe)
                    decision = record.get("decision")
            row.update(sha256=sha256(file.read_bytes()).hexdigest(),
                       status="refused" if reason else "proposed", reason=reason)
            if decision is not None:
                row.update(center_m=decision["center"].tolist(), yaw_rad=decision["yaw"],
                           width_m=decision["width"], diagnostics=decision["diagnostics"])
            yield row


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--input", type=Path, required=True, help="Tree of JOB-SEED folders")
    cli.add_argument("--reference", type=Path, help="Matching tree of scene/case files if stored separately")
    cli.add_argument("--evidence", type=Path, help="Original geometry tree for any shortened recordings")
    cli.add_argument("--output", type=Path, required=True, help="New JSON Lines file")
    cli.add_argument("--seeds", nargs="+", type=int)
    cli.add_argument("--methods", choices=protocol.VERSIONS, nargs="+", default=list(protocol.VERSIONS))
    args = cli.parse_args(argv)
    model = X650Model("tilt")
    refs = args.reference or args.input
    cases = sorted(refs.rglob("case.json"))
    if not cases:
        cli.error("Missing case.json files")
    seen = set()
    counts = {method: Counter() for method in args.methods}
    with args.output.open("x") as stream:
        for case in cases:
            folder = case.parent
            if args.seeds and int(folder.name.split("-")[-1]) not in args.seeds:
                continue
            relative = folder.relative_to(refs)
            original = args.evidence / relative if args.evidence else folder
            slots = _audit_source(original, folder) if (original/"result.json").is_file() else None
            for method in args.methods:
                for row in replay(model, args.input / relative, folder, method, slots=slots):
                    key = tuple(row[k] for k in ("job", "seed", "target_index", "method"))
                    if key in seen:
                        raise ValueError("Duplicate exposure")
                    seen.add(key)
                    counts[method][row["status"]] += 1
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    print(*key, row["status"], row.get("reason") or "", flush=True)
    if not seen:
        cli.error("No matching exposures")
    for method, group in counts.items():
        print(method, "planned", group.total(), "observed", group["proposed"] + group["refused"],
              "not_entered", group["not_entered"], "proposed", group["proposed"], "refused", group["refused"])


if __name__ == "__main__":
    main()
