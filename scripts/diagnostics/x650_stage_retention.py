"""Read-only industrial extraction diagnostics on independent grasp flights.

An I3 prefix is expert evidence, not another scored attempt. Only the target
declared in the audited trial is counted. No delivery score is produced.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import (
    benchmark, check_l1, grasp_safety, grasp_stage as stage,
    grasp_stage_audit as replay, high_lamp, high_score, wrist_geometry,
)
from ambench_harness.x650.model import X650Model
from scripts.diagnostics.x650_retention_audit import trace

METHODS = ("stable", "midpoint", "pointed", "segmented", "surface")


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def index_report(plan, report, method, seeds):
    """Refuse partial coverage or duplicate selections, even if the caller sliced the report."""
    _need(method in METHODS and seeds and len(set(seeds)) == len(seeds)
          and all(type(i) is int and i >= 0 for i in seeds), "Invalid request")
    _need(plan["mode"] == report["mode"] == "run" and report["ready"] is True
          and not report["issues"] and plan["methods"] == [method]
          and plan["identities"] == {method: stage.METHODS[method]}
          and sorted(plan["seeds"]) == sorted(seeds)
          and set(high_lamp.ORDERS) <= set(plan["jobs"]), "Wrong or unfinished flight plan")
    required = {(job, seed, index)
                for job, names in high_lamp.ORDERS.items()
                for seed in seeds for index in range(1, len(names)+1)}
    cells = [tuple(c) for c in plan["cells"]]
    expected = {(f"{method}-{i}", j, s) for j, s, i in required}
    actual = [c for c in cells if c[1] in high_lamp.ORDERS]
    _need(len(actual) == len(expected) and set(actual) == expected, "Incorrect plan cells")
    slots = [r for r in report["slots"] if r["job"] in high_lamp.ORDERS]
    by_id = {(r["job"], r["seed"], r["index"]): r for r in slots}
    _need(len(slots) == len(required) and set(by_id) == required, "Missing or duplicate slot")
    for (job, seed, index), r in by_id.items():
        _need(r["method"] == method and r["status"] == "scored" and r["observed"] is True
              and r["mismatch"] is None and type(r["grasped"]) is bool
              and r["sha256"] == plan["hashes"][f"{job}-{seed}"][index-1],
              "Wrong source or unfinished slot")
    return by_id


def sleeve_overlap(tcp, body, pad_z):
    """Projected intersection along local jaw Z, not a force/contact witness.

    The X-oriented SleeveContact in high_lamp.build has centre -3 mm and
    length 44 mm. Project its centreline onto the moving gripper width.
    """
    p, r = high_score._pose(body, len(body))
    tool, wrist = high_score._pose(tcp, len(body))
    local = wrist.inv().apply(p-tool)[:, 2]
    axis = (wrist.inv()*r).as_matrix()[:, 2, 0]
    lo = local - .003*axis - .022*np.abs(axis)
    hi = local - .003*axis + .022*np.abs(axis)
    return np.maximum(0., np.minimum(hi, pad_z[1])-np.maximum(lo, pad_z[0]))


def selected_cycle(data, index):
    cycles = np.asarray(data["cycle"])
    _need(cycles.ndim == 1 and len(cycles) == len(data["t"]) and len(cycles) > 1
          and cycles[0] == 0 and cycles[-1] == index-1
          and np.isin(np.diff(cycles), (0, 1)).all(), "Split or wrong cycle")
    ix = np.flatnonzero(cycles == index-1)
    _need(len(ix) > 1, "Missing selected cycle")
    return ix


def inspect(root, method, plan_sha, key, slot, opening, pad_z):
    job, seed, index = key
    folder = root/f"{method}-{index}"/f"{job}-{seed}"
    receipt = replay.read(folder/"exit.json")
    _need(receipt["returncode"] == 0 and receipt["plan_sha256"] == plan_sha
          and receipt["files"] == replay.evidence_files(folder), "Changed evidence")
    case, scene, result, decision = [replay.read(folder/(k+".json"))
                                     for k in ("case", "scene", "result", "decision")]
    _need((result["job"], result["seed"], result["target"]) == key
          and case["job"] == job and case["seed"] == seed and result["stage"] == "grasp"
          and result["engine"] == "isaac_lab_physx" and result["controller"] == "arc_nmpc"
          and result["method"] == stage.METHODS[method] and result["retries"] == 0
          and result["outcome"] == "scored", "Wrong trial")
    target = high_lamp.ORDERS[job][index-1]
    entry = result["entries"][-1]
    _need(entry["index"] == index and entry["name"] == slot["name"] == "/World/"+target
          and entry["source_sha256"] == slot["sha256"] and entry["mismatch"] is None
          and entry["sha256"] == digest(folder/f"input_{index}.npz"), "Wrong selected exposure")
    data = stage.load_packet(folder/"states.npz")
    ix = selected_cycle(data, index)
    with benchmark.installed(), benchmark.scene(job, "geometry"):
        score = replay._replay_score(folder, case, scene, data)
        check_l1._match("original verdict", result["physical_judge"], score)
        held = stage.stage_verdict(case, index-1, score)
    issued = not bool(decision.get("refusal"))
    _need(held is slot["grasped"] is result["grasped"] and (not held or issued),
          "Wrong selected verdict")
    old = target == "old_lamp"
    series = {k: data[k][ix] for k in ("t", "tcp", "fingers", target)}
    row = trace(series["t"], series["tcp"], series[target], series["fingers"],
                opening, case["seat" if old else "supply"],
                [-1., 0., 0.] if old else [0., 0., 1.], case["width_m"])
    overlap = None
    if row["co_motion"]:
        _need(issued, "Extraction without a command")
        window = (series["t"] >= row["closed_s"]) & (series["t"] <= row["extracted_s"])
        overlap = 1000*float(sleeve_overlap(series["tcp"][window], series[target][window], pad_z).min())
    return dict(method=method, job=job, seed=seed, index=index, part=target,
                issued=issued, grasp=held, failure=slot["failure"],
                input_sha256=slot["sha256"], states_sha256=receipt["files"]["states.npz"],
                minimum_axial_overlap_mm=overlap, **row)


def audit(root, method, seeds):
    plan, report = (replay.read(root/p) for p in ("plan.json", "report.json"))
    slots = index_report(plan, report, method, seeds)
    plan_sha = digest(root/"plan.json")
    model = X650Model("tilt")
    pad_z = grasp_safety.capture_region(wrist_geometry.calibrated_hand(model))[:, 2]
    rows = [inspect(root, method, plan_sha, key, slots[key], model.opening(0.), pad_z)
            for key in sorted(slots)]
    summary = []
    for job, targets in high_lamp.ORDERS.items():
        for target in targets:
            group = [r for r in rows if r["job"] == job and r["part"] == target]
            moved = [r for r in group if r["co_motion"]]
            offsets = [r["offset_at_closure_mm"] for r in moved]
            overlap = [r["minimum_axial_overlap_mm"] for r in moved]
            summary.append(dict(method=method, job=job, part=target, n=len(group),
                issued=sum(r["issued"] for r in group), grasp=sum(r["grasp"] for r in group),
                co_motion=len(moved), motion_without_credit=sum(not r["grasp"] for r in moved),
                outside_pose=sum(r["diagnosis"] == "axial_offset_outside_pose" for r in moved),
                held_without_motion=sum(r["grasp"] and not r["co_motion"] for r in group),
                median_offset_mm=float(np.median(offsets)) if offsets else None,
                minimum_axial_overlap_mm=min(overlap, default=None)))
    return dict(kind="offline_stage_motion_diagnostic", changed_scores=False,
                plan_sha256=plan_sha, source_plan_sha256=plan["source_plan_sha256"],
                rows=rows, summary=summary)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--method", choices=METHODS, required=True)
    cli.add_argument("--seed", nargs="+", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args(argv)
    result = audit(a.input, a.method, a.seed)
    serialized = json.dumps(result, indent=2, allow_nan=False)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/"diagnostic.json").write_text(serialized+"\n")
    for name in ("summary", "rows"):
        rows = result[name]
        with (a.output/(name+".tsv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    print(a.output/"summary.tsv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
