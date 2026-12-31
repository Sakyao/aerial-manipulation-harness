"""Paired transfer audit. Never infer an outcome for unflown targets.

Read a geometry or midpoint tree produced by x650_parallel. Compare archived
and current verdicts on the recorded side trajectories without executing Kit.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ambench_harness.tools.gripper import JAW_STOP_MARGIN_M
from ambench_harness.unified import missions
from ambench_harness.x650 import side_score
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.search import calibrated_hand


def _read(path):
    return json.loads(path.read_bytes())


def _require(test, why):
    if not test:
        raise ValueError(why)


def carried(data, report, index, target):
    """Kinematic evidence only. Opening time and gap alone do not certify contact."""
    take = data["cycle"] == index
    ids = np.flatnonzero(take & np.isin(data["phase"], ["carry", "lower"]))
    if not len(ids):
        return dict(carry_ticks=0)
    grip = data["fingers"][ids].sum(axis=1)
    tcp = data["tcp"][ids]
    pose = data[side_score.path_key(target)][ids]
    xyz = side_score._center(report, target, pose)
    rel = Rotation.from_quat(tcp[:, 3:]).inv().apply(xyz-tcp[:, :3])
    drift = np.linalg.norm(rel-rel[0], axis=1)
    limit = calibrated_hand(X650Model("tilt")).open_width-JAW_STOP_MARGIN_M
    return dict(carry_ticks=len(ids), min_joint_mm=round(float(grip.min()*1000), 5),
                max_joint_mm=round(float(grip.max()*1000), 5),
                open_limit_mm=round(1000*limit, 5), at_open_ticks=int(np.sum(grip >= limit)),
                peak_relative_mm=round(float(1000*drift.max()), 5))


def replay(root, job, seed):
    label = f"{job}-{seed}"
    folder = root/label/label
    audit = _read(folder.parent/"audit.json")
    verdict, = audit["jobs"][job]
    case, scene, raw = [_read(folder/(key+".json")) for key in ("case", "scene", "result")]
    _require(audit["verified"] and audit["checked"] == audit["planned"] == 1 and verdict["verified"]
             and verdict["seed"] == seed and verdict["outcome"] == raw["outcome"]
             and case["job"] == job and case["seed"] == seed and raw["retries"] == 0,
             "Invalid archived trial "+label)
    with np.load(folder/"states.npz", allow_pickle=False) as pack:
        data = dict(pack)
    refusal = raw["detail"] if raw["outcome"] == "no_grasp" else None
    trial = side_score.score(case, scene, data, at_boundary=True, refusal=refusal)
    scheduled = raw["required"]
    count = int(data["cycle"][-1])+1
    _require(len(trial["cycles"]) == len(raw["cycles"]) == count and
             trial["required"] == scheduled and count <= scheduled, "Unexpected cycle count")
    observations = _read(folder/"observations.json")
    _require(len(observations) == count, "Expected one exposure per target")
    with (folder/"states.npz").open("rb") as stream:
        receipt = hashlib.file_digest(stream, "sha256").hexdigest()
    for i, (before, after) in enumerate(zip(raw["cycles"], trial["cycles"])):
        _require(before["target"] == after["target"] == observations[i]["target"]
                 and before["stages"]["grasp"] == after["stages"]["grasp"],
                 "Target or grasp changed")
        yield dict(job=job, seed=seed, cycle=i+1, target=after["target"],
                   planned=scheduled, not_flown=scheduled-count,
                   archived_cycle=before["outcome"], replay_cycle=after["outcome"],
                   archived_episode=raw["outcome"], replay_episode=trial["outcome"],
                   states_sha256=receipt, **carried(data, scene, i, after["target"]))


def write(rows, output):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with output.open("x", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=keys, delimiter="\t")
        table.writeheader()
        table.writerows(rows)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--input", type=Path, required=True, help="Parallel method folder containing JOB-SEED shards")
    cli.add_argument("--jobs", nargs="+", default=["A2","A3"], choices=["A2","A3","K2","K3"])
    cli.add_argument("--seed", type=int, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    _require(len(set(args.jobs)) == len(args.jobs) and len(set(args.seed)) == len(args.seed),
             "Duplicate task or seed")
    with missions.mesh_receiver():
        rows = [r for job in args.jobs for s in args.seed for r in replay(args.input, job, s)]
    write(rows, args.output)
    print(json.dumps(dict(mode="replay_only", cycles=len(rows),
                          changed=sum(r["archived_cycle"] != r["replay_cycle"] for r in rows),
                          unfinished=sum(r["replay_episode"] == "cycle_pending" and r["cycle"] == 1
                                         for r in rows))))


if __name__ == "__main__":
    main()
