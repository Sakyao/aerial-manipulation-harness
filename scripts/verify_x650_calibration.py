"""Re-score matched L1 batches and report which comparisons are still missing."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from ambench_harness.x650 import check_l1, hold_audit, workcell
from ambench_harness.x650.calibration import compare_rates, inspect_design
from ambench_harness.x650.delivery import PHASES, TICKS
from ambench_harness.x650.observation import POLICY
from ambench_harness.x650.feedback_observation import POLICY as FEEDBACK_POLICY


def _read(path):
    return json.loads(path.read_text())


def settings(row, raw):
    # Surface fits may differ with observed geometry. The selection policy may not.
    if (row["observation_policy"] not in (POLICY, FEEDBACK_POLICY) or "ros_reference_ticks" in row
            or not row["settle_checked"] or raw["retries"] != 0):
        raise ValueError("Expected a direct, settled, first-attempt run with the current policy")
    config = {k: row[k] for k in ("finger_slew_from", "compensation_limit_n", "controller",
                                    "solver_interface", "viewpoint_mode", "observation_policy")}
    config["carry_offset_m"] = row.get("carry_offset_m", 0.)
    config["fast_control"] = row.get("fast_control", False)
    if row["controller"] == "arc_nmpc":
        config["nmpc"] = {k: raw["nmpc"][k] for k in ("solver", "algorithm", "qp", "horizon_s", "horizon_steps")}
    config.update({k: raw[k] for k in ("platform", "engine", "device", "method", "perception", "retries",
                                        "hz", "wrist_intrinsic")})
    return config


def _motion(folder, raw):
    if raw["outcome"] == "no_grasp":
        return None
    case = _read(folder / "case.json")
    scene = _read(folder / (case["scene"] + ".json"))
    a, b = [np.loadtxt(folder / name, delimiter=",", skiprows=1) for name in ("states.csv", "flight.csv")]
    return hold_audit.audit(a, b, [PHASES[int(i)] for i in b[:, 1]],
                            anchor=scene["anchors"][case["target"]], axis=case["axis"])


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def verify_batch(root, seeds):
    if (root/"failure.txt").exists() or _read(root/"summary.json").get("complete") is not True:
        raise ValueError(f"{root}: interrupted batch")
    config, records = None, []
    for job in workcell.JOBS:
        dest = root / job
        report = check_l1.check(dest, seeds=seeds, video=True)
        if not report["verified"] or not report["episodes"]:
            raise ValueError(f"{dest}: {report['errors']}")
        for r in report["episodes"]:
            seed = r["seed"]
            if r["job"] != job:
                raise ValueError(f"{dest}: wrong job")
            folder = dest / f"{job}-{seed}"
            if not folder.is_dir():
                folder = dest
            raw = _read(folder / "result.json")
            actual = settings(r, raw)
            if config is not None and config != actual:
                raise ValueError(f"{folder}: cross-task configuration mismatch")
            config = actual
            motion = _motion(folder, raw)
            conflicts = hold_audit.conflicts(r, motion)
            files = ("case.json", "grasp.json", "states.csv", "flight.csv", "video_ticks.csv")
            scene_file = _read(folder/"case.json")["scene"] + ".json"
            full_video = not conflicts and r["success"] and r["video"] == "verified" and raw.get("ticks") == TICKS
            mass = raw["object_mass_kg"]
            if not np.isfinite(mass) or mass <= 0:
                raise ValueError("Invalid object mass")
            records.append(dict(**r, motion=motion, conflicts=conflicts, folder=str(folder),
                                successful_video=full_video, scene_hash=_digest(folder/scene_file), mass_kg=mass,
                                timing_hash=_digest(folder/("nmpc.csv" if "nmpc" in r else "timing.csv")),
                                files={name: _digest(folder / name) for name in files}))
    counts = {}
    for job in workcell.JOBS:
        rows = [r for r in records if r["job"] == job]
        counts[job] = dict(episodes=len(rows), entered=len(rows), planned=len(seeds),
                           grasp=sum(r["stages"]["grasp"] is True for r in rows),
                           delivery=sum(r["success"] for r in rows),
                           reobserved=sum(r["viewpoint_tick"] is not None for r in rows),
                           outcomes=dict(Counter(r["outcome"] for r in rows)),
                           videos=[r["seed"] for r in rows if r["successful_video"]])
    return dict(config=config, counts=counts, episodes=records)


def compare_repeats(first, second):
    if first["config"] != second["config"]:
        raise ValueError("Cannot compare repeats with different settings")
    def index(batch):
        records = {(r["job"], r["seed"]): r for r in batch["episodes"]}
        if len(records) != len(batch["episodes"]) or not records:
            raise ValueError("Duplicate or empty repeat")
        return records

    left, right = index(first), index(second)
    if left.keys() != right.keys():
        raise ValueError("Repeat has different jobs or seeds")
    pairs = []
    for job, seed in sorted(left):
        a, b = left[job, seed], right[job, seed]
        if Path(a["folder"]).resolve() == Path(b["folder"]).resolve():
            raise ValueError("Cannot use the same run twice")
        if (a["files"]["case.json"] != b["files"]["case.json"] or a["scene_hash"] != b["scene_hash"]
                or a["mass_kg"] != b["mass_kg"]):
            raise ValueError(f"{job}-{seed}: different starting case")
        changed = [k for k, v in a["files"].items() if b["files"][k] != v]
        pairs.append(dict(job=job, seed=seed,
                          distinct_timing_logs=bool(a["timing_hash"] and b["timing_hash"]
                                                    and a["timing_hash"] != b["timing_hash"]),
                          decisions_match="grasp.json" not in changed and all(
                              a[k] == b[k] for k in ("viewpoint_tick", "surface_profile")),
                          outcomes_match=all(a[k] == b[k] for k in ("success", "outcome", "stages")),
                          changed_files=changed))
    return pairs


def evaluate(primary, repeat, seeds, margin=None):
    design = inspect_design(seeds)
    first = verify_batch(primary, seeds)
    if first["config"]["carry_offset_m"]:
        raise ValueError("Do not pool experimental carry routes into standard calibration")
    second = verify_batch(repeat, seeds) if repeat else None
    pairs = compare_repeats(first, second) if second else []
    samples = {("geometry", j): {e["seed"]: e["success"] for e in first["episodes"] if e["job"] == j}
               for j in workcell.JOBS}
    screen = compare_rates(samples, methods=("geometry", "ggcnn"), seeds=seeds, margin=margin)
    checks = dict(distinct_timing_logs=bool(pairs) and all(p["distinct_timing_logs"] for p in pairs),
        exact_recorded_motion=bool(pairs) and all(
            not {"flight.csv", "states.csv"}.intersection(p["changed_files"]) for p in pairs),
        repeated_decisions_and_outcomes=bool(pairs) and all(
        p["decisions_match"] and p["outcomes_match"] for p in pairs),
        no_conflicts=all(not r["conflicts"] for batch in (first, second) if batch for r in batch["episodes"]),
        video_per_job=all(bool(c["videos"]) for batch in (first, second) if batch for c in batch["counts"].values()),
        distinct_starts=all(design["jobs"][job]["starts"] == len(seeds) for job in workcell.JOBS))
    # The current reader only accepts X650 L1 raw evidence. It cannot certify the full benchmark.
    return dict(scope="X650 L1 development, first runs only in rates", design=design, primary=first,
                repeat=second, repeat_comparison=pairs, checks=checks, l1_audit_passed=all(checks.values()),
                difficulty=screen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--repeat", type=Path)
    parser.add_argument("--seed", type=int, nargs="+", required=True)
    parser.add_argument("--margin", type=float, help="Optional sensitivity check, not preregistration")
    parser.add_argument("--require-difficulty", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.root, args.repeat, args.seed, args.margin)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.require_difficulty and not result["difficulty"]["statistical_screen_passed"]:
        return 2
    return 0 if result["l1_audit_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
