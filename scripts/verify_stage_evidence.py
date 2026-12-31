"""Offline audit of the archived FA-Hexa V5 validation cohort. No simulation."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ambench_harness.unified import HZ
from ambench_harness.unified.missions import PROTOCOL
from ambench_harness.unified.stages import STAGES, START_PHASE, compare, digest


JOBS = tuple(f"{zone}{level}" for zone in "KAI" for level in (1, 2, 3))
SEEDS = (101, 35599)
TIP = np.array([.18, 0., 0.])  # FA-Hexa tool_tip_offset_local, checked against each command
SHAPES = dict(time_s=(), base_m=(3,), tool_pose=(7,), jaw_m=(), object_m=(3,),
              command=(8,), arm_rad=(4,), base_quat=(4,), object_quat=(4,))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def near(x, y):
    return abs(x-y) < 1e-8


def trace(path, row):
    """A failed search can end at tick zero. It cannot supply a replay window."""
    require(row["trajectory"] == path.name and digest(path) == row["trajectory_sha256"],
            f"{path}: trajectory checksum mismatch")
    with np.load(path, allow_pickle=False) as raw:
        a = {k: raw[k] for k in SHAPES}
    n = len(a["time_s"])
    require(n and all(a[k].shape == (n, *shape) and np.isfinite(a[k]).all()
                      for k, shape in SHAPES.items())
            and np.allclose(a["time_s"], np.arange(n)/HZ, rtol=0, atol=1e-8)
            and near(row["warmup_s"] + row["scored_s"], (n-1)/HZ)
            and min(row["warmup_s"], row["scored_s"]) >= 0
            and all(np.allclose(np.linalg.norm(q, axis=1), 1., atol=1e-4)
                    for q in (a["command"][:, 3:7], a["tool_pose"][:, 3:],
                              a["object_quat"], a["base_quat"])), f"{path}: invalid 120 Hz trace")
    return a


def boundaries(row, data):
    ticks = {}
    last = -1
    for event in row["phase_events"]:
        name, seconds = event["phase"], event["time_s"]
        tick = round(seconds * HZ)
        require(name not in ticks and last < tick < len(data["time_s"]) and near(seconds, tick/HZ),
                f"Invalid phase boundary {name}")
        ticks[name] = last = tick
    require(min(ticks.values()) == 0, "Missing initial phase")
    return ticks


@dataclass
class Run:
    name: str
    manifest: dict
    case: dict
    trial: dict
    cycles: list
    targets: list


def load_run(folder, m):
    case, = m["cases"]
    method, = m["methods"]
    spec = m["stage_eval"]
    require(m["benchmark"] == "unified" and m["platform"] == "fa_hexa" and m["controller"] == "mpc"
            and m["physics_hz"] == m["grasp_mpc_hz"] == HZ and m["success_protocol"] == PROTOCOL
            and m["hold_s"] == .5 and m["extraction_m"] == .1 and spec["grasp_retries"] == 0
            and m["motion_profile"] == "control_tick_quintic" and m["env_profile"] == "FAHexa-Abs-MPC"
            and bool(spec["source"]) == (m["run_type"] == "stage_replay")
            and case["id"] == f"{case['job']}-native-{case['seed']}" and case["job"] in JOBS
            and method in ("geometry", "ggcnn", "support_88", "quintic"), f"{folder}: wrong cohort")
    base = folder / case["id"] / method
    trial, result = read(base/"grasp.json"), read(base/"result.json")
    embedded = result["grasp_trial"]
    require(all(result[k] == m[k] for k in ("physics_hz", "grasp_mpc_hz", "platform", "success_protocol"))
            and all(trial[k] == v for k, v in embedded.items())
            and embedded["success"] is trial["success"] and embedded["stages"] == trial["stages"]
            and near(result["simulation_seconds"], trial["sim_seconds"])
            and trial["returncode"] == 0 and not trial.get("attempts")
            and trial.get("motion_policy", {}) == spec["motion"], f"{folder}: inconsistent result")
    targets = case.get("assembly_steps", case.get("targets", [case["target"]]))
    rows = trial.get("cycles", [trial])
    require(0 < len(rows) <= len(targets) and trial["trajectory_sha256"] == rows[0]["trajectory_sha256"]
            and trial["stages"] == rows[0]["stages"] and trial["target"] == targets[0]
            and trial["evaluated_stages"] == spec["stages"] and type(trial["success"]) is bool
            and trial["case_id"] == case["id"] and trial["method"] == method
            and trial["protocol"] == PROTOCOL, f"{folder}: invalid cycle summary")
    cycles = []
    start = 0.
    for i, row in enumerate(rows):
        directory = f"cycle_{i+1}" if i else "."
        require(row["target"] == targets[i] and row["case_id"] == case["id"]
                and row["method"] == method and row["protocol"] == PROTOCOL
                and row["evaluated_stages"] == spec["stages"] and not row.get("attempts")
                and row.get("directory", ".") == directory, f"{folder}: mismatched cycle {i+1}")
        a = trace(base/directory/"trajectory.npz", row)
        if not spec["source"]:
            require(row["warmup_s"] == 0, f"{folder}: unexpected replay warmup")
        end = start + a["time_s"][-1]
        if "cycles" in trial:
            require(near(row["start_s"], start) and near(row["end_s"], end),
                    f"{folder}: cycle clock gap")
        start = end + 1/HZ
        cycles.append((row, a, boundaries(row, a)))
    require(near(end, trial["sim_seconds"]), f"{folder}: wrong run duration")
    return Run(folder.name, m, case, trial, cycles, targets)


def same_prefix(short, long):
    return all(np.array_equal(short[k], long[k][:len(short[k])]) for k in SHAPES)


def check_pair(run, source):
    require(all(run.manifest[k] == source.manifest[k] for k in ("task_catalogue", "cases", "room")),
            f"{run.name}: incompatible source")
    return same_prefix(run.cycles[0][1], source.cycles[0][1])


def replay(run, source):
    exact = check_pair(run, source)
    row, a, events = run.cycles[0]
    original, ref, times = source.cycles[0]
    selected = row["evaluated_stages"]
    stage = selected[0]
    phase = START_PHASE[stage]
    tick = times[phase]
    before = STAGES[:STAGES.index(stage)]
    diagnostic = row["diagnostics"]["replay"]
    require(source.manifest["run_type"] == "expert_demo" and len(run.cycles) == 1
            and source.manifest["stage_eval"]["stages"] == list(STAGES)
            and not source.manifest["stage_eval"]["motion"]
            and original["eligible_starts"][stage] is True and events[phase] == tick
            and events["warmup"] == 0 and near(row["warmup_s"], tick/HZ)
            and row["scored_s"] > 0 and tick >= round(.1*HZ)
            and diagnostic["source_sha256"] == original["trajectory_sha256"]
            and diagnostic["prerequisites"] == dict.fromkeys(before, True)
            and all(original["stages"][s] is True for s in before)
            and all(row["stages"][s] is None for s in STAGES if s not in selected)
            and row["success"] is all(row["stages"][s] is True for s in selected)
            and np.array_equal(a["command"][:tick], ref["command"][:tick]),
            f"{run.name}: invalid control prefix or prerequisites")
    span = slice(tick-round(.1*HZ), tick+1)
    audit = compare({k: v[span] for k, v in ref.items()}, {k: v[span] for k, v in a.items()})
    require(audit["passed"] and diagnostic["passed"] is True and diagnostic["limits"] == audit["limits"]
            and all(near(v, diagnostic["errors"][k]) for k, v in audit["errors"].items()),
            f"{run.name}: handoff mismatch")
    return dict(run=run.name, source=source.name, source_method=original["method"], stages=selected,
                target=original["target"], tick=tick, errors=audit["errors"], exact_through_end=exact,
                success=row["success"], source_sha256=original["trajectory_sha256"],
                trajectory_sha256=row["trajectory_sha256"], motion=run.manifest["stage_eval"]["motion"])


def handoff(a, times, destination):
    """Signed horizontal position identity, conditional on reaching the lower phase."""
    i, j = times["carry"], times["lower"]
    require(i < j, "Invalid transfer boundaries")
    tool = a["tool_pose"][[i, j]]
    obj = a["object_m"][[i, j]]
    rotations = Rotation.from_quat(tool[:, [4, 5, 6, 3]])  # archived wxyz to scipy xyzw
    held = rotations.inv().apply(obj-tool[:, :3])
    cmd = a["command"][j]
    requested = cmd[:3] + Rotation.from_quat(cmd[[4, 5, 6, 3]]).apply(TIP)
    require(np.linalg.norm((requested-destination)[:2]) < 1e-6, "Unexpected nominal tip / destination")
    terms = dict(pick_offset=rotations[1].apply(held[0]-TIP),
                 relative_change=rotations[1].apply(held[1]-held[0]),
                 tip_error=tool[1, :3]+rotations[1].apply(TIP)-destination)
    actual = obj[1]-destination
    require(np.linalg.norm(sum(terms.values())-actual) < 1e-9, "Handoff terms do not close")
    terms["object_error"] = actual
    xy = {k: v[:2]*1000 for k, v in terms.items()}
    return dict(carry_tick=i, lower_tick=j, xy_mm={k: v.tolist() for k, v in xy.items()},
                norm_mm={k: float(np.linalg.norm(v)) for k, v in xy.items()})


def summarize(runs):
    records = []
    required = 0
    for run in runs:
        required += len(run.targets)
        for index, (row, data, times) in enumerate(run.cycles, 1):
            scores = row["stages"]
            eligible = True
            for stage in STAGES:
                require(type(scores[stage]) is bool if eligible else scores[stage] is None,
                        f"{run.name}: invalid denominator at {stage}")
                eligible = scores[stage] is True
            require(row["success"] is eligible, f"{run.name}: inconsistent cycle success")
            item = dict(run=run.name, cycle=index, target=row["target"], outcome=row["outcome"],
                        stages=scores, trajectory_sha256=row["trajectory_sha256"])
            if scores["transport"]:
                item["handoff"] = handoff(data, times, run.case["destination"])
            records.append(item)
        if run.trial["success"]:
            require(len(run.cycles) == len(run.targets) and all(r["success"] for r, _, _ in run.cycles),
                    f"{run.name}: delivery missing targets")
    scores = {}
    for stage in STAGES:
        values = [item["stages"][stage] for item in records]
        scores[stage] = dict(passed=values.count(True), eligible=len(values)-values.count(None))
    arrivals = [r["handoff"]["norm_mm"] for r in records if "handoff" in r]
    medians = {k: float(np.median([a[k] for a in arrivals])) for k in arrivals[0]} if arrivals else {}
    return dict(orders=len(runs), completed=sum(r.trial["success"] for r in runs),
                required=required, started=len(records), not_started=required-len(records),
                distinct_trace_hashes=len({item["trajectory_sha256"] for item in records}),
                scores=scores, handoff_count=len(arrivals), median_norm_mm=medians, cycles=records)


def audit(root):
    runs = {}
    for path in sorted(root.glob("*/manifest.json")):
        m = read(path)
        if m.get("run_type") in ("stage_replay", "expert_demo", "single_attempt"):
            runs[path.parent.name] = load_run(path.parent, m)
    versions = {r.manifest["task_catalogue"] for r in runs.values()}
    require(len(versions) == 1, "Empty or mixed V5 task catalogues")
    full, selected, replays = {}, [], []
    for run in runs.values():
        kind = run.manifest["run_type"]
        spec = run.manifest["stage_eval"]
        if kind == "stage_replay":
            source = Path(spec["source"]).name  # archived server paths are never opened
            require(source in runs, f"{run.name}: missing local source")
            replays.append(replay(run, runs[source]))
        elif kind == "single_attempt":
            require(run.manifest["methods"] == ["geometry"] and not spec["motion"],
                    f"{run.name}: expected unmodified Geometry Search")
            if spec["stages"] == list(STAGES):
                key = run.case["job"], run.case["seed"]
                require(key not in full, f"Duplicate work order {key}")
                full[key] = run
            else:
                selected.append(run)
    expected = {(job, seed) for job in JOBS for seed in SEEDS}
    require(expected <= full.keys(), "Missing a balanced full work order")
    coverage = Counter((runs[r["run"]].case["job"], tuple(r["stages"])) for r in replays)
    required = [(job, (stage,)) for job in JOBS for stage in START_PHASE]
    require(coverage == Counter(required+[("K1", ("transport", "place"))]), "Incomplete replay matrix")
    expected_pairs = [("K3", ("access",))] + [
        (job, stages) for job in ("K1", "I1") for stages in (("approach",), ("grasp", "transport"))]
    require(Counter((r.case["job"], tuple(r.trial["evaluated_stages"])) for r in selected)
            == Counter(expected_pairs) and all(r.case["seed"] == 101 for r in selected),
            "Missing standalone or combined trial")
    pairs = []
    for run in selected:
        source = full[run.case["job"], run.case["seed"]]
        require(run.trial["success"] is all(run.trial["stages"][s] is True
                                           for s in run.trial["evaluated_stages"]),
                f"{run.name}: inconsistent selected stage success")
        pairs.append(dict(run=run.name, full=source.name, exact_through_end=check_pair(run, source),
                          stages=run.trial["stages"], success=run.trial["success"]))
    return dict(mode="offline_archive_audit", platform="fa_hexa", task_catalogue=versions.pop(),
                replay_count=len(replays), source_count=len({r["source"] for r in replays}),
                changed_motion_count=sum(bool(r["motion"]) for r in replays),
                exact_replays=sum(r["exact_through_end"] for r in replays), replays=replays,
                selected_pairs=pairs, balanced=summarize([full[k] for k in sorted(expected)]),
                supplementary=summarize([v for k, v in full.items() if k not in expected]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path, help="local V5-Geometry/benchmarks/validation directory")
    print(json.dumps(audit(parser.parse_args().validation), indent=2, allow_nan=False))
