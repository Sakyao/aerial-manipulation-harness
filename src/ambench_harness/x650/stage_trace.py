"""Extract judged X650 L1 events offline and compare matching job/seed pairs.

python -m ambench_harness.x650.stage_trace ROOT [--peer ROOT2] [--seed 101 102]

Times are relative to the first post-settle state. A handoff is the last
observation judged in the old phase. The next command starts one tick later.
No simulator is started, no actions are issued, and no causal effect is inferred.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from . import check_l1, hold_audit, workcell
from .delivery import FPS, HZ, PHASES, TICKS
from .model import X650Model
from .search import calibrated_hand
from ..unified.stages import STAGES, digest


def _judged_events(case, report, data, phases, result):
    """Instrument the same V5 judge as workcell.score and cross-check its verdict."""
    from ..unified.transfer import TransferTrial

    class ObservedTransfer(TransferTrial):
        def _advance_phase(self, phase):
            self.phase = phase

    a = workcell._observations(case, report, data, phases)
    trial = ObservedTransfer(dict(case=case, method="geometry", output=".", reference=".", duration=18.))
    trial.start_task({}, report)
    trial.adapter = SimpleNamespace(gripper=calibrated_hand(X650Model("tilt")))
    objects = a[:, [1, 2, 3, 7, 4, 5, 6]]  # CSV xyzw -> V5 wxyz
    tools = a[:, [8, 9, 10, 14, 11, 12, 13]]
    trial.initial = {"poses": {case["target"]: objects[0]}}
    judge = trial.judge
    events = {"pick_start": 0}
    starts = {"grasp": 0}
    handoffs = dict(carry="transport", lower="place", retreat="retreat")
    for i, phase in enumerate(phases):
        if phase != trial.phase:
            trial._finish_lift((i-1)/HZ)
            if trial.phase != phase:
                raise ValueError("Unexpected X650 phase change")
            if stage := handoffs.get(phase):
                starts[stage] = i
                if trial.eligible_starts[stage]:
                    events[stage+"_handoff"] = i-1
        limit = 18. if phase == "pick" else trial.carry_start + case["carry_budget_s"]
        if i/HZ >= limit - 1e-9:
            raise ValueError("A timed-out schedule cannot define complete stage windows")
        pose = objects[i, :3], objects[i, 3:]
        trial.current_point = trial.point(*pose)
        trial._score_pose(i/HZ, pose, tools[i], float(a[i, 15]+a[i, 16]))
        if judge.stages["grasp"] and "grasp_confirmed" not in events:
            events["hold_start"] = round(trial.hold_started * HZ)
            events["grasp_confirmed"] = i
        if judge.stages["release"]:
            events.setdefault("released", i)
        if phase in ("open", "retreat"):
            # An early stable window may be invalidated before the phase ends.
            if phase == "open":
                name, valid, since = "place", judge.placed, judge.place_start
            else:
                name, valid, since = "retreat", judge.placed and judge.stages["place"], judge.stable_since
            if valid:
                events[name+"_stable_from"] = round(since * HZ)
                events.setdefault(name+"_confirmed", i)
            else:
                events.pop(name+"_stable_from", None)
                events.pop(name+"_confirmed", None)
    if tuple(starts) != STAGES:
        raise ValueError("Incomplete execution phases")
    trial._finish_lift((len(a)-1)/HZ)
    scores = dict(judge.stages)
    scores["place"] = judge.placed if scores["transport"] else None
    scores["retreat"] = trial.success if trial.eligible_starts["retreat"] else None
    check_l1._match("event verdict", result, dict(success=trial.success, outcome=trial.outcome,
                    stages=scores, eligible_starts=trial.eligible_starts))
    return events, starts


def segments(starts, events, length):
    """Half-open command windows. Do not count commanded motion as an eligible stage."""
    out = {}
    milestones = dict(grasp="grasp_confirmed", transport="place_handoff",
                      place="place_confirmed", retreat="retreat_confirmed")
    ends = [starts[name] for name in STAGES[1:]] + [length]
    for name, end in zip(STAGES, ends, strict=True):
        begin = starts[name]
        eligible = name == "grasp" or name+"_handoff" in events
        confirmation = events.get(milestones[name]) if eligible else None
        out[name] = dict(eligible=eligible, command_start_tick=begin, command_stop_exclusive=end,
                         command_duration_s=(end-begin)/HZ, command_start_s=begin/HZ,
                         time_to_confirmation_s=(confirmation-begin)/HZ if confirmation is not None else None)
    return out


def snapshot(i, states, flight, report, target):
    row = states[i]
    center = workcell.measured_center(report, target, row[1:8])
    relative = Rotation.from_quat(row[11:15]).inv().apply(center-row[8:11])
    return dict(tick=i, time_s=i/HZ, arm_rad=flight[i, 9:12].tolist(),
                tcp_m=row[8:11].tolist(), tcp_xyzw=row[11:15].tolist(),
                object_center_m=center.tolist(), object_xyzw=row[4:8].tolist(),
                object_in_tcp_m=relative.tolist(), finger_travel_m=row[15:17].tolist())


def _evidence(verified, result, motion):
    """Report corroboration separately from the original V5 verdict."""
    video = verified["video"]
    frames = result.get("video_frames", 0)
    if bool(frames) != (video == "verified") or video not in ("verified", "not_recorded"):
        raise ValueError("Unverified or inconsistent recording metadata")
    conflicts = hold_audit.conflicts(verified, motion)
    if verified["success"] and result.get("ticks") != TICKS:
        conflicts.append("incomplete_execution")
    supported = verified["success"] and not conflicts
    return dict(video=video, audit_passed=verified["audit_passed"], conflicts=conflicts,
                motion=motion, unconflicted_delivery=supported,
                successful_delivery_video=supported and video == "verified" and frames == TICKS*FPS//HZ)


def episode(folder, *, legacy_flat_k1=False):
    folder = Path(folder)
    verified = check_l1.check_episode(folder, video=True, legacy_flat_k1=legacy_flat_k1)
    case = json.loads((folder/"case.json").read_text())
    report = json.loads((folder/(case["scene"]+".json")).read_text())
    result = json.loads((folder/"result.json").read_text())
    scene_key = json.dumps([case, report], sort_keys=True, allow_nan=False).encode()
    files = ("result.json", "states.csv", "flight.csv", "overview.mp4", "video_ticks.csv")
    row = dict(path=str(folder), verified=verified, scene_sha256=sha256(scene_key).hexdigest(),
               sha256={f: digest(folder/f) for f in files if (folder/f).is_file()},
               recorded_ticks=result.get("ticks", 0), events={}, segments={})
    if verified["outcome"] == "no_grasp":
        # A second rejected view can include camera repositioning, never a pick.
        row["evidence"] = _evidence(verified, result, None)
        return row
    states, flight = (np.loadtxt(folder/name, delimiter=",", skiprows=1)
                      for name in ("states.csv", "flight.csv"))
    phases = [PHASES[int(k)] for k in flight[:, 1]]
    events, starts = _judged_events(case, report, states, phases, result)
    motion = hold_audit.audit(states, flight, phases, anchor=report["anchors"][case["target"]],
                              axis=case["axis"])
    row["evidence"] = _evidence(verified, result, motion)
    row["events"] = {name: snapshot(tick, states, flight, report, case["target"])
                     for name, tick in events.items()}
    row["segments"] = segments(starts, events, len(states))
    return row


def delta(first, second):
    def mm(name):
        return float(1000*np.linalg.norm(np.subtract(second[name], first[name])))

    def angle(name):
        a, b = Rotation.from_quat([first[name], second[name]])
        return float((a.inv()*b).magnitude())

    arm = np.subtract(second["arm_rad"], first["arm_rad"])
    return dict(delta_s=(second["tick"]-first["tick"])/HZ,
                arm_max_abs_rad=float(np.max(np.abs(arm))), tcp_mm=mm("tcp_m"),
                tcp_rad=angle("tcp_xyzw"), object_mm=mm("object_center_m"),
                object_rad=angle("object_xyzw"), object_in_tcp_mm=mm("object_in_tcp_m"),
                finger_travel_l2_mm=mm("finger_travel_m"))


def compare(first, second):
    a, b = first["verified"], second["verified"]
    if any(a[k] != b[k] for k in ("job", "seed")) or first["scene_sha256"] != second["scene_sha256"]:
        raise ValueError("Expected matching jobs, seeds, case and scene metadata")
    keys = ("controller", "solver_interface", "observation_policy", "surface_profile",
            "viewpoint_mode", "viewpoint_tick", "finger_slew_from", "compensation_limit_n", "carry_offset_m")
    left, right = first["events"], second["events"]
    return dict(different_settings={k: [a.get(k), b.get(k)] for k in keys if a.get(k) != b.get(k)},
                only_first=sorted(left.keys()-right.keys()), only_second=sorted(right.keys()-left.keys()),
                events={k: delta(v, right[k]) for k, v in left.items() if k in right})


def _paths(root, seeds):
    root = Path(root)
    paths = sorted(p for pattern in ("[IKA]1-*", "[IKA]1/[IKA]1-*")
                   for p in root.glob(pattern) if p.is_dir()) or [root]
    if any((p/"failure.txt").exists() for p in {root, *(p.parent for p in paths if p != root)}):
        raise ValueError("Batch failure.txt present")
    found = {}
    for path in paths:
        case = json.loads((path/"case.json").read_text())
        key = case["job"], case["seed"]
        if key in found:
            raise ValueError(f"Duplicate episode {key}")
        found[key] = path
    if seeds is not None:
        required = {(job, seed) for job, _ in found for seed in seeds}
        if len(set(seeds)) != len(seeds) or not required or not required <= found.keys():
            raise ValueError("Missing requested seed")
        return {k: found[k] for k in sorted(required)}
    return found


def analyze(root, *, peer=None, seeds=None, legacy_flat_k1=False):
    paths = _paths(root, seeds)
    if peer is not None:
        others = _paths(peer, seeds)
        if others.keys() != paths.keys():
            raise ValueError("The two sets of job and seed pairs must match")
    rows = []
    for key, path in paths.items():
        first = episode(path, legacy_flat_k1=legacy_flat_k1)
        row = dict(job=key[0], seed=key[1], first=first)
        if peer is not None:
            second = episode(others[key], legacy_flat_k1=legacy_flat_k1)
            row.update(second=second, comparison=compare(first, second))
        rows.append(row)
    return dict(mode="offline_judged_events", hz=HZ, physical_resumption=False,
                comparison="second_minus_first" if peer is not None else None, episodes=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--peer", type=Path)
    parser.add_argument("--seed", type=int, nargs="+", dest="seeds")
    parser.add_argument("--legacy-flat-k1", action="store_true")
    print(json.dumps(analyze(**vars(parser.parse_args())), indent=2, allow_nan=False))
