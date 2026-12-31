"""Extract side-entry handoff evidence from continuous recorded physics, offline only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..unified import missions
from ..unified.stages import digest, TOLERANCE
from . import check_side, lamp, side_plan, side_score
from .flight import HZ
from .model import X650Model


PROTOCOL = "x650-side-prefix-v1"
STAGES = {"access": "access", "return": "transition", "pick": "grasp",
          "carry": "transport", "lower": "place", "open": "place", "retreat": "retreat"}
LIMITS = dict(reference=1e-6, reference_m_s=1e-6, base_m=TOLERANCE["base_m"], tcp_m=TOLERANCE["tool_m"],
              actor_m=TOLERANCE["object_m"], finger_m=TOLERANCE["jaw_m"], joint_rad=TOLERANCE["arm_rad"],
              base_rad=TOLERANCE["base_rad"], tcp_rad=TOLERANCE["tool_rad"], actor_rad=TOLERANCE["object_rad"])
COMMANDS = {"phase", "segment", "cycle", "reference", "velocity", "base_velocity", "heading",
            "thrust", "compensation"}


def _bytes(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _prefix_digest(context, data, tick):
    """Include state at tick but never the issued action or selector output at tick."""
    if not 0 <= tick < len(data["t"]):
        raise ValueError("Missing handoff sample")
    h = sha256(_bytes(context))
    for name, data_array in sorted(data.items()):
        array = data_array[:tick if name in COMMANDS else tick+1]
        if array.dtype.kind in "US":
            # Do not leak the length of a later, longer label through dtype metadata.
            value = _bytes(array.tolist())
        else:
            value = np.asarray(array, dtype="<f8").tobytes(order="C")
        h.update(_bytes([name, array.shape, len(value)]))
        h.update(value)
    return h.hexdigest()


def _runs(values, start, stop):
    values = values[start:stop]
    if len(values):
        ends = np.r_[0, np.flatnonzero(values[1:] != values[:-1])+1, len(values)]
        for i, j in zip(ends, ends[1:]):
            yield str(values[i]), int(start+i), int(start+j)


def _stamp(tick):
    return dict(tick=tick, time_s=tick/HZ)


def _window(start, stop):
    return dict(start_tick=start, stop_exclusive=stop, start_s=start/HZ, stop_s_exclusive=stop/HZ)


def _lamp_events(data, score, name, phases, segments):
    """Time-lock the independent lamp judge's measurements to the actual exchange cycle."""
    label = "old" if name.endswith("/old_lamp") else "new"
    operation = "recycle" if label == "old" else "tray" if "tray" in score["stages"] else "insert"
    keys = [label+"_grasp", operation, label+"_release", label+"_retreat"]
    bounds = [segments.get("extract"), phases.get("lower"), phases.get("open"), phases.get("retreat")]
    events = {}
    measurements = score["measurements"].get(label, {})
    grip_s = measurements.get("grip_s")
    last = -1
    if grip_s is not None:
        last = round(grip_s*HZ)
        if "close" not in segments or not segments["close"][0] <= last < segments["close"][1]:
            raise ValueError("Measured lamp grip outside this closure")
        events["grip"] = _stamp(last)
    for key, interval in zip(keys, bounds):
        if score["stages"][key] is True:
            time = score["events_s"][key]
            tick = round(time*HZ)
            if (abs(time*HZ-tick) > 1e-6 or not interval or not interval[0] <= tick < interval[1]
                    or last < 0 or tick <= last):
                raise ValueError(f"Lamp event {key} outside the recorded phase")
            events[key] = _stamp(tick)
            last = tick
    grasp, aligned, released, retreat = [score["stages"][k] for k in keys]
    evidence = dict(events=events, measurements=measurements, operation=operation,
                    official={k: score["stages"][k] for k in keys})
    held = None
    if grasp and "carry" in phases:
        held = _lamp_carry(data, side_score.path_key(name), events["grip"]["tick"], phases["carry"][1])
        if aligned and not held:
            raise ValueError("Lamp placement without continuous carry")
    evidence["held_through_carry"] = held
    # No standalone transport score exists in lamp-v1. Do not replace insert with a TCP proximity test.
    eligible = dict(grasp=True, transport=grasp is True, place=held is True, retreat=released is True)
    verdict = dict(grasp=grasp, transport=None, place=(aligned is True and released is True)
                   if aligned is not None else None, retreat=retreat)
    return eligible, verdict, evidence


def _lamp_carry(data, key, grip, stop):
    """Diagnostic only. Use lamp-v1 measured hold limits through the final carry sample."""
    tcp, obj, fingers = (data[k][grip:stop] for k in ("tcp", key, "fingers"))
    wrist = Rotation.from_quat(tcp[:, 3:]).inv()
    local = wrist.apply(obj[:, :3]-tcp[:, :3])
    orient = wrist*Rotation.from_quat(obj[:, 3:])
    gap = X650Model("tilt").opening(0.) + fingers.sum(axis=1)
    centered = np.abs(local[:, 1]-(fingers[:, 0]-fingers[:, 1])/2) <= .005
    held = (centered & (abs(gap-lamp.BODY[1]) <= .004) & (abs(local[:, 0]) <= .014)
            & (abs(local[:, 2]) <= .011) & (orient.magnitude() <= .14)
            & (np.linalg.norm(local-local[0], axis=1) <= .010)
            & ((orient[0].inv()*orient).magnitude() <= .12))
    return bool(held.all())


def _observations(records, index, target, phases, segments):
    if "pick" not in phases:
        if records:
            raise ValueError("Observation before access completed")
        return []
    begin, end = phases["pick"]
    if len(records) not in (1, 2):
        raise ValueError("Expected one or two pre-closure exposures")
    close = segments.get("close", (end,))[0]
    out = []
    for n, record in enumerate(records):
        k = record["tick"]
        if (type(k) is not int or record["target"] != target or not begin <= k < close
                or n and k <= out[-1]["tick"]):
            raise ValueError("Invalid pre-closure exposure")
        if n == 0 and len(records) == 2:
            if "first_refusal" not in record or "reframe" not in record or "refusal" in record:
                raise ValueError("Missing pre-closure reframe evidence")
            if segments.get("reframe") != (k, records[1]["tick"]):
                raise ValueError("Second exposure does not follow reframe")
        filename = f"wrist_{index+1}" + ("_second" if n else "") + ".npz"
        out.append(dict(**_stamp(k), file=filename, mask_pixels=record["mask_pixels"],
                        reframe_reason=record.get("first_refusal"), refusal=record.get("refusal")))
    refused = records[-1].get("refusal") is not None
    if refused != ("refused" in segments) or refused == ("close" in segments):
        raise ValueError("Closure and final refusal must be mutually exclusive")
    return out


def _cycle(case, score, data, index, name, records):
    ids = np.flatnonzero(data["cycle"] == index)
    item = dict(target=name, index=index+1, grasp_status="not_entered", grasp_success=None,
                closure_commanded=False, observations=[], stages={}, evidence={})
    if not len(ids):
        if records:
            raise ValueError("Observation for an unreached cycle")
        return item
    start, stop = map(int, (ids[0], ids[-1]+1))
    phases = {label:(a, b) for label, a, b in _runs(data["phase"], start, stop)}
    segments = {label:(a, b) for label, a, b in _runs(data["segment"], start, stop)}
    if sum(b-a for a, b in phases.values()) != stop-start or sum(b-a for a, b in segments.values()) != stop-start:
        raise ValueError("Repeated phase or segment in one target")
    expected = ["access"] if case["job"] == "K3" else ["return"] if index else []
    if "pick" in phases:
        expected += ["pick"] if "refused" in segments else ["pick", "carry", "lower", "open", "retreat"]
    if list(phases) != expected:
        raise ValueError("Missing or out-of-order stage")
    item["observations"] = _observations(records, index, name, phases, segments)
    item["closure_commanded"] = "close" in segments
    if case["job"].startswith("I"):
        eligible, verdict, details = _lamp_events(data, score, name, phases, segments)
    else:
        trial = next((r for r in score["cycles"] if r["target"] == name), None)
        eligible = dict(grasp=trial is not None, **(trial["eligible_starts"] if trial else {}))
        verdict = dict(trial["stages"]) if trial else {}
        details = dict(transfer=trial)
        if "access" in phases:
            opening = score["access"]["opening_m"]
            verdict["access"] = bool(opening >= missions.MIN_OPEN)
            details["door"] = score["access"]
        if trial and (trial["start_tick"] != phases["pick"][0] or trial["stop_tick"] != stop):
            raise ValueError("Transfer verdict refers to a different window")
    item.update(**_window(start, stop), evidence=details)
    if records:
        refusal = records[-1].get("refusal")
        grasp = verdict.get("grasp")
        if refusal and grasp is True:
            raise ValueError("Refusal cannot be a grasp")
        # Exposure can precede an invalid-entry diagnosis. In that case a
        # policy refusal remains in the observation, without inventing a verdict.
        status = ("unscored" if grasp is None else "refused" if refusal else
                  "success" if grasp else "failed")
        item.update(grasp_status=status, grasp_success=grasp)
    for phase, (a, b) in phases.items():
        stage = STAGES[phase]
        if phase == "open":
            continue
        if phase == "lower":
            b = phases["open"][1]
        labels = [dict(label=label, **_window(first, last)) for label, first, last in _runs(data["segment"], a, b)]
        item["stages"][stage] = dict(**_window(a, b), segments=labels,
            eligible=eligible.get(stage, stage in ("access", "transition")), success=verdict.get(stage))
    return item


def _boundary(folder, case, scene, data, item, has_next):
    """Replay only the prefix visible at this gate. Never use the final score as the gate."""
    stop = item["stop_exclusive"]
    raw = {k:v[:stop] for k, v in data.items()}
    score = side_score.score(case, scene, raw, at_boundary=True)
    recorded = check_side._raw(folder/f'boundary_{item["index"]}.json')
    check_side._match("boundary", recorded, score)
    allowed = side_score.boundary_passed(case, score)
    if has_next != allowed:
        raise ValueError("Physical boundary and next cycle disagree")
    return dict(**_stamp(stop-1), next_allowed=allowed)


def _manifest(folder, case, scene, data, score, records):
    targets = side_plan.targets(case)
    n = len(data["t"])
    grouped = [[] for name in targets]
    last = -1
    for record in records:
        tick = record["tick"]
        if type(tick) is not int or not last < tick < n:
            raise ValueError("Invalid exposure order")
        grouped[int(data["cycle"][tick])].append(record)
        last = tick
    items = [_cycle(case, score, data, i, name, grouped[i]) for i, name in enumerate(targets)]
    boundaries = set()
    for i, item in enumerate(items[:-1]):
        if "retreat" in item["stages"]:
            item["gate"] = _boundary(folder, case, scene, data, item, bool(items[i+1]["stages"]))
            boundaries.add(f"boundary_{i+1}.json")
        elif items[i+1]["stages"]:
            raise ValueError("Next cycle after an incomplete prefix")
    if {path.name for path in folder.glob("boundary_*.json")} != boundaries:
        raise ValueError("Unexpected inter-target evidence")
    return items


def _keys(scene, job):
    actors = [side_score.path_key(name) for name in scene["objects"]]
    if job == "K3":
        actors.append("SlidingDoor")
    return sorted(actors)


def _read(folder, historical):
    folder = Path(folder)
    checked = check_side.check(folder, historical=historical)
    case, scene, result, records = [check_side._raw(folder/f"{k}.json")
                                   for k in ("case", "scene", "result", "observations")]
    with np.load(folder/"states.npz", allow_pickle=False) as stream:
        data = dict(stream)
    n = len(data["t"])
    if ("heading" in data) != ("base_velocity" in data):
        raise ValueError("Partial heading record")
    if "heading" not in data:
        data["heading"] = np.zeros(n)
        data["base_velocity"] = data["velocity"].copy()
    actors = _keys(scene, case["job"])
    if set(data) != COMMANDS | {"t", "tcp", "base", "arm", "tilt", "fingers", "skid", *actors}:
        raise ValueError("Unexpected trajectory columns")
    for key, shape in (("skid", (n,)), ("heading", (n,)), ("base_velocity", (n, 3))):
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError("Invalid "+key)
    items = _manifest(folder, case, scene, data, checked["score"], records)
    files = ["case.json", "scene.json", "observations.json", "result.json", "states.npz", "settle.json", "nmpc.csv"]
    files += [p.name for pattern in ("boundary_*.json", "wrist_*.npz", "video_ticks.csv", "overview.mp4")
              for p in sorted(folder.glob(pattern))]
    hashes = {name:digest(folder/name) for name in files}
    setup = dict(job=case["job"], seed=case["seed"], platform=result["platform"], method=result["method"],
                 task=result["task_version"], route=result.get("route_version"), controller=result["controller"],
                 interface=result["nmpc"]["interface"], fast_control=checked["fast_control"],
                 station_jitter=checked["station_jitter"], case_sha256=hashes["case.json"], scene_sha256=hashes["scene.json"])
    row = dict(protocol=PROTOCOL, directory=folder.name, setup=setup, sha256=hashes,
               offline_only=True, physical_replay_performed=False, verified_route=checked["replayed_reference"],
               video=checked["video"], hz=HZ, ticks=n, seconds=n/HZ, success=checked["score"]["success"],
               outcome=checked["score"]["outcome"], required=len(items), targets=items, handoffs={})
    row["grasp_counts"] = dict(entered=sum(bool(item["observations"]) for item in items),
        adjudicated=sum(item["grasp_success"] is not None for item in items),
        attempted_close=sum(item["closure_commanded"] for item in items),
        refused=sum(item["grasp_status"] == "refused" for item in items),
        failed_after_close=sum(item["grasp_status"] == "failed" for item in items),
        success=sum(item["grasp_success"] is True for item in items),
        not_entered=sum(item["grasp_status"] == "not_entered" for item in items),
        unscored=sum(item["grasp_status"] == "unscored" for item in items))
    exposures = []
    for item in items:
        exposures.extend(item["observations"])
    cache = {}
    for item in items:
        for label, stage in item["stages"].items():
            _handoff(row, data, stage["start_tick"], item["index"], label, stage["eligible"], exposures, cache)
        for j, shot in enumerate(item["observations"], 1):
            _handoff(row, data, shot["tick"], item["index"], f"observe{j}",
                     item["stages"]["grasp"]["eligible"], exposures, cache)
        if item["closure_commanded"]:
            close = next(s for s in item["stages"]["grasp"]["segments"] if s["label"] == "close")
            _handoff(row, data, close["start_tick"], item["index"], "close",
                     item["stages"]["grasp"]["eligible"], exposures, cache)
    return row, data, actors


def _handoff(row, data, tick, index, label, eligible, exposures, cache):
    if tick not in cache:
        cache[tick] = _prefix_digest(_context(row, tick, exposures), data, tick)
    row["handoffs"][f"{index}.{label}"] = dict(**_stamp(tick), eligible=eligible,
        prior_command_count=tick, measured_state_count=tick+1, prefix_sha256=cache[tick])


def extract(folder, *, historical=False):
    return _read(folder, historical)[0]


def _differences(left, right, actors, tick):
    """Compare every measured sample up to the handoff, and commands strictly before it."""
    if tick < 0 or any(len(d["t"]) <= tick for d in (left, right)):
        raise ValueError("Incomplete handoff state")
    def absolute(name, end):
        return float(np.max(abs(left[name][:end]-right[name][:end]), initial=0.))

    def distance(name, end):
        a, b = (d[name][:end, :3] for d in (left, right))
        return float(np.max(np.linalg.norm(a-b, axis=1), initial=0.))

    def turn(name):
        a, b = (Rotation.from_quat(d[name][:tick+1, 3:]) for d in (left, right))
        return float((a.inv()*b).magnitude().max())

    errors = dict(reference=max(absolute(k, tick) for k in ("reference", "heading")),
                  reference_m_s=max(distance(k, tick) for k in ("velocity", "base_velocity")),
                  base_m=distance("base", tick+1), tcp_m=distance("tcp", tick+1),
                  actor_m=max(distance(k, tick+1) for k in actors), finger_m=absolute("fingers", tick+1),
                  joint_rad=max(absolute(k, tick+1) for k in ("arm", "tilt")), base_rad=turn("base"),
                  tcp_rad=turn("tcp"), actor_rad=max(turn(k) for k in actors))
    violations = [key for key, limit in LIMITS.items() if not errors[key] <= limit]
    violations += [key for key in ("phase", "segment", "cycle") if not np.array_equal(left[key][:tick], right[key][:tick])]
    return dict(maxima=errors, limits=LIMITS, violations=violations, passed=not violations)


def _compare(first, second):
    a, left, actors = first
    b, right, peers = second
    reasons = []
    if a["setup"] != b["setup"] or actors != peers:
        reasons.append("different_case_scene_or_settings")
    if not a["verified_route"] or not b["verified_route"]:
        reasons.append("unverified_route")
    if all(a["sha256"][k] == b["sha256"][k] for k in ("states.npz", "nmpc.csv")):
        reasons.append("duplicate_evidence")
    results = {}
    for key in sorted(set(a["handoffs"]) | set(b["handoffs"])):
        x, y = a["handoffs"].get(key), b["handoffs"].get(key)
        issues = list(reasons)
        if not x or not y:
            issues.append("missing_handoff")
        elif not x["eligible"] or not y["eligible"]:
            issues.append("ineligible_handoff")
        elif x["tick"] != y["tick"]:
            issues.append("different_handoff_time")
        if issues:
            results[key] = dict(passed=False, violations=issues)
        else:
            results[key] = dict(**_differences(left, right, actors, x["tick"]), tick=x["tick"],
                                identical_prefix=x["prefix_sha256"] == y["prefix_sha256"])
    return dict(offline_only=True, physical_replay_performed=False, left=a["directory"], right=b["directory"],
                handoffs=results)


def compare(first, second, *, historical=False):
    return _compare(_read(first, historical), _read(second, historical))


def _context(row, tick, exposures):
    return dict(protocol=PROTOCOL, setup=row["setup"], settle=row["sha256"]["settle.json"],
                tick=tick, prior_sensors=[row["sha256"][e["file"]] for e in exposures if e["tick"] < tick])


def _export(episode, key, path):
    row, data, _ = episode
    handoff = row["handoffs"].get(key)
    if not row["verified_route"] or not handoff or not handoff["eligible"]:
        raise ValueError("Only eligible, checked stage starts can be exported")
    tick = handoff["tick"]
    exposures = [e for item in row["targets"] for e in item["observations"]]
    meta = _context(row, tick, exposures)
    arrays = {k:v[:tick if k in COMMANDS else tick+1] for k, v in data.items()}
    for k in ("phase", "segment"):
        arrays[k] = np.asarray(arrays[k].tolist(), dtype=str)
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays, prefix_metadata=_bytes(meta).decode())
    verify_prefix(path, handoff["prefix_sha256"])


def verify_prefix(path, expected):
    """Bind a private extraction to the archived digest, without trusting its own checksum."""
    with np.load(path, allow_pickle=False) as raw:
        data = dict(raw)
    context = json.loads(data.pop("prefix_metadata").item())
    tick = context["tick"]
    if (type(tick) is not int or tick < 0 or context["protocol"] != PROTOCOL
            or any(len(v) != (tick if k in COMMANDS else tick+1) for k, v in data.items())
            or _prefix_digest(context, data, tick) != expected):
        raise ValueError("Prefix differs from the archived handoff")
    return tick


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--peer", type=Path, help="Check all common starts against another recorded episode")
    parser.add_argument("--historical", action="store_true", help="Allow legacy score-only records for inspection")
    parser.add_argument("--output", type=Path, help="New JSON report, otherwise stdout")
    parser.add_argument("--handoff", help="Private prefix to extract, e.g. 2.grasp or 1.transport")
    parser.add_argument("--prefix-out", type=Path, help="New NPZ file containing the measured history and commands")
    args = parser.parse_args(argv)
    if (bool(args.handoff) != bool(args.prefix_out)
            or (args.peer or args.handoff) and len(args.folders) != 1):
        parser.error("--peer or --handoff with --prefix-out requires a single source episode")
    if args.output and (args.output.exists() or args.prefix_out == args.output):
        parser.error("Use a new report path distinct from the prefix")
    # Release the full telemetry after each source in a batch.
    if args.peer or args.handoff:
        source = _read(args.folders[0], args.historical)
        rows = [source[0]]
    else:
        rows = [extract(folder, historical=args.historical) for folder in args.folders]
    out = dict(protocol=PROTOCOL, episodes=rows)
    if args.peer:
        peer = _read(args.peer, args.historical)
        out["episodes"].append(peer[0])
        out["comparison"] = _compare(source, peer)
    if args.handoff:
        _export(source, args.handoff, args.prefix_out)
    text = json.dumps(out, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text+"\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
