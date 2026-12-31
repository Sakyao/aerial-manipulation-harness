"""Read-only sensitivity audit of the three frozen X650 recovery matrices.

No physics, model inference or additional selection of seeds.
The original offline verifiers determine eligibility and the original outcomes.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VERSION = "x650-recovery-robustness-v1"
START, HANDOFF, HZ = 2100, 3870, 120
RULES = ("continue", "feedback")
STUDIES = {
    "k1": (("K1",), range(501, 511), {
        "rules": ("x650-k1-carry-recovery-v1", RULES),
        "vlm": ("x650-k1-carry-vlm-preview-v1", ("direct", "harness", "preview"))}),
    "transfer": (("A1", "I1"), range(701, 706), {
        "rules": ("x650-l1-transfer-recovery-v1", RULES),
        "preview": ("x650-l1-transfer-recovery-v1", ("preview",))}),
    "agent": (("K1", "A1", "I1"), range(911, 914), {
        "agent": ("x650-rgb-agent-v2", ("continue", "preview", "compact"))}),
}
# Independent exact checks and their intersection. Never redefine the original tolerance.
MOTION = ("state", "reference")
CONTROL = MOTION + ("thrust", "compensation")
PICK = ("grasp_rgb", "grasp_depth", "grasp_calibration", "grasp_mask", "point_answers")
PUBLIC = ("handoff_rgb", "handoff_depth", "handoff_calibration", "public_bytes")
TIERS = dict(original=(), exact_motion=MOTION, exact_control=CONTROL, exact_grasp=PICK,
             exact_handoff_rgb=("handoff_rgb",), exact_public=("public_bytes",),
             exact_control_public=CONTROL+PUBLIC, exact_control_inputs=CONTROL+PICK+("public_bytes",),
             exact_joint=CONTROL+PICK+PUBLIC,
             exact_joint_allocation=CONTROL+PICK+PUBLIC+("allocation",))


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _read(path):
    _require(path.is_file() and not path.is_symlink(), f"Missing or linked {path.name}")
    return json.loads(path.read_bytes())


def _conditions(job):
    return ("nominal", "short" if job == "K1" else "lateral")


def _matrix(study, roots):
    """No partial plans, replacement seeds, alternative methods or duplicate slots."""
    jobs, seeds, roles = STUDIES[study]
    _require(len(roots) == len(roles), f"Expected these raw batches: {list(roles)}")
    plans, units, notes = {}, defaultdict(dict), []
    if study != "agent":
        notes.append("Original process IDs exist without separate archived per-child exit receipts.")
    for root in roots:
        data = _read(root/"schedule.json")
        cfg = data["config"]
        choices = [role for role, (version, _) in roles.items() if cfg["protocol"] == version
                   and (study != "transfer" or cfg.get("arm") == role)]
        _require(len(choices) == 1 and choices[0] not in plans, "Wrong or repeated study arm")
        role = choices[0]
        _require(sorted(data["seeds"]) == list(seeds)
                 and all(type(s) is int for s in data["seeds"])
                 and sorted(data.get("jobs", [cfg.get("job")])) == sorted(jobs), "Wrong registered jobs/seeds")
        _require(cfg["execution"] == "fresh_kit_per_episode" and cfg["hz"] == HZ
                 and cfg["handoff_tick"] == HANDOFF and cfg["retries"] == 0, "Incompatible physical schedule")
        expected = {(j,s,c,a) for j,s,a in product(jobs,seeds,roles[role][1]) for c in _conditions(j)}
        for i, item in enumerate(data["episodes"]):
            j, s, c, a = item.get("job", cfg.get("job")), item["seed"], item["condition"], item["agent"]
            _require(type(s) is int and (j,s,c,a) in expected, "Duplicate or substituted matrix cell")
            expected.remove((j,s,c,a))
            units[j,s][c,a] = (role, root/f"item_{i:04d}", item)
        _require(not expected, f"Missing {len(expected)} scheduled cells")
        for name in ("sources_sha256", "solver_sha256"):
            if not cfg.get(name):
                notes.append(f"{role}: no archived {name}")
        if "model" in cfg and not cfg.get("perception", {}).get("checkpoint"):
            notes.append(f"{role}: no archived weights or processor fingerprint")
        plans[role] = dict(root=root, config=cfg, schedule_sha256=sha256((root/"schedule.json").read_bytes()).hexdigest())
        expected_dirs = {f"item_{i:04d}" for i in range(len(data["episodes"]))}
        _require(not ({p.name for p in root.glob("item_*")} - expected_dirs), "Unexpected episode folder")
    return plans, units, notes


def _original(study, plans, notes):
    """Always use the native raw-archive verifier, never a saved aggregate."""
    roots = {role: p["root"] for role, p in plans.items()}
    if study == "k1":
        from scripts import compare_x650_recovery
        report = compare_x650_recovery.audit(roots["rules"], roots["vlm"], list(STUDIES[study][1]))
        return {("K1", g["seed"]): g["eligible"] for g in report["groups"]}
    if study == "transfer":
        from ambench_harness.x650 import transfer_recovery
        report = transfer_recovery.verify([roots["rules"], roots["preview"]])
        if not report["sources_match_local"]:
            notes.append("Transfer verification differs from archived sources_sha256; use the frozen code for publication.")
        return {(j, g["seed"]): g["matched"] for j, groups in report["groups"].items() for g in groups}
    from scripts import x650_agent_trial
    report = x650_agent_trial.verify(roots["agent"])
    archived = roots["agent"]/"agent.json"
    if archived.exists():
        _require(_read(archived) == report, "Agent aggregate differs from original replay")
    return {(g["job"], g["seed"]): g["matched"] for g in report["matches"]}


def _arrays(path):
    _require(not path.is_symlink(), f"Linked {path.name}")
    with np.load(path, allow_pickle=False) as raw:
        return dict(raw)


def _allocation(path, count):
    header = [f"{kind}_{axis}" for kind in ("raw", "corrected", "allocated")
              for axis in ("fx", "fy", "fz", "mx", "my", "mz")]
    _require(not path.is_symlink(), "Linked allocation log")
    with path.open() as stream:
        _require(stream.readline().lstrip("# ").strip().split(",") == header, "Unrecognized allocation columns")
        a = np.loadtxt(stream, delimiter=",", ndmin=2)
    _require(a.shape == (count+HZ, 18) and np.isfinite(a).all(), "Incomplete allocation log")
    return a


def _episode(role, folder, item):
    """Preserve missing evidence separately from identical measurements."""
    _require(not folder.is_symlink(), "Linked episode")
    row = _read(folder/"recovery.json")
    _require(row["item"] == item, "Episode outside scheduled slot")
    excluded = row["excluded"]
    reached = excluded is None
    _require(reached or excluded in ("no_grasp", "handoff_not_realized"), "Unknown exclusion")
    gaps = []
    job = item.get("job", "K1")
    if not (folder/f"{job}_native_{item['seed']}.usda").is_file():
        gaps.append("original_scene_layer_unavailable")
    views = [_arrays(folder/name) for name in ("wrist_initial.npz", "wrist.npz") if (folder/name).is_file()]
    if not views:
        gaps.append("missing_grasp_image")
    elif any(not {"rgb","depth","mask","K","camera_to_world"} <= set(r) for r in views):
        gaps.append("incomplete_grasp_image")
    trace = _arrays(folder/"trace.npz") if (folder/"trace.npz").is_file() else {}
    if trace:
        for name, width in (("states",17), ("flight",29), ("velocities",3)):
            if name not in trace:
                gaps.append(f"missing_{name}")
                continue
            a = trace[name]
            _require(a.ndim == 2 and a.shape[1] == width and np.isfinite(a).all(), f"Invalid {name} layout")
        if not reached:
            gaps.append("original_grasp_route_not_replayed")
            if len(trace.get("flight", ())) == HANDOFF:
                gaps.append("no_boundary_flight_state")
    elif excluded == "no_grasp" and len(views) == 1:
        gaps.append("initial_refusal_no_post_settle_motion")
    else:
        gaps.append("missing_motion_trace")
    if excluded == "no_grasp" and len(views) == 2:
        gaps.append("rejected_after_reobservation")
    if not reached and row["config"].get("video") and (folder/"overview.mp4").is_file():
        gaps.append("early_video_not_replayed")
    allocation = None
    if (folder/"allocation.csv").is_file():
        try:
            allocation = _allocation(folder/"allocation.csv", row["nmpc"]["solves"]-HZ)
        except (ValueError, OSError, KeyError, TypeError):
            gaps.append("unsupported_allocation_log")
    else:
        gaps.append("no_allocation_log")
    public = row["files"].get("public.json") if (folder/"public.json").is_file() else None
    if public:
        _require(sha256((folder/"public.json").read_bytes()).hexdigest() == public, "Changed public packet")
    handoff = _arrays(folder/"wrist_handoff.npz") if (folder/"wrist_handoff.npz").is_file() else None
    if reached and not (public and handoff and {"rgb","depth","K","camera_to_world"} <= set(handoff)):
        gaps.append("missing_handoff_packet_or_image")
    points = None
    if role == "agent":
        points = tuple(v["response"]["receipt"]["response"]["raw"] for v in _read(folder/"points.json"))
        _require(len(points) == len(views), "Point/image count mismatch")
    success = valid = None
    if reached:
        success = row["final"]["success"]
        valid = True if item["agent"] in RULES else _read(folder/"decision.json")["valid"]
        _require(type(success) is type(valid) is bool, "Missing physical verdict or decision validity")
    meta = dict(role=role, folder=folder.name, condition=item["condition"], agent=item["agent"],
                excluded=excluded, gaps=gaps, views=len(views), physical=success, valid=valid)
    return dict(meta=meta, trace=trace, allocation=allocation, views=views, public=public, handoff=handoff,
                points=points)


def _peak(left, right):
    return float(np.max(np.abs(np.asarray(left, float)-right)))


def _trace_pair(a, b, end, flags, peaks):
    """State at end precedes the decision. Never include the action at end."""
    left, right = a["trace"], b["trace"]
    def compare(key, n, fields):
        ok = None
        if key not in left or key not in right:
            return ok
        length = min(n, len(left[key]), len(right[key]))
        if length == 0:
            return ok
        x, y = left[key][:length], right[key][:length]
        for name, columns in fields.items():
            peaks[name] = _peak(x[:,columns], y[:,columns])
        if length == n:
            ok = all(peaks[k] == 0. for k in fields)
        return ok

    state = compare("states", end+1, dict(time_s=0, object_m=slice(1,4), object_quat=slice(4,8), tcp_m=slice(8,11),
                                          tcp_quat=slice(11,15), finger_m=slice(15,17)))
    base = compare("flight", end+1, dict(flight_time_s=0, base_m=slice(2,5), base_quat=slice(5,9),
                                         arm_tilt_rad=slice(9,16)))
    flags["state"] = None if state is None or base is None else (state and base)
    ref = compare("flight", end, dict(phase=1, reference_m=slice(16,19), yaw_rad=19, grip_m=20))
    velocity = compare("velocities", end, dict(velocity_m_s=slice(0,3)))
    flags["reference"] = None if ref is None or velocity is None else (ref and velocity)
    flags["thrust"] = compare("flight", end, dict(thrust_n=slice(22,26)))
    flags["compensation"] = compare("flight", end, dict(bias_n=26, bias_nm=slice(27,29)))
    flags["allocation"] = None
    n = HZ + end
    if all(r["allocation"] is not None and len(r["allocation"]) >= n for r in (a,b)):
        x, y = (r["allocation"][:n].reshape(n,3,6) for r in (a,b))
        peaks.update(wrench_force_n=_peak(x[:,:,:3],y[:,:,:3]), wrench_torque_nm=_peak(x[:,:,3:],y[:,:,3:]))
        flags["allocation"] = np.array_equal(x,y)


def _pictures(left, right, prefix, flags, peaks, mask=False):
    """All pictures must match. NaNs in the same depth pixel are equal."""
    names = ["rgb", "depth", "calibration"] + (["mask"] if mask else [])
    for label in names:
        flags[prefix+label] = None
    if not left or not right:
        return
    if len(left) != len(right):
        for label in names:
            flags[prefix+label] = False
    for label, keys in (("rgb", ("rgb",)), ("depth", ("depth",)), ("calibration", ("K","camera_to_world")),
                        ("mask", ("mask",))):
        if label not in names or any(k not in view for k in keys for view in (*left,*right)):
            continue
        equal = len(left) == len(right)
        for x, y in zip(left, right):
            for k in keys:
                u, v = x[k], y[k]
                if k != "depth":
                    _require(np.isfinite(u).all() and np.isfinite(v).all(), f"Nonfinite {prefix+k}")
                equal &= np.array_equal(u, v, equal_nan=True)
                if u.shape != v.shape:
                    continue
                if k == "depth":
                    both = np.isfinite(u) & np.isfinite(v)
                    mismatch = np.count_nonzero(np.isfinite(u) != np.isfinite(v))
                    key = prefix+"depth_finite_mismatch_px"
                    peaks[key] = max(peaks.get(key, 0), int(mismatch))
                    if not both.any():
                        continue
                    values = {"depth_m": _peak(u[both],v[both])}
                elif k == "camera_to_world":
                    values = {"camera_translation_m": _peak(u[:3,3],v[:3,3]),
                              "camera_rotation": _peak(u[:3,:3],v[:3,:3])}
                elif k == "mask":
                    values = {"mask_mismatch_px":int(np.count_nonzero(u != v))}
                else:
                    values = {k:_peak(u,v)}
                for key, value in values.items():
                    peaks[prefix+key] = max(peaks.get(prefix+key, 0.), value)
        flags[prefix+label] = bool(equal)


def _pair(key, a, b):
    same = a["meta"]["condition"] == b["meta"]["condition"]
    end = HANDOFF if same else START
    flags, peaks = {}, {}
    _trace_pair(a,b,end,flags,peaks)
    _pictures(a["views"], b["views"], "grasp_", flags, peaks, mask=True)
    if a["points"] is not None or b["points"] is not None:
        flags["point_answers"] = a["points"] == b["points"]
    if same:
        _pictures([a["handoff"]] if a["handoff"] else [], [b["handoff"]] if b["handoff"] else [],
                  "handoff_", flags, peaks)
        flags["public_bytes"] = a["public"] == b["public"] if a["public"] and b["public"] else None
    def label(row):
        return row["meta"]["condition"]+"/"+row["meta"]["agent"]
    return dict(job=key[0], seed=key[1], left=label(a), right=label(b), through=end,
                flags=flags, maxima=peaks)


def _all_exact(pairs, fields, *, used=False):
    for pair in pairs:
        for key in fields:
            if pair["through"] == START and key in PUBLIC:
                continue  # Disturbed and nominal handoff inputs intentionally differ.
            if key == "point_answers" and key not in pair["flags"]:
                continue  # K1 and transfer have no model-selected grasp point.
            if used and key == "grasp_rgb" and "point_answers" not in pair["flags"]:
                continue  # Only the integrated agent consumes RGB at the upstream pick.
            if pair["flags"].get(key) is not True:
                return False
    return bool(pairs)


def _criteria(pairs):
    """One exact subset per whole seed across both conditions and all arms."""
    return {name: _all_exact(pairs, fields, used=name=="exact_control_inputs")
            for name, fields in TIERS.items()}


def _effects(job, agents, groups):
    """Every contrast uses distinct matched seeds. Both forms count invalid replies in n."""
    rows = []
    for cond, (left,right) in product(_conditions(job), combinations(agents,2)):
        def values(group):
            return tuple(group["episodes"][cond, agent]["meta"] for agent in (left,right))

        def local(group):
            names = {f"{cond}/{left}", f"{cond}/{right}"}
            pair, = (r for r in group["pairs"] if {r["left"], r["right"]} == names)
            return _all_exact([pair], TIERS["exact_joint"])

        eligible = [g for g in groups if g["matched"]]
        for tier in (*TIERS, "exact_two_this_condition"):
            subset = [g for g in eligible if local(g)] if tier == "exact_two_this_condition" else [
                g for g in eligible if g["tiers"][tier]]
            pairs = [values(g) for g in subset]
            n = len(subset)
            for kind in ("valid_delivery", "physical_delivery"):
                def success(row):
                    return row["physical"] and (kind == "physical_delivery" or row["valid"])
                wins = sum(success(b) and not success(a) for a,b in pairs)
                losses = sum(success(a) and not success(b) for a,b in pairs)
                rows.append(dict(job=job, condition=cond, left=left, right=right, tier=tier, endpoint=kind,
                    scheduled=len(groups), original_matched=len(eligible), n=n,
                    seeds="|".join(str(g["seed"]) for g in subset),
                    left_completed=sum(success(a) for a,b in pairs), right_completed=sum(success(b) for a,b in pairs),
                    left_invalid=sum(not a["valid"] for a,b in pairs), right_invalid=sum(not b["valid"] for a,b in pairs),
                    gained=wins, lost=losses, delta_right_minus_left=(wins-losses)/n if n else None))
    return rows


def _summary(pairs):
    maxima, flags = {}, defaultdict(Counter)
    for pair in pairs:
        for k,v in pair["maxima"].items():
            if k not in maxima or v > maxima[k]["value"]:
                maxima[k] = dict(value=v, seed=pair["seed"], left=pair["left"], right=pair["right"])
        for k,v in pair["flags"].items():
            flags[k]["missing" if v is None else "equal" if v else "different"] += 1
    return dict(pair_count=len(pairs), maxima=maxima, checks=dict(flags))


def _audit(study, roots):
    plans, units, notes = _matrix(study, roots)
    jobs, seeds, roles = STUDIES[study]
    agents = [a for _, methods in roles.values() for a in methods]
    failures = []
    try:
        original = _original(study, plans, notes)
        _require(set(original) == set(units), "Original verifier omitted a matrix cell")
    except Exception as exc:
        original = {}
        failures.append(f"Original verification unavailable: {type(exc).__name__}: {exc}")
    report = dict(version=VERSION, study=study, schedules={k:v["schedule_sha256"] for k,v in plans.items()},
                  planned_episodes=sum(map(len, units.values())), planned_units=len(units), limitations=notes,
                  failures=failures, jobs={}, episodes=[], units=[], pairs=[], effects=[])
    for job in jobs:
        groups = []
        for seed in seeds:
            key = job, seed
            data = {}
            for label, (role, path, item) in sorted(units[key].items()):
                try:
                    row = _episode(role, path, item)
                    data[label] = row
                    meta = row["meta"]
                except Exception as exc:
                    failures.append(f"{role}/{path.name}: {type(exc).__name__}: {exc}")
                    meta = dict(role=role, folder=path.name, condition=label[0], agent=label[1],
                                excluded="unknown", gaps=["unreadable_episode"])
                report["episodes"].append(dict(job=job, seed=seed, **meta))
            pairs = [_pair(key,x,y) for x,y in combinations(data.values(),2)]
            complete = len(data) == len(units[key])
            matched = original.get(key)
            if matched and (not complete or any(r["meta"]["excluded"] for r in data.values())):
                failures.append(f"{job}-{seed}: inconsistent eligibility")
                matched = None
            group = dict(seed=seed, matched=matched, episodes={k:dict(meta=r["meta"]) for k,r in data.items()},
                         tiers=_criteria(pairs) if matched else {}, pairs=pairs)
            report["units"].append(dict(job=job,seed=seed,matched=matched,tiers=group["tiers"]))
            report["pairs"].extend(pairs)
            groups.append(group)
        records = [r for r in report["episodes"] if r["job"] == job]
        eligible = [g for g in groups if g["matched"]]
        stats = dict(episodes=len(records), excluded=Counter(r["excluded"] for r in records if r["excluded"]),
                     episodes_with_gaps=sum(bool(set(r["gaps"])-{"initial_refusal_no_post_settle_motion"})
                                            for r in records),
                     evidence_gaps=Counter(k for r in records for k in r["gaps"]),
                     diagnostics={})
        for stage, tick in (("before_deviation", START), ("before_choice", HANDOFF)):
            stats["diagnostics"][stage] = _summary([r for g in groups for r in g["pairs"] if r["through"] == tick])
            if not failures:
                stats["diagnostics"][stage+"_matched"] = _summary(
                    [r for g in eligible for r in g["pairs"] if r["through"] == tick])
        if not failures:
            stats["n_by_tier"] = {name:sum(g["tiers"][name] for g in eligible) for name in TIERS}
            report["effects"].extend(_effects(job, agents, groups))
        report["jobs"][job] = stats
    report["diagnostic_only"] = bool(failures)
    if failures:
        report["effects"].clear()
        for stats in report["jobs"].values():
            stats.pop("n_by_tier",None)
            for k in list(stats["diagnostics"]):
                if k.endswith("_matched"):
                    del stats["diagnostics"][k]
    return report


def _tsv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    roots, out = [p.resolve() for p in args.input], args.output.resolve()
    _require(not out.exists() and not any(out == p or p in out.parents for p in roots),
             "Choose a new directory outside the raw archives")
    try:
        report = _audit(args.study, roots)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        report = dict(version=VERSION, study=args.study, diagnostic_only=True,
                      failures=[f"{type(exc).__name__}: {exc}"])
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    out.mkdir(parents=True, exist_ok=False)
    (out/"robustness.json").write_text(text+"\n", encoding="utf-8")
    _tsv(out/"effects.tsv", report.get("effects",[]))
    _tsv(out/"episodes.tsv", [dict(r, diagnostic_only=report["diagnostic_only"], gaps=",".join(r["gaps"]))
                              for r in report.get("episodes",[])])
    _tsv(out/"pairs.tsv", [dict(diagnostic_only=report["diagnostic_only"],job=r["job"],seed=r["seed"],
           left=r["left"],right=r["right"],through=r["through"],
           **{"equal_"+k:v for k,v in r["flags"].items()}, **r["maxima"]) for r in report.get("pairs",[])])
    print(json.dumps(dict(diagnostic_only=report["diagnostic_only"], failures=report["failures"][:4],
        limitations=report.get("limitations",[]), counts={k:v.get("n_by_tier") for k,v in report.get("jobs",{}).items()})))
    return int(report["diagnostic_only"])


if __name__ == "__main__":
    sys.exit(main())
