"""Isolated, post-hoc X650 L1 release reference study on the frozen H2 visual flights."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import cross_study as h2, delivery, l1
from ambench_harness.x650.delivery import HZ, TICKS

PROTOCOL = "x650-h2-release-5mm-v1"
JOBS = ["K1", "A1", "I1"]
SEEDS = list(range(401, 411))
START, OPEN, RETREAT, END = [round(s*HZ) for s in (32.25, 35.25, 37.25, 40.35)]
SCRIPT = Path(__file__).resolve()
# The original schedule pins the solver build and the eleven H2 execution files.
# Pin the two benchmark judging modules from the freeze-cross-v1 manifest separately.
REFERENCE = "33e17bb27d6b96e450aee7bd6118665628e500fd753ed23a87366e81395a6185"
JUDGE = {"transfer.py": "8e83adc578ea6ab68e6a95e708dd1bc6bc2a68a427cd3dc5d263936f49d97c54",
         "missions.py": "2909ca911539da125a68b54b45ca18458d28c187b068c79c6d3fa6777bc3260e"}
load = h2.load


def _smooth(t, start, end):
    # S'(u) = x² (36 - 28 x), x=u(1-u). Peak 29/16 at u=.5.
    u = np.clip((t-start)/(end-start), 0., 1.)
    return delivery._blend(t, start, end) + 2*(u*(1-u))**3*(1-2*u)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _check_z(t, p, v, *, low):
    """Check both the continuous reference and the actual 120 Hz feedforward."""
    desc, rise = (.123, .170) if low else (.113, .160)
    smooth, peak = (_smooth, 29/16) if low else (delivery._blend, 15/8)
    ref_z = p[START, 2]-desc*smooth(t, 32.25, 34.5)+rise*smooth(t, 37.25, 40.35)
    _check(np.max(abs(p[START:, 2]-ref_z[START:])) <= 1.e-10, "Unexpected L1 height profile")
    _check(np.max(abs(v-np.gradient(p, 1./HZ, axis=0))) <= 1.e-10, "Invalid velocity reference")
    bound = max(desc/2.25, rise/3.10)*peak
    _check(bound <= .10 and np.max(np.linalg.norm(v[START:], axis=1)) <= bound+1.e-10,
           "Lower or retreat exceeds speed limit")


def lower_reference(plan):
    """Return a new Z reference, retaining both bends and all original phase times."""
    t, phase, pos, vel, yaw, grip = plan
    shapes = [(TICKS,), (TICKS,), (TICKS, 3), (TICKS, 3), (TICKS,), (TICKS,)]
    _check(all(a.shape == s and np.isfinite(a).all() for a, s in zip(plan, shapes, strict=True))
           and np.array_equal(t, np.arange(5040)/120)
           and np.array_equal(phase, np.searchsorted([17.5, 32.25, 35.25, 37.25], t, side="right"))
           and not np.ptp(pos[START:, :2], axis=0).any() and np.ptp(yaw[START:]) == 0
           and np.array_equal(grip[START:], .031 * delivery._blend(t[START:], 35.25, 35.75)),
           "Expected a complete frozen L1 flight")
    _check_z(t, pos, vel, low=False)
    p, v = pos.copy(), vel.copy()
    s = t[START:END]
    p[START:END, 2] = pos[START, 2]-.123*_smooth(s, 32.25, 34.5)+.170*_smooth(s, 37.25, 40.35)
    # A central difference changes the boundary velocity as well as interior samples.
    v[START:END+1, 2] = np.gradient(p[:, 2], 1./HZ)[START:END+1]
    _check_z(t, p, v, low=True)
    return t, phase, p, v, yaw, grip


@contextmanager
def lowered():
    original = delivery.trajectory

    def trajectory(model, start, arm, grasp, destination, **kwargs):
        plan = original(model, start, arm, grasp, destination, **kwargs)
        # A provisional active-view plan is executed only up to the next exposure.
        return plan if grasp is None else lower_reference(plan)

    delivery.trajectory = trajectory
    try:
        yield
    finally:
        delivery.trajectory = original


def reference_plan(path):
    plan = load(path/"schedule.json")
    _check(digest(path/"schedule.json") == REFERENCE and plan["protocol"] == h2.PROTOCOL
           and plan["jobs"] == JOBS and plan["seeds"] == SEEDS and plan["video"] is False
           and plan["items"] == h2.schedule(JOBS, SEEDS), "Wrong H2 archive or seed grid")
    return plan


def _judge_files():
    folder = Path(h2.__file__).resolve().parents[1]/"unified"
    return {f: digest(folder/f) for f in JUDGE}


def _check_build(original, solver):
    _check(h2._sources() == original["sources"] and _judge_files() == JUDGE
           and h2._build_hashes(solver) == original["solver_files"],
           "Run requires the frozen H2 execution sources, judge and native solver")


def _selection(original, jobs, seeds):
    _check(jobs and seeds and set(jobs) <= set(JOBS) and set(seeds) <= set(SEEDS)
           and len(set(jobs)) == len(jobs) and len(set(seeds)) == len(seeds)
           and all(type(seed) is int for seed in seeds), "Expected unique H2 jobs and seeds")
    return [(i, item) for i, item in enumerate(original["items"]) if item["upstream"] == "feedback"
            and item["job"] in jobs and item["seed"] in seeds]


def _plan(ref, original, jobs, seeds):
    items = [dict(h2_index=i, item=item, receipt=digest(ref/item["directory"]/"cross.json"))
             for i, item in _selection(original, jobs, seeds)]
    return dict(protocol=PROTOCOL, jobs=jobs, seeds=seeds, reference=REFERENCE, video=True,
                nominal_mm=5, profile="septic_29_16", script_sha256=digest(SCRIPT),
                judge=JUDGE, sources=original["sources"], solver_files=original["solver_files"], items=items)


def _files(folder, new):
    extensions = {".json", ".npz", ".csv", ".mp4"}
    if new:
        extensions.update((".usda", ".png"))
    return {p.name: digest(p) for p in folder.iterdir() if p.is_file() and p.suffix in extensions
            and p.name != ("height.json" if new else "cross.json")}


def _receipt(root, entry, index, seen, *, new):
    item = entry["item"]
    path = root/item["directory"]
    receipt = load(path/("height.json" if new else "cross.json"))
    _check(receipt["item"] == item and receipt["index"] == (index if new else entry["h2_index"])
           and receipt["schedule_sha256"] == digest(root/"schedule.json")
           and receipt["files"] == _files(path, new) and not (path/"failure.txt").exists()
           and type(receipt["pid"]) is int and receipt["pid"] > 0 and receipt["pid"] not in seen,
           f"Invalid episode, checksum or child pid at {path}")
    seen.add(receipt["pid"])
    if new:
        _check(receipt["reference_receipt"] == entry["receipt"], "Changed H2 reference receipt")
    case = load(path/"case.json")
    _check(case["scene"] == f"{item['job']}_native_{item['seed']}", "Wrong native scene")
    scene = load(path/(case["scene"]+".json"))
    _check(scene["layer_sha256"] == digest(path/(case["scene"]+".usda")), "Scene layer mismatch")
    return path


def _child(args):
    root = args.output
    original, plan = reference_plan(args.reference), load(root/"schedule.json")
    _check(plan == _plan(args.reference, original, plan["jobs"], plan["seeds"]), "Changed study plan")
    _check_build(original, args.arc_solver)
    entry = plan["items"][args.index]
    item = entry["item"]
    folder = root/item["directory"]
    _check(not folder.exists(), "Refusing to replace an earlier flight")
    factory, argv = l1.make_control, sys.argv
    try:
        l1.make_control = lambda plant, *a, **kw: h2._instrument(
            factory(plant, *a, **kw), folder, plant.stock_pose)
        sys.argv = [argv[0], "--job", item["job"], "--seed", str(item["seed"]), "--output", str(folder),
                    "--device", "cpu", "--arc-native", "--fast-control", "--arc-solver", str(args.arc_solver),
                    "--kit-root", str(args.kit_root), "--observation-policy", "feedback", "--slew-reference",
                    "--timing", "--active-view", "--video", "--carry-offset-m", str(h2.CARRY[item["carry"]])]
        with lowered():
            l1.main()
    finally:
        l1.make_control, sys.argv = factory, argv


def _write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def run(args):
    ref, root, solver = args.reference.resolve(), args.output.resolve(), args.arc_solver.resolve()
    cache = args.kit_root.resolve() if args.kit_root else root/"kit"
    _check(not root.is_relative_to(ref) and not cache.is_relative_to(ref), "Reference is read-only")
    original = reference_plan(ref)
    _check_build(original, solver)
    plan = _plan(ref, original, args.jobs, args.seeds)
    if args.resume:
        _check(load(root/"schedule.json") == plan, "Cannot resume a different experiment")
    else:
        root.mkdir(parents=True, exist_ok=False)
        _write(root/"schedule.json", plan)
    cache.mkdir(parents=True, exist_ok=True)
    seen, baseline = set(), set()
    for i, entry in enumerate(plan["items"]):
        folder = root/entry["item"]["directory"]
        _receipt(ref, entry, i, baseline, new=False)
        if args.resume and (folder/"height.json").is_file():
            _receipt(root, entry, i, seen, new=True)
            continue
        if folder.exists():
            raise FileExistsError(f"Unsealed episode {folder}, refusing to overwrite")
        print(PROTOCOL, i+1, "/", len(plan["items"]), entry["item"]["directory"], flush=True)
        cmd = [sys.executable, "-u", str(SCRIPT), "_child", "--reference", str(ref), "--index", str(i),
               "--output", str(root), "--arc-solver", str(solver), "--kit-root", str(cache)]
        with subprocess.Popen(cmd) as child:
            if child.wait() or (folder/"failure.txt").exists() or not (folder/"result.json").is_file():
                raise RuntimeError(f"Incomplete episode at {folder}, original evidence retained")
            _write(folder/"height.json", dict(index=i, item=entry["item"], pid=child.pid, parent_pid=os.getpid(),
                   schedule_sha256=digest(root/"schedule.json"), reference_receipt=entry["receipt"],
                   files=_files(folder, True)))
        _receipt(root, entry, i, seen, new=True)
    report = verify(ref, [root])
    if not (root/"release_summary.json").exists():
        _write(root/"release_summary.json", report)
    print(json.dumps(report["summary"], indent=2), flush=True)


def _diff(a, b):
    if a.shape != b.shape:
        raise ValueError("Incompatible prefix lengths")
    mismatch = np.flatnonzero(np.any(a != b, axis=1))
    return dict(exact=not len(mismatch), first_tick=int(mismatch[0]) if len(mismatch) else None,
                max_abs=float(np.max(abs(a-b))))


def _prefix(left, right):
    from ambench_harness.x650.compare_carry import _compare_frames
    if any(left[k] != right[k] for k in ("case", "scene", "mass")):
        raise ValueError("Different work order, physical layer, target geometry or mass")
    frames = _compare_frames(left["frames"], right["frames"])
    checks = dict(camera=frames["policy_inputs_exact"], settle=left["settle"] == right["settle"],
                  reset=np.array_equal(left["reset"], right["reset"]))
    info = dict(camera=frames, checks=checks, matched=False)
    if any(row["record"]["outcome"] == "no_grasp" for row in (left, right)):
        return dict(info, reason="no_grasp")
    checks["same_grasp"] = left["record"]["planned_grasp"] == right["record"]["planned_grasp"]
    checks["pick_warm"] = all(np.array_equal(v, right["warm"][k]) for k, v in left["warm"].items())
    differences = {k: _diff(left[k][:START], right[k][:START])
                   for k in ("states", "flight", "inputs", "allocation")}
    checks["exact_prefix"] = all(v["exact"] for v in differences.values())
    # At 32.25 s the state is sampled before the first changed velocity reference.
    checks["boundary_measured"] = all(np.array_equal(left[k][START, :n], right[k][START, :n])
                                      for k, n in (("states", 17), ("flight", 22), ("inputs", 35)))
    old, new = left["flight"], right["flight"]
    nominal = old[:, 0], old[:, 1], old[:, 16:19], left["inputs"][:, 35:], old[:, 19], old[:, 20]
    modified = lower_reference(nominal)
    xyz_error = float(np.max(abs(new[:, 16:19]-modified[2])))
    v_error = float(np.max(abs(right["inputs"][:, 35:]-modified[3])))
    checks["reference_only_z"] = (max(xyz_error, v_error) <= 1.e-9
                                   and np.array_equal(old[:, 19:21], new[:, 19:21]))
    checks["plant_responded"] = not np.array_equal(old[START+1:, 2:16], new[START+1:, 2:16])
    eligible = all(row["verified"]["eligible_starts"]["place"] for row in (left, right))
    info.update(differences=differences, max_position_error_m=xyz_error, max_velocity_error_m_s=v_error,
                matched=eligible and all(checks.values()), both_eligible=eligible, reason=None)
    if not eligible:
        info["reason"] = "no_common_lower_entry"
    elif not info["matched"]:
        info["reason"] = ",".join(k for k, v in checks.items() if not v)
    return info


def _physical(row):
    """Judge-relative bottom clearance and drift, never fed back to control."""
    from ambench_harness.unified import missions
    from ambench_harness.unified.transfer import PlacementJudge
    from ambench_harness.x650.model import X650Model
    from ambench_harness.x650.search import calibrated_hand

    case, scene, a, xyz = row["case"], row["scene"], row["states"], row["object"]
    name, events = case["target"], row["record"]["event_ticks"]
    hand = calibrated_hand(X650Model("tilt"))
    judge = PlacementJudge(case, scene["sizes"][name], scene.get("support_vertices", {}).get(name))
    ori = Rotation.from_quat(a[:, 4:8])*missions.rotation(scene["rotations"][name]).inv()
    support = case["destination"][2]

    def gap(i):
        extent = abs(ori[i].as_matrix())@(judge.size/2)
        return float(1000*(missions.support_height(xyz[i], ori[i], extent, judge.vertices)-support))

    def landmark(i):
        return None if i is None else dict(tick=i, gap_mm=gap(i), tcp_z_mm=float(a[i, 10]*1000.),
                                            travel_mm=float(1000*a[i, 15:].sum()))

    s = events.get("place_stable_from")
    release = events.get("released")
    data = dict(event_ticks=events, before_open=landmark(OPEN), released=landmark(release),
                stable_from=landmark(s), final=landmark(TICKS-1), first_disturbance=None,
                min_gap_before_open_mm=min(gap(i) for i in range(START, OPEN+1)))
    for label, sl in (("lower", slice(START, OPEN)), ("retreat", slice(RETREAT, TICKS))):
        v = row["inputs"][sl, 35:]
        tcp = np.diff(a[sl, 8:11], axis=0)*HZ
        data[label] = dict(peak_reference_m_s=float(np.linalg.norm(v, axis=1).max()),
                           peak_measured_tcp_m_s=float(np.linalg.norm(tcp, axis=1).max()))
    if s is None:
        return data
    turn = (ori[s].inv()*ori[RETREAT:]).magnitude()
    shift = np.linalg.norm(xyz[RETREAT:]-xyz[s], axis=1)
    data.update(max_retreat_shift_mm=float(shift.max()*1000), max_retreat_angle_rad=float(turn.max()))
    for k, i in enumerate(range(RETREAT, TICKS)):
        judge.attitude = ori[i]
        tip = a[i, 8:11]+Rotation.from_quat(a[i, 11:15]).apply(hand.tip_offset)
        inside, supported, _ = judge.conditions(xyz[i], tip)
        opened = bool(a[i, 15:].sum() >= hand.open_width-.005)
        if turn[k] > .04 or shift[k] > .003 or not (opened and inside and supported):
            data["first_disturbance"] = dict(tick=i, shift_mm=float(1000*shift[k]), angle_rad=float(turn[k]),
                                             inside=bool(inside), supported=bool(supported), opened=opened)
            break
    _check(bool(data["first_disturbance"]) == row["verified"]["disturbed_on_retreat"],
           "Drift diagnostic disagrees with unchanged benchmark verdict")
    return data


def _episode(path, item, video):
    from ambench_harness.x650 import cross_evidence, check_l1, stage_trace
    from ambench_harness.x650.timing import StepTiming
    row = cross_evidence._episode(path, item, video)
    n = row["verified"].get("ticks", 0)
    _check((path/"overview.mp4").is_file() == (video and bool(n))
           and (path/"video_ticks.csv").is_file() == (video and bool(n)), "Unexpected video treatment")
    if n:
        timing = row["verified"]["timing"]
        check_l1._match("timing", timing, dict(ticks=n, video=video, ros=False))
        data = check_l1._csv(path/"timing.csv", ",".join(k+"_ns" for k in StepTiming.fields), n)
        _check((data >= 0).all() and (data[:, -1] > 0).all()
               and abs(float(data[:, -1].sum()/1.e9)-timing["wall_s"]) < 1.e-8, "Invalid timing evidence")
    if row["record"]["outcome"] != "no_grasp":
        if "event_ticks" not in row["record"]:
            phases = np.asarray(delivery.PHASES)[row["flight"][:, 1].astype(int)].tolist()
            events, _ = stage_trace._judged_events(row["case"], row["scene"], row["states"],
                                                   phases, row["verified"])
            row["record"]["event_ticks"] = events
        if "planned_grasp" not in row["record"]:
            grasp = load(path/"grasp.json")
            row["record"]["planned_grasp"] = dict(center_m=grasp["center"], yaw_rad=grasp["yaw"])
        row["record"]["release_diagnostics"] = _physical(row)
    return row


def summarize(rows):
    matched = [r for r in rows if r["pair"]["matched"]]
    def results(key, pool):
        return dict(success=sum(r[key]["success"] for r in pool),
                    outcomes=dict(Counter(r[key]["outcome"] for r in pool)))
    return dict(episodes_each=len(rows), original=results("original", rows), lowered=results("lowered", rows),
                matched=len(matched), paired_original=results("original", matched),
                paired_lowered=results("lowered", matched),
                gain=sum(r["lowered"]["success"] and not r["original"]["success"] for r in matched),
                loss=sum(r["original"]["success"] and not r["lowered"]["success"] for r in matched),
                exclusions=dict(Counter(r["pair"]["reason"] for r in rows if not r["pair"]["matched"])))


def verify(ref, roots, *, partial=False):
    """Read only the visual H2 cells, checking originals and interventions separately."""
    original = reference_plan(ref)
    baseline, seen, planned, rows = set(), set(), set(), []
    for root in roots:
        plan = load(root/"schedule.json")
        _check(plan == _plan(ref, original, plan["jobs"], plan["seeds"]), "Schedule or source mismatch")
        for i, entry in enumerate(plan["items"]):
            item = entry["item"]
            name = item["directory"]
            _check(name not in planned, "Duplicate flight in release shards")
            planned.add(name)
            if not (root/name/"height.json").is_file():
                if partial:
                    continue
                raise FileNotFoundError(f"Unsealed or missing episode at {root/name}")
            left = _receipt(ref, entry, i, baseline, new=False)
            right = _receipt(root, entry, i, seen, new=True)
            a = _episode(left, item, False)
            with lowered():
                b = _episode(right, item, True)
            rows.append(dict(item=item, reference_receipt=entry["receipt"],
                             new_receipt=digest(right/"height.json"), pair=_prefix(a, b),
                             original=a["record"], lowered=b["record"]))
    expected = {item["directory"] for _, item in _selection(original, JOBS, SEEDS)}
    missing = sorted(expected-{r["item"]["directory"] for r in rows})
    report = {}
    for job in JOBS:
        for route in h2.CARRY:
            cells = [r for r in rows if r["item"]["job"] == job and r["item"]["carry"] == route]
            report[f"{job}-{route}"] = summarize(cells)
    return dict(protocol=PROTOCOL, complete=not missing, missing=missing, outside_shards=sorted(expected-planned),
                original_video=False, lowered_video=True, reference=REFERENCE, script_sha256=digest(SCRIPT),
                verifier_matches_frozen_execution=h2._sources() == original["sources"] and _judge_files() == JUDGE,
                summary=report, rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "_child", "verify"):
        p = commands.add_parser(name)
        p.add_argument("--reference", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if name == "verify":
            p.add_argument("--input", nargs="+", type=Path, required=True)
            p.add_argument("--partial", action="store_true")
            continue
        p.add_argument("--arc-solver", type=Path, required=True)
        p.add_argument("--kit-root", type=Path, required=name == "_child")
        if name == "run":
            p.add_argument("--jobs", nargs="+", choices=JOBS, default=JOBS)
            p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
            p.add_argument("--resume", action="store_true")
        else:
            p.add_argument("--index", type=int, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "run":
        run(args)
    elif args.cmd == "_child":
        _child(args)
    else:
        _check(all(not args.output.resolve().is_relative_to(path.resolve())
                   for path in [args.reference, *args.input]), "Use a separate new report directory")
        report = verify(args.reference, args.input, partial=args.partial)
        args.output.mkdir(parents=True, exist_ok=False)
        _write(args.output/"release_summary.json", report)
        print(json.dumps({k: report[k] for k in ("complete", "missing", "summary")}, indent=2))


if __name__ == "__main__":
    main()
