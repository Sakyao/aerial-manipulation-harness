"""Matched L1 view ablation. The only new physical branch is a fixed pre-grasp move.

run --input ACTIVE_ROOT --seed 201 202 --kit-root KIT --arc-solver BUILD --output NEW
verify --input NEW [--reference ACTIVE_ROOT]
calibrate --dev-100 L1_101_TO_110 --dev-200 L1_201_TO_210
"""
import argparse
from contextlib import contextmanager
import fcntl
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from . import check_l1, delivery, l1, feedback_observation, viewpoint
from .model import X650Model


JOBS = ("K1", "A1", "I1")
GROUPS = ("single", "fixed", "active")
SHIFT_M = (-.015, -.025, 0.)
YAW_RAD = np.pi / 4
PROTOCOL = dict(version="x650-h1-v1", tcp_shift_m=list(SHIFT_M), yaw_rad=YAW_RAD,
                observation_policy="feedback_depth", view_tick=630, hz=120, ticks=5040)


def _json(path):
    return json.loads(path.read_text())


def _first(out):
    initial = out / "wrist_initial.npz"
    return check_l1._wrist(initial if initial.exists() else out / "wrist.npz")


def calibrate(dev_100, dev_200):
    """Reproduce the freeze from development first views only. Never called during evaluation."""
    model = X650Model("tilt")
    offset = model.fk(delivery.ARM)["gripper_tcp_link"][:3, 3]
    proposals = {}
    for start, root in ((101, dev_100), (201, dev_200)):
        for job, seed in product(JOBS, range(start, start + 10)):
            out = Path(root) / job / f"{job}-{seed}"
            frame = _first(out)
            profile, _, refusal = feedback_observation.evaluate(model, frame)
            if not feedback_observation.view_allowed(refusal):
                continue
            home = np.asarray(_json(out / "case.json")["base_init_m"])
            plan = viewpoint.plan_view(model, frame, home, delivery.ARM, refusal, profile=profile)
            delta = plan["position"] - home + Rotation.from_euler("z", plan["yaw"]).apply(offset) - offset
            proposals[out.name] = [*delta[:2] * 1000, np.rad2deg(plan["yaw"])]
    if not proposals:
        raise ValueError("No eligible development views")
    median = np.median(list(proposals.values()), axis=0)
    rounded = 5 * np.rint(median / 5)
    return dict(views=60, tcp_xy_mm_yaw_deg=proposals, median=median.tolist(), rounded=rounded.tolist(),
                matches_freeze=bool(np.allclose(rounded, [SHIFT_M[0]*1000, SHIFT_M[1]*1000,
                                                          np.rad2deg(YAW_RAD)])))


def fixed_view(model, home, arm):
    """Zero-heading base, fixed public arm pose. No target, frame, ID or seed arguments."""
    home = np.asarray(home, dtype=float)
    arm = np.asarray(arm, dtype=float)
    if (home.shape != (3,) or not np.isfinite(home).all()
            or not np.array_equal(arm, delivery.ARM)):
        raise ValueError("Expected the level L1 initial base and public arm configuration")
    offset = model.fk(arm=arm)["gripper_tcp_link"][:3, 3]
    position = home + SHIFT_M + offset - Rotation.from_euler("z", YAW_RAD).apply(offset)
    return dict(position=position, yaw=YAW_RAD, reason="fixed_development_median",
                home_m=home.tolist(), arm_rad=arm.tolist(), tcp_shift_m=list(SHIFT_M))


def _fixed_callback(model, frame, home, arm, failure, *, profile):
    # The caller applies the identical eligibility gate before either planner.
    return fixed_view(model, home, arm)


@contextmanager
def _fixed_planner():
    """Scoped injection for the isolated child and the serial offline verifier only."""
    original = viewpoint.plan_view
    try:
        viewpoint.plan_view = _fixed_callback
        yield
    finally:
        viewpoint.plan_view = original


def _replay(out, job, seed, *, fixed):
    if fixed:
        with _fixed_planner():
            row = check_l1.check_episode(out, video=True)
    else:
        row = check_l1.check_episode(out, video=True)
    expected = dict(job=job, seed=seed, observation_policy=PROTOCOL["observation_policy"],
                    viewpoint_mode="on_rejection", fast_control=True, solver_interface="native",
                    controller="arc_nmpc", finger_slew_from="reference", compensation_limit_n=6.,
                    carry_offset_m=0., settle_checked=True)
    check_l1._match("L1 protocol", row, expected)
    if "ros_reference_ticks" in row:
        raise ValueError("Unexpected transport probe")
    ticks = row["nmpc"]["solves"] - PROTOCOL["hz"]
    moved = row["viewpoint_tick"] is not None
    if fixed and not moved:
        raise ValueError("Missing independent physical fixed-view branch")
    stop = PROTOCOL["view_tick"] if moved else 0
    if ticks != (stop if row["outcome"] == "no_grasp" else PROTOCOL["ticks"]):
        raise ValueError("Unexpected action budget")
    return dict(source="physical_fixed" if fixed else "physical_active", directory=str(out),
                grasp=row["stages"]["grasp"], success=row["success"], outcome=row["outcome"],
                reobserved=moved, ticks=ticks, seconds=ticks/PROTOCOL["hz"], video=row["video"])


def _same_start(reference, fixed, initial):
    """Require identical first decision inputs. Report mismatches instead of substituting trials."""
    other = _first(fixed)
    differences = {}
    for key in ("depth", "mask", "K", "camera_to_world"):
        a, b = initial[key], other[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"Unmatched first observation shape or type: {key}")
        differences[key] = int(np.count_nonzero(~np.isclose(a, b, atol=0., rtol=0., equal_nan=True)))
    if any(differences.values()):
        raise ValueError(f"Unmatched first observation elements: {differences}")
    for filename, keys in (("case.json", ("base_init_m", "arm_init_deg", "finger_init_m")),
                           ("settle.json", ("initial", "settled"))):
        left, right = [_json(root / filename) for root in (reference, fixed)]
        for key in keys:
            check_l1._timeline(f"{filename}.{key}", np.asarray(left[key]), np.asarray(right[key]))
    record = _json(fixed / "viewpoint.json")
    # check_episode rebuilt the first decision, all references, FK, clock and physical score.
    # Separately check the relative displacement without calling the fixed planner.
    plan = record["plan"]
    home = np.asarray(_json(fixed / "case.json")["base_init_m"])
    offset = X650Model("tilt").fk(delivery.ARM)["gripper_tcp_link"][:3, 3]
    delta = np.asarray(plan["position"]) - home + Rotation.from_euler("z", plan["yaw"]).apply(offset) - offset
    check_l1._timeline("fixed tcp shift", delta, np.asarray(SHIFT_M))
    start = np.loadtxt(fixed / "flight.csv", skiprows=1, max_rows=1, delimiter=",")
    actual = np.asarray(record["base_xyz"])
    rotation = Rotation.from_quat(record["quat_xyzw"])
    return dict(different_elements=differences, tcp_shift_m=delta.tolist(), planned_yaw_rad=plan["yaw"],
                actual_base_shift_m=(actual-start[2:5]).tolist(),
                actual_yaw_rad=float(rotation.as_euler("xyz")[2]),
                base_goal_error_m=float(np.linalg.norm(actual-plan["position"])))


def _launch(out, job, seed, video, plan, lock):
    cmd = [sys.executable, "-u", "-m", "ambench_harness.x650.view_study", "_fixed",
           "--job", job, "--seed", str(seed), "--output", str(out), "--kit-root", plan["kit_root"],
           "--arc-solver", plan["arc_solver"], "--arc-native", "--fast-control",
           "--observation-policy", "feedback", "--active-view", "--slew-reference",
           "--compensation-limit-n", "6", "--carry-offset-m", "0"]
    if video:
        cmd.append("--video")
    log = out.parent.parent / "logs" / f"{out.name}.log"
    with log.open("x") as stream:
        print(json.dumps(cmd), file=stream, flush=True)
        proc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
    log.with_suffix(".exit").write_text(f"{proc.returncode}\n")
    proc.check_returncode()


def _pair(root, plan, job, seed, lock=None):
    name = f"{job}-{seed}"
    choices = [Path(base) / name for base in plan["references"] if (Path(base) / name).is_dir()]
    if len(choices) != 1:
        raise ValueError(f"Expected one active reference, found {len(choices)}")
    reference, = choices
    exit_file = reference.parent / "logs" / f"{name}.exit.json"
    if exit_file.exists() and _json(exit_file)["returncode"] != 0:
        raise ValueError("Active process failed")
    active = _replay(reference, job, seed, fixed=False)
    initial = _first(reference)
    profile, _, failure = feedback_observation.evaluate(X650Model("tilt"), initial)
    if failure is None:
        single = dict(active, source="shared_active")
    else:
        # Policy terminates on this observation. No synthetic motion or physical trial is created.
        single = dict(source="deterministic_first_stop", directory=str(reference), reobserved=False,
                      ticks=0, seconds=0., video="not_recorded", outcome="no_grasp", grasp=False, success=False)
    out = root / "fixed" / name
    match = None
    if feedback_observation.view_allowed(failure):
        video = active["video"] == "verified" or (reference / "overview.png").is_file()
        if lock is not None:
            _launch(out, job, seed, video, plan, lock)
        if (root / "logs" / f"{name}.exit").read_text().strip() != "0":
            raise ValueError("Fixed process failed")
        fixed = _replay(out, job, seed, fixed=True)
        if video != (fixed["video"] == "verified"):
            raise ValueError("Mismatched video configuration")
        match = _same_start(reference, out, initial)
    else:
        if out.exists() or active["reobserved"]:
            raise ValueError("Unexpected move without an eligible first rejection")
        fixed = dict(active, source="shared_active")
    return dict(job=job, seed=seed, profile=profile, first_rejection=failure,
                single=single, fixed=fixed, active=active, independent_motion=match)


def _summary(rows):
    n = len(rows)
    groups = {}
    for group in GROUPS:
        scores = [row[group] for row in rows]
        grasps = sum(r["grasp"] for r in scores)
        deliveries = sum(r["success"] for r in scores)
        groups[group] = dict(grasps=grasps, deliveries=deliveries, gsr=grasps/n, tsr=deliveries/n,
                             shared_active=sum(r["source"] == "shared_active" for r in scores),
                             deterministic_stops=sum(r["source"] == "deterministic_first_stop" for r in scores),
                             reobserved=sum(r["reobserved"] for r in scores),
                             mean_action_s=sum(r["seconds"] for r in scores)/n)
    delta = [int(r["active"]["grasp"]) - int(r["fixed"]["grasp"]) for r in rows]
    return dict(n=n, first_plannable=sum(r["first_rejection"] is None for r in rows),
                groups=groups, gained=delta.count(1), lost=delta.count(-1), delta_gsr=sum(delta)/n)


def _study(root, plan, lock=None):
    jobs, seeds = plan["jobs"], plan["seeds"]
    if (plan["protocol"] != PROTOCOL or not jobs or len(set(jobs)) != len(jobs)
            or not set(jobs).issubset(JOBS) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or s < 0 for s in seeds)):
        raise ValueError("Invalid study plan")
    rows, errors = [], []
    for job, seed in product(jobs, seeds):
        try:
            row = _pair(root, plan, job, seed, lock)
            rows.append(row)
            print(job, seed, row["fixed"]["source"], [row[k]["outcome"] for k in GROUPS], flush=True)
        except Exception as exc:
            errors.append(dict(job=job, seed=seed, error=f"{type(exc).__name__}: {exc}"))
            print(job, seed, errors[-1]["error"], flush=True)
    fixed = sum(r["fixed"]["source"] == "physical_fixed" for r in rows)
    evidence = dict(active_physical_references=len(rows), fixed_physical_trials=fixed,
                    distinct_physical_episodes=len(rows)+fixed,
                    with_action_ticks=sum(r["active"]["ticks"] > 0 for r in rows)+fixed,
                    deterministic_first_stops=sum(r["first_rejection"] is not None for r in rows),
                    shared_group_entries=sum(r[k]["source"] == "shared_active" for r in rows for k in GROUPS))
    result = dict(protocol=PROTOCOL, planned=len(jobs)*len(seeds), matched=len(rows),
                  verified=not errors, errors=errors, matched_evidence=evidence, pairs=rows)
    if not errors:
        by_job = {j: _summary([r for r in rows if r["job"] == j]) for j in jobs}
        result["by_job"] = by_job
        if set(jobs) == set(JOBS):
            result["macro_delta_gsr"] = sum(s["delta_gsr"] for s in by_job.values()) / len(JOBS)
    target = root / ("study.json" if lock is not None else "verification.json")
    l1.save_json(target, result)
    return 1 if errors else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest="action", required=True)
    dev = subs.add_parser("calibrate")
    dev.add_argument("--dev-100", type=Path, required=True)
    dev.add_argument("--dev-200", type=Path, required=True)
    run = subs.add_parser("run")
    run.add_argument("--input", nargs="+", type=Path, required=True, help="Active feedback L1 reference roots")
    run.add_argument("--jobs", nargs="+", choices=JOBS, default=list(JOBS))
    run.add_argument("--seed", nargs="+", type=int, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--kit-root", type=Path, required=True)
    run.add_argument("--arc-solver", type=Path, required=True)
    verify = subs.add_parser("verify")
    verify.add_argument("--input", type=Path, required=True)
    verify.add_argument("--reference", nargs="+", type=Path, help="Relocated reference roots")
    args = parser.parse_args(argv)
    if args.action == "calibrate":
        report = calibrate(args.dev_100, args.dev_200)
        print(json.dumps(report, indent=2))
        return 0 if report["matches_freeze"] else 1
    if args.action == "verify":
        root = args.input.resolve()
        plan = _json(root / "manifest.json")
        if args.reference:
            plan["references"] = [str(p.resolve()) for p in args.reference]
        return _study(root, plan)

    root, kit = args.output.resolve(), args.kit_root.resolve()
    plan = dict(protocol=PROTOCOL, jobs=args.jobs, seeds=args.seed, references=[str(p.resolve()) for p in args.input],
                arc_solver=str(args.arc_solver.resolve()), kit_root=str(kit))
    root.mkdir(parents=True, exist_ok=False)
    (root / "fixed").mkdir()
    (root / "logs").mkdir()
    l1.save_json(root / "manifest.json", plan)
    kit.mkdir(parents=True, exist_ok=True)
    with (kit / ".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _study(root, plan, lock)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_fixed"]:
        del sys.argv[1]
        with _fixed_planner():
            l1.main()
    else:
        sys.exit(main())
