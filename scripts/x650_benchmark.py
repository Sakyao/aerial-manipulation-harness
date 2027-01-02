"""Serial X650 trials, one Kit process per task and seed. Run from the project root.

run --jobs K1 I2 --seed 1501 1502 --kit-root KIT --arc-solver BUILD --output NEW
verify --input NEW
verify --input SHARD_A SHARD_B --output MERGED [--jobs ...] [--seed ...]

Exit 0 means the requested evidence verified, including ordinary task failures.
Use --resume with the original run arguments to continue an interrupted batch.
Only incomplete or crashed simulations can be relaunched. Completed trials with
inconsistent evidence remain in place for inspection.
"""
import argparse
import fcntl
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, mkdtemp

from ambench_harness.x650 import benchmark, check_l1, check_side, physics_device, ros_control
from ambench_harness.x650.recover_vlm_worker import WorkerUnavailable


JOBS = benchmark.JOBS
LAMPS = benchmark.LAMPS
PROTOCOL = benchmark.protocol()


def _save(path, data):
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)


def _validate(jobs, seeds):
    if (not jobs or any(job not in JOBS for job in jobs) or len(set(jobs)) != len(jobs)
            or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected distinct task names and distinct non-negative seeds")


def _manifest(root):
    data = json.loads((root / "manifest.json").read_text())
    _validate(data["jobs"], data["seeds"])
    physics_device.planned(data)
    if data.get("transport", "direct") not in ros_control.MODES:
        raise ValueError("Unknown control transport")
    if data["protocol"] != PROTOCOL or data["video"] not in ("first", "all"):
        raise ValueError(f"{root}: incompatible benchmark protocol")
    return data


def _video(plan, seed):
    return plan["video"] == "all" or seed == plan["seeds"][0]


def top_entry(job):
    """The task level is independent of the direction of approach."""
    return job.endswith("1") and job not in LAMPS


def _command(plan, out, job, seed):
    cmd = [sys.executable, "-u", "-m", benchmark.MODULE, "_worker", PROTOCOL["method"],
           "--job", job, "--seed", str(seed), "--output", str(out), "--kit-root", plan["kit_root"],
           "--arc-solver", plan["arc_solver"], "--arc-native", "--fast-control"]
    cmd.extend(["--device", physics_device.planned(plan)])
    if plan.get("transport") == "ros2":
        cmd.extend(["--transport", "ros2"])
    if top_entry(job):
        cmd.extend(["--observation-policy", PROTOCOL["selector"], "--no-active-view", "--slew-reference",
                    "--compensation-limit-n", "6", "--carry-offset-m", "0"])
    else:
        cmd.extend(["--selector", PROTOCOL["selector"]])
        if job in LAMPS:
            cmd.append("--station-jitter")
    if _video(plan, seed):
        cmd.append("--video")
    return cmd


def _replay(out, job, seed, video):
    return benchmark.verify_episode(out, job, seed, video, PROTOCOL["method"], _check_record)


def _check_record(out, job, seed, video):
    raw = json.loads((out / "result.json").read_text())
    if "edition" in raw and raw["edition"] != PROTOCOL["version"]:
        raise ValueError("Trial belongs to a different benchmark edition")
    if (raw["controller"] != "arc_nmpc" or raw["nmpc"]["interface"] != "native"
            or raw["fast_control"] is not True or raw["retries"] != 0):
        raise ValueError("Expected fast native ARC without grasp retries")
    if top_entry(job):
        row = check_l1.check_episode(out, video=True)
        expected = dict(observation_policy=PROTOCOL["observation_policy"], viewpoint_mode=PROTOCOL["viewpoint_mode"],
                        finger_slew_from="reference", compensation_limit_n=6., carry_offset_m=0.,
                        settle_checked=True, solver_interface="native", controller="arc_nmpc")
        if "ros_reference_ticks" in row:
            raise ValueError("Unexpected ROS transport")
        moved = row["outcome"] != "no_grasp" or row["viewpoint_tick"] is not None
        row["score"] = {k: row[k] for k in ("success", "outcome", "stages", "audit_passed")}
    else:
        row = check_side.check(out, video=video)
        expected = dict(selector=PROTOCOL["selector"], station_jitter=job in LAMPS, replayed_reference=True)
        row.update(success=row["score"]["success"], outcome=row["score"]["outcome"],
                   controller=raw["controller"], solver_interface=raw["nmpc"]["interface"])
        moved = True
    expected.update(job=job, seed=seed, fast_control=True,
                    video="verified" if video and moved else "not_recorded")
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"Expected {key}={value!r}, found {row[key]!r}")
    return row


def _files(root, name):
    return root / name, root / "logs" / f"{name}.log", root / "logs" / f"{name}.exit.json"


def _inspect(root, plan, job, seed):
    name = f"{job}-{seed}"
    out, log, exit_file = _files(root, name)
    row = dict(job=job, seed=seed, directory=str(out), log=str(log), video_requested=_video(plan, seed),
               verified=False, status="verification_failure")
    try:
        if PROTOCOL.get("require_exit"):
            if exit_file.is_symlink() or (exit_file.exists() and not exit_file.is_file()):
                return dict(row, error="Invalid original worker exit receipt")
            if not exit_file.exists():
                # Interrupted before writing a verdict is different from a completed
                # flight with lost evidence. Never repeat the latter automatically.
                status = "verification_failure" if (out/"result.json").exists() else "infrastructure_failure"
                return dict(row, status=status, error="Missing original worker exit receipt")
        if exit_file.exists():
            process = json.loads(exit_file.read_text())
            if PROTOCOL.get("require_exit") and type(process.get("returncode")) is not int:
                return dict(row, status="infrastructure_failure" if process.get("error") and
                            not (out/"result.json").exists() else "verification_failure",
                            error="Malformed or missing original exit status")
            if process["returncode"] != 0:
                return dict(row, status="infrastructure_failure",
                            error=process.get("error", f"Process exit {process['returncode']}"))
        if (out / "failure.txt").exists() or not (out / "result.json").is_file():
            return dict(row, status="infrastructure_failure", error="Simulator failed or did not finish")
        physics_device.verify(json.loads((out/"result.json").read_text()), physics_device.planned(plan))
        ros_control.verify(out, plan.get("transport", "direct"))
        replay = _replay(out, job, seed, row["video_requested"])
        json.dumps(replay, allow_nan=False)
        return dict(row, **replay, verified=True, status="verified")
    except Exception as exc:
        # One malformed archive or a missing video decoder must not stop later jobs.
        return dict(row, error=f"{type(exc).__name__}: {exc}")


def _trial(root, plan, job, seed, lock, resume, *, invoke=None, before_launch=None):
    name = f"{job}-{seed}"
    paths = _files(root, name)
    out, log, exit_file = paths
    previous = None
    if any(path.exists() for path in paths):
        if not resume:
            raise FileExistsError(f"Unexpected existing trial artifacts for {name}")
        previous = _inspect(root, plan, job, seed)
        if previous["status"] != "infrastructure_failure":
            return previous
    # Replaying a completed episode needs no live worker. Check before moving
    # failed evidence or creating a log for a new attempt.
    if before_launch is not None:
        before_launch()
    if previous is not None:
        archive = root / "infrastructure" / name
        archive.mkdir(parents=True, exist_ok=True)
        attempt = Path(mkdtemp(dir=archive))
        _save(attempt / "failure.json", previous)
        for path in paths:
            if path.exists():
                path.rename(attempt / path.name)
    cmd = _command(plan, out, job, seed)
    print("Starting", name, flush=True)
    with log.open("x") as stream:
        print(json.dumps(cmd), file=stream, flush=True)
        try:
            # A separate closed-loop evaluation can add a private FD to a model process.
            launch = subprocess.run if invoke is None else invoke
            process = launch(cmd, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            result = dict(returncode=process.returncode)
        except WorkerUnavailable as exc:
            print(exc, file=stream)
            _save(exit_file, dict(returncode=None, error=str(exc)))
            raise
        except OSError as exc:
            result = dict(returncode=None, error=str(exc))
            print(exc, file=stream)
    _save(exit_file, result)
    return _inspect(root, plan, job, seed)


def _audit(dest, roots, jobs, seeds, inspect, *, device="cpu"):
    rows = {job: [] for job in jobs}
    report = dict(protocol=PROTOCOL, inputs=list(map(str, roots)), jobs=rows, seeds=seeds,
                  verified=False, planned=len(jobs)*len(seeds), checked=0, errors=[],
                  **physics_device.options(device))
    for job, seed in product(jobs, seeds):
        row = inspect(job, seed)
        rows[job].append(row)
        report["checked"] += 1
        if not row["verified"]:
            report["errors"].append(f"{job}-{seed}: {row['error']}")
        report["verified"] = report["checked"] == report["planned"] and not report["errors"]
        _save(dest / "audit.json", report)
        print(f"{job}-{seed}", row["status"], row.get("outcome", row.get("error")), flush=True)
    return 0 if report["verified"] else 1


def run(args, *, invoke=None, before_launch=None):
    _validate(args.jobs, args.seed)
    root, kit = args.output.resolve(), args.kit_root.resolve()
    plan = dict(protocol=PROTOCOL, jobs=args.jobs, seeds=args.seed, video=args.video,
                kit_root=str(kit), arc_solver=str(args.arc_solver.resolve()),
                **physics_device.options(getattr(args, "physics_device", "cpu")))
    if getattr(args, "transport", "direct") == "ros2":
        ros_control.settings()
        plan["transport"] = "ros2"
    if args.resume:
        if _manifest(root) != plan:
            raise ValueError("Resume requires the original jobs, seed order, video mode, solver and cache")
    else:
        root.mkdir(parents=True, exist_ok=False)
        _save(root / "manifest.json", plan)
    (root / "logs").mkdir(exist_ok=True)
    kit.mkdir(parents=True, exist_ok=True)
    with (kit / ".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _audit(root, [root], args.jobs, args.seed,
                      lambda job, seed: _trial(root, plan, job, seed, lock, args.resume,
                                               invoke=invoke, before_launch=before_launch),
                      device=physics_device.planned(plan))


def verify(args):
    roots = [p.resolve() for p in args.input]
    if len(roots) > 1 and not args.output:
        raise ValueError("Merging shards requires --output NEW")
    sources = {}
    devices = set()
    for root in roots:
        plan = _manifest(root)
        devices.add(physics_device.planned(plan))
        if len(devices) > 1:
            raise ValueError("Cannot combine CPU and GPU physics batches")
        for key in product(plan["jobs"], plan["seeds"]):
            if key in sources:
                raise ValueError(f"Duplicate evidence for {key[0]}-{key[1]}")
            sources[key] = root, plan
    jobs = args.jobs or list(dict.fromkeys(j for j, _ in sources))
    seeds = args.seed or (plan["seeds"] if len(roots) == 1 else sorted({s for _, s in sources}))
    _validate(jobs, seeds)
    dest = roots[0]
    if args.output:
        dest = args.output.resolve()
        dest.mkdir(parents=True, exist_ok=False)

    def inspect(job, seed):
        if (job, seed) not in sources:
            return dict(job=job, seed=seed, verified=False, status="missing", error="Not in any input plan")
        root, plan = sources[job, seed]
        return _inspect(root, plan, job, seed)

    return _audit(dest, roots, jobs, seeds, inspect, device=devices.pop())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    launch = commands.add_parser("run")
    replay = commands.add_parser("verify")
    for sub in (launch, replay):
        sub.add_argument("--jobs", nargs="+", choices=JOBS, required=sub is launch)
        sub.add_argument("--seed", nargs="+", type=int, required=sub is launch)
        sub.add_argument("--output", type=Path, required=sub is launch, help="New output directory")
    launch.add_argument("--kit-root", type=Path, required=True, help="Dedicated serial Kit cache per worker")
    launch.add_argument("--arc-solver", type=Path, required=True)
    launch.add_argument("--transport", choices=ros_control.MODES, default="direct")
    launch.add_argument("--resume", action="store_true")
    launch.add_argument("--physics-device", choices=physics_device.WORKER_DEVICES, default=physics_device.DEFAULT)
    video = launch.add_mutually_exclusive_group()
    video.add_argument("--video-first", dest="video", action="store_const", const="first",
                       help="Record the first seed of each job in this shard (default)")
    video.add_argument("--video-all", dest="video", action="store_const", const="all")
    launch.set_defaults(action=run, video="first")
    replay.add_argument("--input", nargs="+", action="extend", type=Path, required=True)
    replay.set_defaults(action=verify)
    args = parser.parse_args(argv)
    try:
        return args.action(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(benchmark.main(["geometry", *sys.argv[1:]]))
