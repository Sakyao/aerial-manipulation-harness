"""Serial, matched X650 L1 development trials. Run from the repository root."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from ambench_harness.x650.check_l1 import check


def summarize(report):
    if not report["verified"] or not report["episodes"]:
        raise ValueError(f"Incomplete batch: {report['errors']}")
    episodes = report["episodes"]
    first = episodes[0]
    return dict(job=first["job"], seeds=sorted(e["seed"] for e in episodes),
                carry_offset_m=first.get("carry_offset_m", 0.),
                finger_slew_from=first["finger_slew_from"], compensation_limit_n=first["compensation_limit_n"],
                controller=first["controller"], fast_control=first.get("fast_control", False),
                viewpoint_mode=first["viewpoint_mode"],
                reobserved=sum(e["viewpoint_tick"] is not None for e in episodes),
                surface_profiles=dict(Counter(e["surface_profile"] for e in episodes)),
                solver_interface=first["solver_interface"], observation_policy=first["observation_policy"], trials=len(episodes),
                grasp=sum(e["stages"]["grasp"] is True for e in episodes),
                delivery=sum(e["success"] for e in episodes),
                outcomes=dict(Counter(e["outcome"] for e in episodes)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kit-root", type=Path)
    parser.add_argument("--seed", nargs="+", type=int, default=list(range(101, 111)))
    parser.add_argument("--arc-solver", type=Path, help="Precompiled X650 acados solver for all three L1 jobs")
    parser.add_argument("--arc-native", action="store_true", help="Use the native acados wrapper for all jobs")
    parser.add_argument("--fast-control", action="store_true", help="Batch X650 control math with --arc-native")
    parser.add_argument("--observation-policy", choices=("surface", "feedback"), default="surface")
    parser.add_argument("--active-view", action=argparse.BooleanOptionalAction, default=True,
                        help="Allow one pre-grasp reobservation for every job")
    parser.add_argument("--slew-reference", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compensation-limit-n", type=float, default=6.)
    parser.add_argument("--carry-offset-m", type=float, choices=(0., .08), default=0.)
    record = parser.add_mutually_exclusive_group()
    record.add_argument("--video-first", dest="video_all", action="store_false",
                        help="Record the first seed of each job (default)")
    record.add_argument("--video-all", action="store_true", help="Record every executed episode of every job")
    parser.set_defaults(video_all=False)
    args = parser.parse_args()
    if args.fast_control and not args.arc_native:
        parser.error("--fast-control requires --arc-native")
    if args.arc_native and not args.arc_solver:
        parser.error("--arc-native requires --arc-solver DIR")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cache = (args.kit_root or root / "kit").resolve()
    summary = []
    for job in ("K1", "I1", "A1"):
        dest = root / job
        command = [sys.executable, "-m", "ambench_harness.x650.l1", "--job", job, "--seed",
                   *map(str, args.seed), "--output", str(dest), "--kit-root", str(cache),
                   "--observation-policy", args.observation_policy,
                   "--compensation-limit-n", str(args.compensation_limit_n),
                   "--video" if args.video_all else "--video-first",
                   "--carry-offset-m", str(args.carry_offset_m)]
        command.append("--slew-reference" if args.slew_reference else "--no-slew-reference")
        if args.arc_solver:
            command.extend(["--arc-solver", str(args.arc_solver.resolve())])
        if args.arc_native:
            command.append("--arc-native")
        if args.fast_control:
            command.append("--fast-control")
        command.append("--active-view" if args.active_view else "--no-active-view")
        print("Starting", job, flush=True)
        with (root / f"{job}.log").open("x") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        report = check(dest, seeds=args.seed, video=True)
        # A first-frame rejection has no motion. A failed second view still has a recorded approach.
        for episode in report["episodes"]:
            if (episode.get("fast_control", False) != args.fast_control
                    or episode["observation_policy"] != f"{args.observation_policy}_depth"):
                report["errors"].append(f"{job}-{episode['seed']}: unexpected controller or observation policy")
                report["verified"] = False
            requested = args.video_all or episode["seed"] == args.seed[0]
            moved = episode["outcome"] != "no_grasp" or episode["viewpoint_tick"] is not None
            if requested and moved and episode["video"] != "verified":
                report["errors"].append(f"{job}-{episode['seed']}: missing requested video")
                report["verified"] = False
        (root / f"{job}-verification.json").write_text(json.dumps(report, indent=2) + "\n")
        summary.append(summarize(report))
        print(json.dumps(summary[-1]), flush=True)
        partial = root / "summary.tmp"
        partial.write_text(json.dumps(dict(complete=len(summary) == 3, results=summary), indent=2) + "\n")
        partial.replace(root / "summary.json")


if __name__ == "__main__":
    main()
