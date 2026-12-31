"""Launch a single X650 example with continuous video and the standard raw judge."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
# Demonstrations selected independently of the full batch denominators.
SEEDS = {"K1": 301, "K2": 303, "K3": 303, "A1": 301, "A2": 301, "A3": 301,
         "I1": 301, "I2": 301, "I3": 301}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("job", choices=SEEDS)
    cli.add_argument("--edition", choices=("v1","v2","v3","v4","v5"), default="v5",
                     help="v1 original, v2 physical corrections, v3 common food can and service-light workbench, v4 workshop and release, v5 measured geometry (default)")
    cli.add_argument("--seed", type=int, help="Use a different seed. Never repeat an unsuccessful grasp.")
    cli.add_argument("--output", type=Path, required=True, help="New directory for the complete raw batch")
    cli.add_argument("--arc-solver", type=Path, required=True, help="Compiled X650 native acados build")
    cli.add_argument("--kit-root", type=Path, required=True, help="Dedicated Kit cache")
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args(argv)
    seeds = {"v1": SEEDS[args.job], "v2": 801, "v3": 1101, "v4": 1101, "v5": 1301}
    seed = seeds[args.edition] if args.seed is None else args.seed
    out, kit, build = (p.resolve() for p in (args.output, args.kit_root, args.arc_solver))
    if seed < 0 or out.exists() or kit.is_relative_to(out) or out.is_relative_to(kit):
        cli.error("Use a nonnegative seed and a fresh output separate from the Kit cache")
    runner = ([str(ROOT/"scripts/x650_benchmark.py")] if args.edition == "v1" else
              ["-m", "ambench_harness.x650.benchmark_"+args.edition, "geometry"])
    command = [sys.executable, *runner, "run", "--jobs", args.job, "--seed",
               str(seed), "--video-all", "--kit-root", str(kit), "--arc-solver", str(build), "--output", str(out)]
    if args.dry_run:
        print(json.dumps(dict(job=args.job, edition=args.edition, seed=seed, retries=0, command=command)))
        return 0
    if not build.is_dir():
        cli.error("Missing the native solver directory. See docs/X650_INSTALL.md")
    env = dict(os.environ)
    prefix = [ROOT, ROOT/"src", ROOT/"integrations/arc_x650", ROOT/"benchmarks/ambench/source/ambench",
              ROOT/"benchmarks/ambench/source/ambench_learn", ROOT/"platforms/amg"]
    env["PYTHONPATH"] = os.pathsep.join([str(p) for p in prefix] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["OPENBLAS_NUM_THREADS"] = env["OMP_NUM_THREADS"] = "1"
    result = subprocess.run(command, cwd=ROOT, env=env)
    if result.returncode:
        return result.returncode
    record = json.loads((out/"audit.json").read_text())
    row, = record["jobs"][args.job]
    if not record["verified"] or not row["verified"] or row["seed"] != seed:
        raise ValueError("Required evidence was not verified")
    print(json.dumps(dict(job=args.job, edition=args.edition, seed=seed, success=row["success"], outcome=row["outcome"],
                          video=str(out/f"{args.job}-{seed}"/"overview.mp4") if row["video"]=="verified" else None)))
    return 0 if row["success"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
