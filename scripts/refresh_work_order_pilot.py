"""Publish immutable FA-Hexa pilot snapshots. Never edits simulator outputs.

Pass the exact source tree used to create the archive in --runtime-root. Analysis
and the simulator can use different checkouts. Inspect snapshots/latest/summary.md.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


TOOLS = Path(__file__).resolve().parent


def publish(root, runtime, seeds):
    inputs = [root/f"seed-{s}" for s in seeds if (root/f"seed-{s}"/"manifest.json").exists()]
    if not inputs:
        raise ValueError("No manifests available yet")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = root/"snapshots"/stamp
    tail = os.environ.get("PYTHONPATH", "")

    def run(script, checkout, *args):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(checkout/"src"), tail]))
        subprocess.run([sys.executable, str(TOOLS/script), *args], env=env, check=True, cwd=checkout)

    run("export_work_order_pilot.py", runtime, *inputs, "--seeds", *map(str, seeds),
        "--methods", "geometry", "ggcnn", "--output-dir", out)
    run("pilot_statistics.py", TOOLS.parent, out)
    audit = json.loads((out/"audit.json").read_text())
    link = out.parent/"latest"
    if link.exists():
        if not link.is_symlink() or link.resolve().parent != out.parent:
            raise RuntimeError(f"Refusing to replace unrelated path {link}")
        before = json.loads((link/"audit.json").read_text())
        if before["scored"] > audit["scored"] or any(
                before[k] != audit[k] for k in ("task_catalogue", "seeds", "methods")):
            raise ValueError("Snapshot would lose results or mix protocols")
    temp = out.parent/("latest-"+stamp)
    temp.symlink_to(stamp, target_is_directory=True)
    temp.replace(link)
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--runtime-root", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--minutes", type=int, default=0, help="Maximum time to watch. Default is one pass.")
    p.add_argument("--interval", type=int, default=300)
    args = p.parse_args()
    if args.interval < 30 or args.minutes < 0:
        p.error("Require interval >=30 seconds and nonnegative minutes")
    root, runtime = args.root.resolve(strict=True), args.runtime_root.resolve(strict=True)
    end = time.monotonic()+60*args.minutes
    previous = None
    while True:
        stamp = tuple((str(f), f.stat().st_mtime_ns) for f in sorted(root.glob("seed-*/*/*/result.json")))
        if stamp != previous:
            try:
                audit = publish(root, runtime, args.seeds)
            except (subprocess.CalledProcessError, ValueError, OSError):
                if not args.minutes:
                    raise
                traceback.print_exc()
            else:
                if audit["complete"]:
                    return 0
                previous = stamp
        if time.monotonic() >= end:
            return 2
        time.sleep(min(args.interval, max(0., end-time.monotonic())))


if __name__ == "__main__":
    raise SystemExit(main())
