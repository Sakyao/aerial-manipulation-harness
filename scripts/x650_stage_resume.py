"""Explicit continuation after a documented infrastructure failure in a finished batch.

Run from the original frozen source environment. Never select on a method or
a score. The parent directory, including the failed cell, remains untouched.
Only a named camera SIGSEGV or GPU allocator failure during initial scene
creation is eligible. This is never invoked by the benchmark or by a policy.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import signal

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import grasp_stage_audit as audit
from scripts import x650_benchmark as batch, x650_grasp_stage as stage, x650_parallel as parallel


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _initialization_failure(path, cell, log, files):
    """Reject failures after reset, including failures before the first score."""
    failure = path/"failure.txt"
    require(failure.is_file() and not failure.is_symlink()
            and b"PxgCudaDeviceMemoryAllocator failed to allocate memory" in log
            and b"Unable to create scene" in log and b"Not enough GPU memory" in log
            and all(line.startswith(b"X650 import ") for line in log.splitlines()
                    if line.startswith(b"X650 ")), "Missing GPU scene allocation failure")
    trace = failure.read_text()
    require("plant = IsaacPlant(" in trace and "isaac_plant.py" in trace
            and "self.sim.reset()" in trace and "Failed to create articulation" in trace,
            "Expected failure in the initial PhysX reset")
    require("case.json" in files, "Missing initial case")
    case = audit.read(path/"case.json")
    scene = case["scene"]
    require((case["job"], case["seed"]) == tuple(cell[1:])
            and scene and Path(scene).name == scene
            and set(files) <= {"case.json", "scene.json", scene+".json"}
            and all(p.name in {*files, "failure.txt", "exit.json", "usd", scene+".usda"}
                    and not p.is_symlink() for p in path.iterdir()),
            "Unexpected evidence in a pre-flight allocation failure")
    return dict(reason="gpu_scene_allocation", failure_sha256=digest(failure))


def fault(root, cell, plan_sha):
    path = parallel.folder(root, cell)
    status = audit.read(path/"exit.json")
    log = path.with_suffix(".log")
    require(log.is_file() and not log.is_symlink() and not path.is_symlink(),
            "Missing original crash log")
    require(status["plan_sha256"] == plan_sha and status["files"] == audit.evidence_files(path)
            and type(status["returncode"]) is int and not (path/"exit.json").is_symlink(),
            "Changed worker receipt")
    raw = log.read_bytes()
    extra = {}
    if status["returncode"] == 1:
        require(audit.read(root/"plan.json").get("physics_device") == "cuda:0",
                "Expected a GPU physics batch")
        extra = _initialization_failure(path, cell, raw, status["files"])
    else:
        trace = raw.split(b"Fatal Python error: Segmentation fault")
        require(status["returncode"] == -signal.SIGSEGV and len(trace) == 2
                and b"render_into_camera" in trace[1] and b"camera.py" in trace[1]
                and not any((path/name).exists() for name in ("result.json","failure.txt","decision.json"))
                and not any(path.glob("boundary_*.json")),
                "Not an unscored camera crash, or evidence changed")
    return dict(cell=list(cell), log_sha256=digest(log), exit_sha256=digest(path/"exit.json"),
                returncode=status["returncode"], files=status["files"], **extra)


def inventory(original, crashed, plan_sha):
    require(digest(original/"plan.json") == plan_sha, "Mismatch with registered plan")
    plan = audit.read(original/"plan.json")
    progress = audit.read(original/"progress.json")
    report = audit.read(original/"report.json")
    require(plan["mode"] in ("prepare", "run") and "reuse" not in plan
            and not (original/"continuation.json").exists(),
            "Continuation requires an original, self-contained batch")
    cells = list(map(tuple, plan["cells"]))
    names = set(crashed)
    require(0 < len(names) == len(crashed) and names <= set(cells)
            and len(cells) == len(set(cells)) == progress["planned"]
            and not progress["running"] and not report["ready"]
            and progress["checked"] == len(progress["rows"]) == len(cells)-len(names)
            and {tuple(r["cell"]) for r in progress["issues"]} == names
            and {tuple(r["cell"]) for r in report["issues"]} == names,
            "Explicit crash list must match all finished-batch issues")
    checked = stage.verify(original)
    require({tuple(r["cell"]) for r in checked["issues"]} == names
            and len(checked["flights"]) == len(cells)-len(names)
            and checked["slots"] == report["slots"], "Original report no longer reproduces")
    missing = [fault(original, c, plan_sha) for c in cells if c in names]
    inherited = [dict(cell=list(c), exit_sha256=digest(parallel.folder(original,c)/"exit.json"))
                 for c in cells if c not in names]
    return plan, dict(original=str(original), plan_sha256=plan_sha,
                      report_sha256=digest(original/"report.json"),
                      progress_sha256=digest(original/"progress.json"),
                      inherited=inherited, crashed=missing)


def copy_verified(source, target, plan, record):
    target.mkdir(exist_ok=False)
    shutil.copy2(source/"plan.json",target/"plan.json")
    require(digest(target/"plan.json") == record["plan_sha256"], "Changed plan")
    batch._save(target/"continuation.json",record)
    for name in {c[0] for c in plan["cells"]}:
        (target/name).mkdir()
    for row in record["inherited"]:
        old, new = (parallel.folder(p,row["cell"]) for p in (source,target))
        require(not old.is_symlink() and not old.parent.is_symlink(), "Unexpected source link")
        shutil.copytree(old,new,symlinks=True,ignore=shutil.ignore_patterns("usd","kit"))
        require(digest(new/"exit.json") == row["exit_sha256"], "Changed inherited receipt")
        if old.with_suffix(".log").is_file():
            shutil.copy2(old.with_suffix(".log"),new.with_suffix(".log"))


def verify(target):
    record = audit.read(target/"continuation.json")
    source = Path(record["original"])
    plan, check = inventory(source,[tuple(r["cell"]) for r in record["crashed"]],record["plan_sha256"])
    require(record == check and digest(target/"plan.json") == record["plan_sha256"],
            "Changed inventory or plan")
    for row in record["inherited"]:
        require(row["exit_sha256"] == digest(parallel.folder(target,row["cell"])/"exit.json"),
                "Original flight was replaced")
    report = stage.verify(target)
    stored = audit.read(target/"report.json")
    require(stored == report, "Changed stage report")
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(dest="action", required=True)
    run = sub.add_parser("resume")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--plan-sha256", required=True)
    run.add_argument("--crashed", nargs=3, metavar=("GROUP", "JOB", "SEED"), action="append", required=True)
    run.add_argument("--gpu", nargs="+", type=int, required=True)
    run.add_argument("--per-gpu", type=int, default=1)
    run.add_argument("--kit-roots", nargs="+", type=Path, required=True)
    run.add_argument("--min-disk-gib", type=float, default=8.)
    run.add_argument("--dry-run", action="store_true")
    sub.add_parser("verify").add_argument("--input", type=Path, required=True)
    args = cli.parse_args(argv)
    if args.action == "verify":
        return stage._print(verify(args.input.resolve()))
    source, target = args.input.resolve(), args.output.resolve()
    args.kit_roots = [k.resolve() for k in args.kit_roots]
    args.output = target
    paths = [source, target, *args.kit_roots]
    require(all(not p.is_relative_to(q) for i,p in enumerate(paths) for j,q in enumerate(paths) if i != j)
            and not target.exists() and args.per_gpu >= 1
            and min(args.gpu) >= 0 and len(set(args.gpu)) == len(args.gpu)
            and 0 < args.min_disk_gib < float("inf"), "Expected disjoint run and Kit paths, fresh output and valid GPUs")
    crashed = [(g,j,int(s)) for g,j,s in args.crashed]
    plan, record = inventory(source,crashed,args.plan_sha256)
    print(json.dumps(dict(plan_sha256=record["plan_sha256"], preserved=len(record["inherited"]),
                          crash_only=crashed)),flush=True)
    if args.dry_run:
        return 0
    require(Path(plan["solver"]).is_dir() and set(args.gpu) <= parallel.resources(target.parent)[3].keys(),
            "Missing original solver or GPU")
    for kit in args.kit_roots:
        kit.mkdir(parents=True,exist_ok=True)
    copy_verified(source,target,plan,record)

    def launch(_,cell,kit):
        require(tuple(cell) in crashed, "Cannot relaunch a completed cell")
        return stage._command("_launch",target,cell,kit)

    parallel.schedule(args,plan["cells"],launch_command=launch,
                      inspect_result=lambda root,cell,track:audit.inspect_flight(root,cell,plan))
    report = stage.verify(target)
    batch._save(target/"report.json",report)
    with (target/"slots.tsv").open("x",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(report["slots"][0]),delimiter="\t")
        writer.writeheader()
        writer.writerows(report["slots"])
    return stage._print(verify(target))


if __name__ == "__main__":
    raise SystemExit(main())
