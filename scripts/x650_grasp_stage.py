"""Prepare, verify and compare single-exposure X650 grasp entries on the high-fixture suite."""
import argparse
from collections import Counter
import csv
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys

from ambench_harness.unified.stages import digest
from ambench_harness.unified.texture_assets import check_texture_references
from ambench_harness.x650 import benchmark as high, entry_bank, expert_view as qa, physics_device, ros_control
from ambench_harness.x650 import grasp_stage as stage, grasp_stage_audit as audit
from scripts import x650_benchmark as batch, x650_parallel as parallel


MODULE = "scripts.x650_grasp_stage"


def prepare_plan(jobs, seeds, solver, *, expert_route=stage.EXPERT_ROUTE, reuse=None,
                 calibration=None, replica=0, device="cpu", transport="direct"):
    batch._validate(jobs, seeds)
    if expert_route not in (None, stage.EXPERT_ROUTE):
        raise ValueError("Unknown expert prefix")
    cells = [["expert", j, s] for s in seeds for j in sorted(jobs, key=lambda j:j[-1], reverse=True)]
    entries = {f"{j}-{s}":stage.targets(j, s) for _, j, s in cells}
    plan = dict(mode="prepare", rule=qa.RULE, scene=high.VERSIONS["geometry"],
                jobs=list(jobs), seeds=list(seeds), solver=str(solver), cells=cells,
                targets=entries, planned=sum(map(len, entries.values())), **physics_device.options(device))
    if transport not in ros_control.MODES:
        raise ValueError("Unknown control transport")
    if transport != "direct":
        plan["transport"] = transport
    if replica and calibration is None:
        raise ValueError("A replica requires a wall calibration")
    original = dict(plan)
    if calibration is not None:
        path = Path(calibration).resolve()
        bank = audit.read(path)
        orders = {(j, s):entries[f"{j}-{s}"] for _, j, s in cells}
        starts = entry_bank.assignments(bank, orders, replica)
        # Other jobs still have a single expert flight with their original prerequisites.
        plan["cells"] = [[group, j, s] for _, j, s in cells for group in (
            [f"expert-{i+1}" for i in range(len(entries[f"{j}-{s}"]))]
            if f"{j}-{s}" in starts else ["expert"])]
        seen = {r["seed"] for r in bank["samples"]+bank["excluded"]}
        plan.update(wall_starts=starts, calibration=dict(path=str(path), sha256=digest(path),
                    version=entry_bank.VERSION, replica=replica, development_overlap=sorted(seen.intersection(seeds))))
    if reuse is not None:
        # Only a complete, matching original plan is a valid source. Route
        # dependencies determine the split before reading any flight outcome.
        reuse = Path(reuse).resolve()
        if expert_route != stage.EXPERT_ROUTE or audit.read(reuse/"plan.json") != original:
            raise ValueError("Expected the original preparation plan with identical jobs, seeds and solver")
        receipts = {}
        for _, job, seed in cells:
            key = f"{job}-{seed}"
            if key in plan.get("wall_starts", {}):
                continue
            if len(entries[key]) > 1:
                with high.scene(job, "geometry"):
                    if stage.side_trial.make_case(job, seed).get("inspection_lanes"):
                        continue
            receipts[key] = digest(reuse/"expert"/key/"exit.json")
        if not 0 < len(receipts) < len(cells):
            raise ValueError("Expected both unchanged and updated expert routes")
        plan["reuse"] = dict(root=str(reuse), plan_sha256=digest(reuse/"plan.json"), receipts=receipts)
    if expert_route is not None:
        plan["expert_route"] = expert_route
    return plan


def calibrate(root, jobs):
    """Audit every registered source. No tested methods or recursively generated starts."""
    plan = audit.read(root/"plan.json")
    if (plan["mode"] != "prepare" or not jobs or len(set(jobs)) != len(jobs)
            or not set(jobs) <= set(entry_bank.WALL_JOBS).intersection(plan["jobs"])
            or "calibration" in plan or _expected_preparation(plan) != plan):
        raise ValueError("Expected an original expert batch covering the wall jobs")
    flights = [audit.inspect_flight(root, cell, plan) for cell in plan["cells"] if cell[1] in jobs]
    bank = entry_bank.collect(flights, digest(root/"plan.json"))
    return dict(bank, source=str(root.resolve()), jobs=list(jobs))


def _confirm_calibration(plan):
    """Re-extract once per batch audit from saved evidence, with no new flight."""
    if "calibration" not in plan:
        return
    ref = plan["calibration"]
    path = Path(ref["path"])
    bank = audit.read(path)
    if digest(path) != ref["sha256"]:
        raise ValueError("Changed expert calibration or source")
    if ref["sha256"] == high.BANK_SHA256:
        # Published calibration is content-bound and has no server-local source path.
        if bank != high.calibration():
            raise ValueError("Changed bundled calibration")
    elif not bank.get("source") or calibrate(Path(bank["source"]), bank["jobs"]) != bank:
        raise ValueError("Changed expert calibration or source")


def _expected_preparation(plan):
    bank = plan.get("calibration", {})
    return prepare_plan(plan["jobs"], plan["seeds"], plan["solver"],
                        expert_route=plan.get("expert_route"), reuse=plan.get("reuse", {}).get("root"),
                        calibration=bank.get("path"), replica=bank.get("replica", 0),
                        device=physics_device.planned(plan), transport=plan.get("transport", "direct"))


def run_plan(root, methods, solver, *, pointing=None, segmentation=None):
    if (not methods or len(set(methods)) != len(methods)
            or any(method not in stage.METHODS for method in methods)):
        raise ValueError("Expected distinct registered methods")
    source = audit.read(root/"plan.json")
    if source["mode"] != "prepare":
        raise ValueError("The input must be a prepared expert batch")
    admitted = verify(root)
    if not admitted["ready"]:
        raise ValueError("Incomplete or rejected expert input batch. Inspect the preparation report")
    hashes = {k:[None]*len(names) for k, names in source["targets"].items()}
    cells = []
    for row in admitted["slots"]:
        j, s, i = row["job"], row["seed"], row["index"]
        hashes[f"{j}-{s}"][i-1] = row["sha256"]
        cells.extend([[f"{m}-{i}", j, s] for m in methods])
    if (pointing is not None) != any(m in stage.RGB_METHODS for m in methods):
        raise ValueError("Image-based methods require frozen RGB responses")
    if (segmentation is not None) != ("segmented" in methods):
        raise ValueError("The segmented method requires frozen segmentation outputs")
    if pointing is not None:
        from scripts import x650_stage_pointing as points
        scores = audit.read(pointing.with_name("pointing.json"))
        if scores["protocol"] != points.PROTOCOL or scores["response_sha256"] != digest(pointing):
            raise ValueError("Unverified or changed model responses")
        source.update(pointing=str(pointing.resolve()), response_sha256=digest(pointing),
                      answers=points.validate(pointing, root, source, admitted["slots"]))
    if segmentation is not None:
        from scripts import x650_stage_masks as masks
        summary = audit.read(segmentation.with_name("segments.json"))
        if summary.get("predictions_sha256") != digest(segmentation):
            raise ValueError("Changed prompt mask record")
        bound = masks.validate(segmentation, root, source, admitted["slots"], pointing)
        # Only predictions from the registered public point may go to this arm.
        source.update(segmentation=str(segmentation.resolve()), predictions_sha256=digest(segmentation),
                      segments={k:v["vlm"] for k,v in bound.items()})
    return dict(source, mode="run", solver=str(solver), methods=list(methods),
                identities={m:stage.METHODS[m] for m in methods}, input=str(root),
                source_plan_sha256=digest(root/"plan.json"), cells=cells, hashes=hashes)


def summarize(plan, flights, issues):
    """Never turn a missing slot into a method refusal or a smaller denominator."""
    by_cell = {(r["method"],r["job"],r["seed"],r["target"]):r for r in flights}
    slots = []
    testing = plan["mode"] == "run"
    for group, job, seed in plan["cells"]:
        method, target, _, _ = audit.worker_args(plan, (group, job, seed))
        row = by_cell.get((method, job, seed, target))
        names = plan["targets"][f"{job}-{seed}"]
        by_index = {e.get("index", k):e for k, e in enumerate(row["entries"], 1)} if row else {}
        for i, name in enumerate(names, 1):
            if target and i != target:
                continue
            item = by_index.get(i)
            status = (row["outcome"] if row else "missing_evidence")
            if not testing and item:
                status = "accepted" if item["check"]["qualified"] else "invalid_expert_view"
            check = item["check"] if item else {}
            slots.append(dict(method=method or "expert", job=job, seed=seed, index=i, name=name,
                status=status, observed=bool(item), reasons=",".join(check.get("reasons", ())),
                inherited=row.get("inherited", False) if row else False,
                margin_px=min(check.get("margins_px", [None])), pixels=check.get("pixels"),
                mismatch=item.get("mismatch") if item else None, failure=row.get("failure") if row else None,
                sha256=item.get("source_sha256", item["sha256"]) if item else None,
                grasped=row["grasped"] if row else None))
    expected = "scored" if testing else "accepted"
    ready = (not issues and len(slots) == plan["planned"]*len(plan.get("methods", ["expert"]))
             and all(r["status"] == expected for r in slots))
    totals = []
    for method in plan.get("methods", ["expert"]):
        for job in [*plan["jobs"], "all"]:
            rows = [r for r in slots if r["method"] == method and job in ("all", r["job"])]
            count = sum(r["status"] == expected for r in rows)
            grasps = sum(r["grasped"] is True for r in rows) if testing and ready else None
            totals.append(dict(method=method, job=job, planned=len(rows), observed=sum(r["observed"] for r in rows),
                eligible=count, statuses=dict(Counter(r["status"] for r in rows)),
                grasps=grasps, grasp_rate=grasps/len(rows) if grasps is not None else None))
    report = dict(mode=plan["mode"], ready=ready, planned_per_method=plan["planned"],
                  totals=totals, issues=issues, slots=slots, flights=flights)
    report.update(physics_device.options(physics_device.planned(plan)))
    if "calibration" in plan:
        report["calibration"] = plan["calibration"]
    return report


def verify(root):
    plan = audit.read(root/"plan.json")
    if plan["mode"] == "prepare":
        expected = _expected_preparation(plan)
        _confirm_calibration(plan)
    elif plan["mode"] == "run":
        expected = run_plan(Path(plan["input"]), plan["methods"], plan["solver"],
                            pointing=Path(plan["pointing"]) if plan.get("pointing") else None,
                            segmentation=Path(plan["segmentation"]) if plan.get("segmentation") else None)
    else:
        raise ValueError("Unknown stage protocol")
    if expected != plan:
        raise ValueError("Stage plan changed")
    flights, issues = [], []
    for cell in plan["cells"]:
        try:
            flights.append(audit.inspect_flight(root, cell, plan))
        except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
            issues.append(dict(cell=cell, reason=str(exc)))
    return summarize(plan, flights, issues)


def frozen_plan(source, expected):
    """A complete physical preparation can be rescored, never repaired by extra flights."""
    original = audit.read(source/"plan.json")
    comparison = dict(expected)
    if "calibration" in expected and "calibration" in original:
        # Identical bundled calibration can be installed at another absolute path.
        comparison["calibration"] = dict(expected["calibration"], path=original["calibration"]["path"])
    if original != comparison or "reuse" in original or original["mode"] != "prepare":
        raise ValueError("Frozen input plan, calibration, solver or control conditions differ")
    progress = audit.read(source/"progress.json")
    if progress["running"] or progress["planned"] != len(original["cells"]):
        raise ValueError("Original preparation still running or incomplete")
    for cell in original["cells"]:
        folder = parallel.folder(source, cell)
        if (folder.resolve() != folder or not (folder/"exit.json").is_file()
                or any(p.is_symlink() for p in folder.rglob("*"))):
            raise ValueError("Missing or linked frozen flight evidence")
        for layer in folder.glob("*.usda"):
            check_texture_references(layer)
    admitted = verify(source)
    if not admitted["ready"] or admitted["issues"]:
        raise ValueError("Original physical observations did not pass fresh verification")
    return original


def copy_prepared(source, root, plan):
    """Copy the original receipts and physical records. This branch cannot invoke Kit."""
    shutil.copyfile(source/"plan.json", root/"plan.json")
    if audit.read(root/"plan.json") != plan:
        raise ValueError("Original plan changed during revalidation")
    rows, receipts = [], []
    for cell in plan["cells"]:
        before, after = parallel.folder(source, cell), parallel.folder(root, cell)
        shutil.copytree(before, after, symlinks=True)
        receipt = digest(before/"exit.json")
        if (receipt != digest(after/"exit.json") or any(p.is_symlink() for p in after.rglob("*"))):
            raise ValueError("Stored record changed or contains linked evidence")
        rows.append(audit.inspect_flight(root, cell, plan))
        receipts.append(dict(cell=cell, exit_sha256=receipt))
    batch._save(root/"prepared_source.json", dict(source=str(source), receipts=receipts,
                                                 plan_sha256=digest(root/"plan.json")))
    batch._save(root/"progress.json", dict(planned=len(rows), checked=len(rows),
                                          rows=rows, running=[], issues=[]))


def _worker(mode, root, group, job, number, kit):
    root, kit, cell = Path(root), Path(kit), (group, job, int(number))
    plan = audit.read(root/"plan.json")
    method, target, source, hashes = audit.worker_args(plan, cell)
    if group == "expert" and f"{job}-{number}" in plan.get("reuse", {}).get("receipts", {}):
        raise ValueError("Inherited observations cannot be relaunched")
    out = parallel.folder(root, cell)
    if out.exists():
        raise FileExistsError(out)
    if mode == "_worker":
        return stage.fly(job, cell[2], out, kit, plan["solver"], method=method,
                         target=target, source=source, hashes=hashes, expert_route=plan.get("expert_route"),
                         device=physics_device.planned(plan), transport=plan.get("transport", "direct"),
                         assignment=audit.assignment_for(plan, cell, target), answer=audit.answer_for(plan, cell, target))
    # Kit may terminate the interpreter during app.close(). Only the parent
    # can attest to a clean exit and bind the last files actually on disk.
    with (kit/".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        version = digest(root/"plan.json")
        child = subprocess.run(_command("_worker", root, cell, kit), pass_fds=(lock.fileno(),))
        if out.is_dir():
            batch._save(out/"exit.json", dict(returncode=child.returncode,
                plan_sha256=version, files=audit.evidence_files(out)))
        return child.returncode


def _command(mode, root, cell, kit):
    return [sys.executable, "-uB", "-m", MODULE, mode, str(root), *map(str, cell), str(kit)]


def _print(report):
    print(json.dumps({k:report[k] for k in ("mode","ready","totals","issues")}, indent=2))
    return 0 if report["ready"] else 2


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] in (["_launch"], ["_worker"]):
        return _worker(*argv)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("calibrate", help="Extract verified first-exposure offsets from wall experts")
    fit.add_argument("--input", type=Path, required=True)
    fit.add_argument("--jobs", choices=entry_bank.WALL_JOBS, nargs="+", default=["A3"])
    fit.add_argument("--output", type=Path, required=True)
    sub.add_parser("verify").add_argument("--input", type=Path, required=True)
    collect = sub.add_parser("prepare")
    collect.add_argument("--physics-device", choices=physics_device.WORKER_DEVICES, default=physics_device.DEFAULT,
                         help="All subsequent runs inherit the prepared physics device")
    collect.add_argument("--prepared-inputs", type=Path, help="Verify and copy all frozen observations without flight")
    collect.add_argument("--fruit-calibration", type=Path,
                         help="Reset each fruit wall target independently using the frozen sample bank")
    collect.add_argument("--replica", type=int, default=0, help="Predeclared start replicate")
    collect.add_argument("--reuse-unaffected", type=Path,
                         help="Reuse every unchanged order from a matching original input plan")
    collect.add_argument("--jobs", choices=batch.JOBS, nargs="+", default=batch.JOBS)
    collect.add_argument("--seed", nargs="+", type=int, required=True)
    run = sub.add_parser("run")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--physics-device", choices=physics_device.WORKER_DEVICES,
                     help="Optional assertion. Must match the prepared input batch")
    run.add_argument("--pointing", type=Path, help="Verified precomputed RGB responses")
    run.add_argument("--segmentation", type=Path, help="Verified SAM predictions for segmented")
    run.add_argument("--methods", choices=stage.METHODS, nargs="+", required=True)
    for parser in (collect, run):
        parser.add_argument("--gpu", type=int, nargs="+", required=True)
        parser.add_argument("--per-gpu", type=int, default=2)
        parser.add_argument("--kit-roots", type=Path, nargs="+", required=True)
        parser.add_argument("--min-disk-gib", type=float, default=8.)
        parser.add_argument("--arc-solver", type=Path, required=True)
        parser.add_argument("--transport", choices=ros_control.MODES)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--dry-run", action="store_true")
    args = cli.parse_args(argv)
    if args.action == "calibrate":
        source = args.input.resolve()
        if args.output.resolve().is_relative_to(source):
            cli.error("Keep the calibration outside the source flight folder")
        bank = calibrate(source, args.jobs)
        with args.output.open("x") as stream:
            json.dump(bank, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps(dict(planned=bank["planned"], accepted=len(bank["samples"]),
                              excluded=len(bank["excluded"]), sha256=digest(args.output))))
        return 0
    if args.action == "verify":
        return _print(verify(args.input.resolve()))
    root = args.output = args.output.resolve()
    args.kit_roots = [p.resolve() for p in args.kit_roots]
    solver = args.arc_solver.resolve()
    if (any(len(x) != len(set(x)) for x in (args.kit_roots, args.gpu))
            or min(args.gpu) < 0 or args.per_gpu < 1 or not 0 < args.min_disk_gib < float("inf")
            or any(k.is_relative_to(root) or root.is_relative_to(k) for k in args.kit_roots)):
        cli.error("Use distinct GPUs and dedicated Kit paths separate from output")
    frozen = None
    if args.action == "prepare":
        source = args.reuse_unaffected.resolve() if args.reuse_unaffected else None
        if source and any(p.is_relative_to(source) or source.is_relative_to(p) for p in [root, *args.kit_roots]):
            cli.error("Keep input, output and Kit paths separate")
        calibration = args.fruit_calibration
        if calibration is None and set(args.jobs).intersection(entry_bank.WALL_JOBS):
            high.calibration()
            calibration = high.BANK
        plan = prepare_plan(args.jobs, args.seed, solver, reuse=source,
                            calibration=calibration, replica=args.replica, device=args.physics_device,
                            transport=args.transport or "direct")
        _confirm_calibration(plan)
        if args.prepared_inputs:
            frozen = args.prepared_inputs.resolve()
            if (source or args.prepared_inputs.is_symlink() or
                    any(p.is_relative_to(frozen) or frozen.is_relative_to(p) for p in [root, *args.kit_roots])):
                cli.error("Frozen observations, output and Kit paths must be separate")
            plan = frozen_plan(frozen, plan)
    else:
        source = args.input.resolve()
        if any(p.is_relative_to(source) or source.is_relative_to(p) for p in [root, *args.kit_roots]):
            cli.error("Keep input, output and Kit paths separate")
        if args.physics_device and args.physics_device != physics_device.planned(audit.read(source/"plan.json")):
            cli.error("Physics device must match the original preparation")
        plan = run_plan(source, args.methods, solver, pointing=args.pointing, segmentation=args.segmentation)
    if args.transport and args.transport != plan.get("transport", "direct"):
        cli.error("Control transport must match the original preparation")
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if plan.get("transport") == "ros2":
        ros_control.settings()
    if not solver.is_dir() or not set(args.gpu) <= parallel.resources(root.parent)[3].keys():
        cli.error("Missing solver directory or GPU")
    root.mkdir(exist_ok=False)
    if frozen is not None:
        copy_prepared(frozen, root, plan)
    else:
        batch._save(root/"plan.json", plan)
        for kit in args.kit_roots:
            kit.mkdir(parents=True, exist_ok=True)
        for group in {cell[0] for cell in plan["cells"]}:
            (root/group).mkdir()
        parallel.schedule(args, plan["cells"],
            launch_command=lambda args,cell,kit: _command("_launch", root, cell, kit),
            inherited=lambda c: c[0] == "expert" and f"{c[1]}-{c[2]}" in plan.get("reuse", {}).get("receipts", {}),
            inspect_result=lambda root,cell,track: audit.inspect_flight(root, cell, plan))
    report = verify(root)
    batch._save(root/"report.json", report)
    with (root/"slots.tsv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["slots"][0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(report["slots"])
    return _print(report)


if __name__ == "__main__":
    sys.exit(main())
