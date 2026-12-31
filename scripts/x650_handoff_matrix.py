"""Independent, resumable X650 A3/I3 physical handoffs. Never change or retry a completed cell."""
import argparse
from collections import Counter
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from ambench_harness.x650 import side_handoff as study, side_handoff_audit as audit
from ambench_harness.unified.stages import digest


PROTOCOL = "x650-side-handoff-matrix-v1"
TARGETS = {"A3": [2, 3], "I3": [2]}
SEEDS = tuple(range(301, 311))
STRATEGIES = list(study.STRATEGIES)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False, default=lambda x:x.tolist())
        stream.write("\n")


def _plan(ref, job, seeds, implementation):
    manifest = audit._raw(ref/"manifest.json")
    _require(manifest["protocol"]["version"] == "x650-nine-v1" and manifest["video"] == "all"
             and job in TARGETS and job in manifest["jobs"], "Need a frozen main shard with --video-all")
    _require(seeds and all(type(s) is int and s in SEEDS and s in manifest["seeds"] for s in seeds)
             and len(set(seeds)) == len(seeds), "Invalid or duplicate requested seed")
    return dict(protocol=PROTOCOL, job=job, seeds=seeds, targets=TARGETS[job], strategies=STRATEGIES,
                video="all", manifest_sha256=digest(ref/"manifest.json"), implementation=implementation)


def _schedule(plan, seed, source):
    settings = dict(job=plan["job"], seed=seed, video=True, station_jitter=plan["job"]=="I3")
    _require(audit.conditions(source) == settings, "Reference job, seed, video or station mismatch")
    cells = study.schedule(plan["targets"], STRATEGIES, len(source["row"]["targets"]))
    return dict(protocol=study.PROTOCOL, settings=settings, targets=plan["targets"], strategies=STRATEGIES,
                cells=cells, reference=source["row"]["sha256"], implementation=plan["implementation"])


def _paths(folder, cell):
    stem = folder/cell["directory"]
    return stem, stem.with_suffix(".log"), stem.with_suffix(".json")


def _launch(plan, folder, cell, build, cache, locks):
    out, log, receipt = _paths(folder, cell)
    # A log is opened before Popen. Even an interruption before the receipt is not a retry permit.
    if out.exists() or receipt.exists() or log.exists():
        return
    _require(study._fingerprints(build) == plan["implementation"], "Solver or implementation changed")
    command = study._child_command(plan["settings"], cell, out, build, cache)
    print(folder.name, cell["directory"], "start", flush=True)
    with log.open("x") as stream:
        with subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, pass_fds=locks) as proc:
            status = proc.wait()
    _save(receipt, dict(cell=cell, pid=proc.pid, returncode=status,
                         schedule_sha256=digest(folder/"schedule.json"), files=audit.hashes(out)))
    print(folder.name, cell["directory"], "exit", status, flush=True)


def run(args):
    ref, root, build, cache = (p.resolve() for p in (args.reference,args.output,args.arc_solver,args.kit_root))
    _require(not root.is_relative_to(ref) and not cache.is_relative_to(ref), "Read-only reference required")
    plan = _plan(ref, args.job, args.seed, study._fingerprints(build))
    if args.resume:
        _require(audit._raw(root/"matrix_plan.json") == plan, "Cannot change the registered batch")
    else:
        root.mkdir(parents=True, exist_ok=False)
        _save(root/"matrix_plan.json", plan)
    cache.mkdir(parents=True, exist_ok=True)
    ok = True
    with (root/".matrix.lock").open("a") as output_lock, (cache/".x650-benchmark.lock").open("a") as kit_lock:
        locks = output_lock.fileno(), kit_lock.fileno()
        for fd in locks:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for seed in plan["seeds"]:
            name = f"{args.job}-{seed}"
            folder = root/name
            source = audit.read(ref/name)
            schedule = _schedule(plan, seed, source)
            path = folder/"schedule.json"
            if path.exists():
                _require(args.resume and audit._raw(path)==schedule, "Changed schedule or reference")
            else:
                folder.mkdir(exist_ok=args.resume)
                _require(not any(folder.iterdir()), "Artifacts without a schedule")
                _save(path, schedule)
            for cell in schedule["cells"]:
                if audit.segment(source, cell["target"])["eligible"]:
                    _launch(schedule, folder, cell, build, cache, locks)
            report = audit.verify(ref/name, folder)
            ok &= report["verified"]
            print(name, [r["status"] for r in report["records"]], flush=True)
    return 0 if ok else 1


def _rows(ref, root, plan, seed, seen):
    name = f"{plan['job']}-{seed}"
    folder = root/name
    source = audit.read(ref/name)
    schedule = _schedule(plan, seed, source)
    if not (folder/"schedule.json").exists():
        _require(not folder.exists() or not any(folder.iterdir()), "Artifacts without a schedule")
        rows = []
        for cell in schedule["cells"]:
            target = audit.segment(source, cell["target"])
            status = "pending" if target["eligible"] else "reference_"+target["status"]
            rows.append(dict(cell, reference=target, status=status, launched=False, matched=False))
    else:
        _require(audit._raw(folder/"schedule.json")==schedule, "Inconsistent handoff plan")
        rows = audit.verify(ref/name, folder)["records"]
        for row in rows:
            out, log, receipt = _paths(folder, row)
            if row["status"] == "incomplete" and not (out.exists() or log.exists() or receipt.exists()):
                row.update(status="pending", launched=False)
            if "branch" in row:
                hashes = audit._raw(receipt)["files"]
                key = hashes["states.npz"], hashes["nmpc.csv"]
                _require(key not in seen, "Reused physical evidence")
                seen.add(key)
    return [dict(r, job=plan["job"], seed=seed, batch=str(root)) for r in rows]


def _rate(k, n):
    return k/n if n else None


def _results(segments):
    n = len(segments)
    grasp = sum(s["grasp"] for s in segments)
    full = sum(s["full_success"] for s in segments)
    return dict(n=n, stage_passed=grasp, stage_rate=_rate(grasp,n),
                full_passed=full, full_rate=_rate(full,n))


def _group(rows, slots):
    columns, pairs = {}, {}
    for method in STRATEGIES:
        cells = [r for r in rows if r["strategy"] == method]
        strict = [r for r in cells if r["matched"]]
        pairs[method] = {(r["seed"],r["target"]):r for r in strict}
        ready = sum(r["reference"]["eligible"] for r in cells)
        columns[method] = dict(
            planned=len(cells), unplanned=slots-len(cells), reference_eligible=ready,
            reference_unavailable=len(cells)-ready, reference_coverage=_rate(ready,slots),
            launched=sum(r.get("launched",False) for r in cells),
            verified_flights=sum("branch" in r for r in cells),
            matched=len(strict), coverage=_rate(len(strict),slots), matched_given_eligible=_rate(len(strict),ready),
            statuses=dict(Counter(r["status"] for r in cells)),
            reference_statuses=dict(Counter(r["reference"]["status"] for r in cells)),
            matched_outcomes=dict(Counter(r["branch"]["status"] for r in strict)),
            reference=_results([r["reference"] for r in strict]),
            branch=_results([r["branch"] for r in strict]))
    common = sorted(pairs["mask"].keys() & pairs["repeat"].keys())
    shared = {m: [pairs[m][k]["branch"] for k in common] for m in STRATEGIES}
    shared["reference"] = [pairs["mask"][k]["reference"] for k in common]
    joint = {k:_results(v) for k,v in shared.items()}
    for metric in ("grasp", "full_success"):
        ab = list(zip(shared["mask"], shared["repeat"]))
        joint[metric+"_discordant"] = dict(mask_only=sum(a[metric] and not b[metric] for a,b in ab),
                                           repeat_only=sum(b[metric] and not a[metric] for a,b in ab))
    return dict(slots=slots, methods=columns, joint=joint, joint_matched=len(common),
                joint_coverage=_rate(len(common),slots), common_slots=common)


def summarize(rows):
    jobs = {}
    all_jobs = set(SEEDS)
    for job, targets in TARGETS.items():
        selected = [r for r in rows if r["job"] == job]
        target_groups = {str(t):_group([r for r in selected if r["target"]==t], len(SEEDS)) for t in targets}
        common = set.intersection(*({s for s,t in g["common_slots"]} for g in target_groups.values()))
        all_jobs &= common
        jobs[job] = dict(targets=target_groups, pooled=_group(selected, len(SEEDS)*len(targets)),
                         joint_all_targets=len(common), joint_seeds=sorted(common))
    statuses = Counter(r["status"] for r in rows)
    missing = sum(statuses[k] for k in ("pending", "incomplete", "worker_failed", "invalid_evidence"))
    total = len(SEEDS)*sum(map(len,TARGETS.values()))*len(STRATEGIES)
    return dict(protocol=PROTOCOL, verification_started_physics=False, matrix_slots=total, planned=len(rows),
                unplanned=total-len(rows), statuses=dict(statuses), verified_flights=sum("branch" in r for r in rows),
                complete=len(rows)==total and missing==0, submitted_verified=missing==0,
                jobs=jobs, joint_all_jobs=len(all_jobs), joint_seeds=sorted(all_jobs))


def verify(args):
    output = args.output.resolve()
    refs = [ref.resolve() for ref in args.reference]
    roots = [r.resolve() for r in args.input]
    _require(not output.exists() and not any(output.is_relative_to(r) for r in refs+roots), "Use a fresh output")
    used, seen, rows, plans = set(), set(), [], []
    for root in roots:
        plan = audit._raw(root/"matrix_plan.json")
        job = plan["job"]
        matches = [ref for ref in refs if digest(ref/"manifest.json") == plan["manifest_sha256"]]
        _require(len(matches)==1, "Need one matching frozen main shard")
        ref = matches[0]
        _require(plan == _plan(ref, job, plan["seeds"], plan["implementation"]), "Changed plan")
        _require(not plans or plan["implementation"] == plans[0]["implementation"], "Different builds")
        plans.append(plan)
        for seed in plan["seeds"]:
            _require((job,seed) not in used, "Duplicate task and seed")
            used.add((job,seed))
            rows.extend(_rows(ref,root,plan,seed,seen))
            print("checked",job,seed,flush=True)
    summary = summarize(rows)
    output.mkdir(parents=True, exist_ok=False)
    _save(output/"summary.json",summary)
    _save(output/"evidence.json",dict(plans=plans,records=rows))
    with (output/"cells.tsv").open("x",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream,delimiter="\t")
        keys = ["job","seed","target","strategy","status","matched"]
        metrics = ["status","switch_tick","grasp","full_success","full_outcome"]
        writer.writerow(keys+[f"{arm}_{m}" for arm in ("reference","branch") for m in metrics]+["batch"])
        for r in rows:
            writer.writerow([r[k] for k in keys]+[r.get(a,{}).get(m) for a in ("reference","branch") for m in metrics]
                            +[r["batch"]])
    print(json.dumps({k:v for k,v in summary.items() if k!="jobs"}))
    return int(any(summary["statuses"].get(k) for k in ("worker_failed","invalid_evidence","incomplete")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    batch = commands.add_parser("run")
    batch.add_argument("--reference", type=Path, required=True)
    batch.add_argument("--job", choices=TARGETS, required=True)
    batch.add_argument("--seed", nargs="+", type=int, required=True)
    batch.add_argument("--arc-solver", type=Path, required=True)
    batch.add_argument("--kit-root", type=Path, required=True)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--video-all", action="store_true", help="Always required by protocol, even if omitted")
    batch.add_argument("--resume", action="store_true", help="Only start untouched cells from the same plan")
    check = commands.add_parser("verify")
    check.add_argument("--reference", type=Path, nargs="+", required=True)
    check.add_argument("--input", type=Path, nargs="+", required=True)
    check.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    return run(args) if args.mode=="run" else verify(args)


if __name__ == "__main__":
    sys.exit(main())
