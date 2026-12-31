"""Isolated X650 side-entry flights, substituting one grasp proposal after its first exposure."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
from functools import wraps
import itertools
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from ..unified.stages import digest
from . import cloud_grasp, lamp_vision, mask_baseline, side_plan, side_policy, side_trial, side_vision, side_yaw
from .l1 import save_json

PROTOCOL = "x650-side-handoff-v1"
BASE = side_plan.VERSION
STRATEGIES = ("mask", "repeat")


def route(target, strategy):
    return f"{BASE}+{PROTOCOL}-{target}-{strategy}"


@contextmanager
def installed(target, strategy, *, primary="adaptive"):
    """Only in a single worker or serial verifier. Scope changes to the requested cycle."""
    if strategy not in STRATEGIES or type(target) is not int or target < 1:
        raise ValueError("Invalid target or strategy")
    cycle, run = side_policy.cycle, side_trial.run
    if primary not in ("adaptive", "cloud"):
        raise ValueError("Unsupported handoff policy")
    if primary == "cloud":
        alternate = "midpoint" if strategy == "mask" else primary
        label = cloud_grasp.POLICIES[alternate]
    else:
        label = mask_baseline.POLICY if strategy == "mask" else "adaptive"
    marker = dict(protocol=PROTOCOL, target=target, strategy=strategy, activation=None, proposal=label)

    @wraps(cycle)
    def branch(model, case, report, index, selector, move, observe, **kwargs):
        if selector != primary or not 1 <= target <= len(side_plan.targets(case)):
            raise ValueError("Expected the primary side cycle with the specified target")
        if index+1 != target:
            return cycle(model, case, report, index, selector, move, observe, **kwargs)

        if primary == "cloud":
            def first(i, name, second):
                if i != index or name != side_plan.targets(case)[index] or second or marker["activation"] is not None:
                    raise ValueError("Invalid single-exposure handoff")
                frame, record = observe(i, name, second)
                marker["activation"] = dict(tick=int(record["tick"]), target=name)
                return frame, record

            # Both selectors share the exact same pre-exposure reference.
            return cycle(model, case, report, index, alternate, move, first, **kwargs)

        with ExitStack() as scope:
            def capture(i, name, second):
                frame, record = observe(i, name, second)
                if i != index or name != side_plan.targets(case)[index]:
                    raise ValueError("Incorrect target exposure")
                if not second:
                    if marker["activation"] is not None:
                        raise ValueError("Duplicate switch")
                    marker["activation"] = dict(tick=int(record["tick"]), target=name)
                    if strategy == "mask":
                        module, key, proposal = {
                            "A": (side_yaw, "_search", mask_baseline.fruit_candidate),
                            "K": (side_vision, "_cylinder", mask_baseline.can),
                            "I": (lamp_vision, "evaluate", mask_baseline.lamp),
                        }[case["job"][0]]
                        scope.enter_context(patch.object(module, key, proposal))
                elif marker["activation"] is None:
                    raise ValueError("Second exposure without a first exposure")
                return frame, record

            return cycle(model, case, report, index, selector, move, capture, **kwargs)

    @wraps(run)
    def labelled(*args, **kwargs):
        result = run(*args, **kwargs)
        return dict(result, handoff=marker)

    # A deliberately distinct route tag prevents main-arm scoring of these flights.
    with patch.object(side_plan, "VERSION", route(target, strategy)), patch.object(side_policy, "cycle", branch), \
            patch.object(side_trial, "run", labelled):
        yield marker


def _child_command(settings, cell, folder, solver, cache):
    """The physical worker receives no reference path, footage, choices, state or outcome."""
    cmd = [sys.executable, "-u", "-m", "ambench_harness.x650.side_handoff", "_worker",
           str(cell["target"]), cell["strategy"], "--job", settings["job"], "--seed", str(settings["seed"]),
           "--selector", "adaptive", "--arc-native", "--fast-control", "--arc-solver", str(solver),
           "--kit-root", str(cache), "--output", str(folder)]
    if settings["station_jitter"]:
        cmd.append("--station-jitter")
    if settings["video"]:
        cmd.append("--video")
    return cmd


def schedule(targets, strategies, count):
    if (not targets or len(set(targets)) != len(targets)
            or any(type(t) is not int or not 1 <= t <= count for t in targets)
            or not strategies or len(set(strategies)) != len(strategies) or set(strategies)-set(STRATEGIES)):
        raise ValueError("Expected unique one-based targets and strategies")
    return [dict(target=t, strategy=s, directory=f"target-{t}-{s}") for t,s in itertools.product(targets,strategies)]


def _fingerprints(build):
    from .arc_native import _LIB
    sources = ("side_handoff", "side_trial", "side_policy", "side_plan", "side_score", "side_vision",
               "side_yaw", "mask_baseline", "lamp_score", "lamp_vision", "fast_control", "arc_native")
    libraries = ("x650_arc.json", _LIB, "c_generated_code/libacados_ocp_solver_x650_arc"+Path(_LIB).suffix)
    return dict(sources={s:digest(Path(__file__).with_name(s+".py")) for s in sources},
                solver={name:digest(build/name) for name in libraries})


def _run(args):
    from . import side_handoff_audit as audit
    reference, root, build = args.reference.resolve(), args.output.resolve(), args.arc_solver.resolve()
    cache = args.kit_root.resolve() if args.kit_root else root/"kit"
    if root.is_relative_to(reference) or cache.is_relative_to(reference):
        raise ValueError("Keep the reference archive read-only")
    source = audit.read(reference)
    conditions = audit.conditions(source)
    cells = schedule(args.target, args.strategy, len(source["row"]["targets"]))
    plan = dict(protocol=PROTOCOL, settings=conditions, targets=args.target, strategies=args.strategy, cells=cells,
                reference=source["row"]["sha256"], implementation=_fingerprints(build))
    root.mkdir(parents=True, exist_ok=False)
    save_json(root/"schedule.json", plan)
    cache.mkdir(parents=True, exist_ok=True)
    with (cache/".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cell in cells:
            stage = audit.segment(source, cell["target"])
            if not stage["eligible"]:
                print("No reference entry", cell["directory"], stage["status"], flush=True)
                continue
            folder = root/cell["directory"]
            if folder.exists() or _fingerprints(build) != plan["implementation"]:
                raise RuntimeError("Duplicate flight or changed build")
            print("Launching", cell["directory"], flush=True)
            cmd = _child_command(conditions, cell, folder, build, cache)
            with (root/(cell["directory"]+".log")).open("x") as log:
                with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),)) as process:
                    code = process.wait()
                    receipt = dict(cell=cell, pid=process.pid, returncode=code,
                                   schedule_sha256=digest(root/"schedule.json"), files=audit.hashes(folder))
            save_json(root/(cell["directory"]+".json"), receipt)
            print("Worker exit", cell["directory"], code, flush=True)
    report = audit.verify(reference, root)
    save_json(root/"handoff_summary.json", report)
    print(json.dumps(report["summary"], indent=2, allow_nan=False), flush=True)
    return 0 if report["verified"] else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_worker"]:
        target, strategy = int(argv[1]), argv[2]
        sys.argv[:] = [sys.argv[0], *argv[3:]]
        with installed(target, strategy):
            side_trial.main()
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--reference", type=Path, required=True, help="One frozen main-arm episode")
    run.add_argument("--target", type=int, nargs="+", required=True, help="One-based target ordinals")
    run.add_argument("--strategy", choices=STRATEGIES, nargs="+", default=["mask"])
    run.add_argument("--arc-solver", type=Path, required=True)
    run.add_argument("--kit-root", type=Path)
    run.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args)
    from .side_handoff_audit import verify
    report = verify(args.reference, args.input)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
