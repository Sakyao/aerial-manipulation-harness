"""Run a blind recovery episode. The V5 work-order evaluator never calls this automatically."""

import argparse
import json
import os
from pathlib import Path
import random
import sys

from .. import gpu_session, unified
from ..unified.stages import STAGES
from . import SCENARIOS
from .cases import Scenario, read
from .trial import verified_start


def cold_worker(request):
    from isaaclab.app import AppLauncher
    cache = Path.home() / ".cache/ambench-harness/grasp-kit"
    cache.mkdir(parents=True, exist_ok=True)
    sys.argv[:] = [sys.argv[0], "--portable-root", str(cache)]
    app = AppLauncher(headless=True, enable_cameras=True, physics="physx", device="cuda:0",
                      visualizer=["none"], visualizer_explicit=True, multi_gpu=False).app
    try:
        result = gpu_session.simulate(app, request)
        gpu_session.save(Path(request["output"]) / "result.json", result)
    finally:
        app.close()
    return 0


def worker_folder(root):
    return Path(root).resolve() / "episode" / "recovery"


def request_for(s, options, output, video):
    config = dict(benchmark=unified.NAME, platform="fa_hexa", device="cuda:0", controller="mpc",
                  env_profile="FAHexa-Abs-MPC", observations=dict(cameras=["wrist"], depth_source="sensor"),
                  unified_root=str(output), stage_eval=dict(stages=list(STAGES), grasp_retries=0))
    # duration() adds this argument once per target. Charge the prefix exactly
    # once, outside the common post-handoff time budget.
    return dict(case=s.case, method="quintic", output=str(worker_folder(output)), reference=str(s.root),
                config=config, video=video, duration=18.+s.handoff/unified.HZ/len(s.cycles),
                recovery=options)


def run(args):
    from ..grasp_eval import ROOT, run_worker
    from ..unified.scene import build
    options = dict(source=str(args.source.resolve()), case_id=args.case, kind=args.kind,
                   failed=str(args.failed_from.resolve()) if args.failed_from else None)
    s = Scenario(**options)
    peer = worker_folder(args.verify_start) if args.verify_start else None
    if peer:
        verified_start(peer, s)
    if (args.agent == "socket") != bool(args.endpoint):
        raise ValueError("Use --endpoint PATH with the socket agent only")
    if (args.agent == "socket") != bool(args.agent_id):
        raise ValueError("Give each socket policy a distinct --agent-id")
    if args.agent_id and args.agent_id in ("feedback", "continue", "prepare"):
        raise ValueError("Reserved agent name")
    spec = dict(scenario=options, key=s.key, agent=args.agent,
                endpoint=str(args.endpoint.resolve()) if args.endpoint else None,
                verify_start=str(peer) if peer else None)
    manifest = dict(s.describe(), agent=args.agent, agent_id=args.agent_id or args.agent,
                    video=args.video, catalogue=unified.fingerprint())
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    if args.output_dir is None:
        raise ValueError("Supply a new --output-dir")
    session = gpu_session.ready() if args.resident else None
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    gpu_session.save(output / "manifest.json", manifest)
    room = build(Path(os.environ.get("AIRVLA_ROOT", ROOT / "benchmarks/air_vla")).resolve(), output, [s.case])
    if (room["scenes"][s.case["scene"]] != s.scene or
            any(s.room["sources"].get(name) != sha for name, sha in room["sources"].items())):
        raise ValueError("Rebuilt physical scene or asset checksum differs from source")
    folder = worker_folder(output)
    folder.mkdir(parents=True)
    path = folder / "request.json"
    gpu_session.save(path, request_for(s, spec, output, args.video))
    if session:
        code, error = gpu_session.submit(path, 5400., session)
    else:
        code, error = run_worker(path, 5400.)
    if code != 0 or error:
        raise RuntimeError(f"Recovery execution failed ({code}, {error}). See {folder / 'worker.log'}")
    gpu_session.check_renderer(folder / "worker.log")
    row = read(folder / "result.json")["grasp_trial"]
    row["agent_id"] = manifest["agent_id"]
    gpu_session.save(output / "score.json", row)
    print(json.dumps({key: row[key] for key in ("case", "kind", "agent_id", "physical_start_verified",
                                                "outcome", "diagnosis", "recovered", "success", "scored_s")}))
    return 0 if row["physical_start_verified"] else 2


def suite(args):
    """Only the operator sees the shuffled private list. Each item is a fresh episode."""
    from .metrics import summarize
    starts, keys = [], set()
    for root in args.starts:
        folder = worker_folder(root)
        options = read(folder / "request.json")["recovery"]
        s = Scenario(**options["scenario"])
        if s.key in keys or options["agent"] != "prepare":
            raise ValueError("Expected unique prepared recovery starts")
        verified_start(folder, s)
        starts.append((root, s, options["scenario"]))
        keys.add(s.key)
    normal = {s.pair for _, s, _ in starts if s.label == "normal"}
    deviations = {s.pair for _, s, _ in starts if s.label != "normal"}
    if not deviations or normal != deviations:
        raise ValueError("Each deviation group needs its matched nominal control")
    random.SystemRandom().shuffle(starts)
    outputs = []
    if not args.dry_run:
        if args.output_dir is None:
            raise ValueError("Supply a new --output-dir")
        args.output_dir.mkdir(parents=True, exist_ok=False)
        gpu_session.save(args.output_dir / "schedule.json", [s.key for _, s, _ in starts])
    for i, (root, s, spec) in enumerate(starts):
        output = args.output_dir / f"item_{i:04}" if args.output_dir else None
        item = argparse.Namespace(**vars(args))
        item.output_dir, item.source, item.verify_start = output, s.root, root
        item.case, item.kind = s.case["id"], s.kind
        item.failed_from = Path(spec["failed"]) if spec.get("failed") else None
        run(item)
        outputs.append(output)
    if not args.dry_run:
        summary = summarize(outputs)
        gpu_session.save(args.output_dir / "summary.json", summary)
        return 2 if summary["excluded"] else 0
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    if argv[:1] == ["summarize"]:
        from .metrics import summarize
        parser.add_argument("runs", type=Path, nargs="+")
        args = parser.parse_args(argv[1:])
        print(json.dumps(summarize(args.runs), indent=2, allow_nan=False))
        return 0
    batch = argv[:1] == ["suite"]
    agents = ("continue", "feedback", "socket")
    if batch:
        parser.add_argument("--starts", required=True, type=Path, nargs="+", help="Paired prepare outputs")
    else:
        agents += ("prepare",)
        parser.add_argument("--source", required=True, type=Path, help="Complete V5 work-order run")
        parser.add_argument("--case", help="Case ID when the source includes several cases")
        parser.add_argument("--kind", required=True, choices=SCENARIOS)
        parser.add_argument("--failed-from", type=Path, help="Actual failed approach on the same case")
        parser.add_argument("--verify-start", type=Path, help="Also match the physical handoff of this prior run")
    parser.add_argument("--agent", choices=agents, required=True)
    parser.add_argument("--agent-id", help="Distinct identifier for a tested external policy")
    parser.add_argument("--endpoint", type=Path, help="Local JSONL Unix-domain agent socket")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv[1:] if batch else argv)
    try:
        return suite(args) if batch else run(args)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
