"""Independent X650 mask-midpoint arm. Run from the repository root.

run/verify accept the same arguments as scripts/x650_benchmark.py.
offline --dev-100 ROOT_101 --dev-200 ROOT_201 --side-dev SIDE_ROOT
"""
import argparse
from contextlib import ExitStack, contextmanager
from functools import wraps
from itertools import product
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import check_l1, l1, lamp_vision, mask_baseline as mask, observation_v4, side_plan
from . import side_trial, side_vision, side_yaw, viewpoint
from .model import X650Model


ROUTE_VERSION = side_plan.VERSION + "+" + mask.POLICY
SIDE_DEV = {"K2": "side-k2-101c", "K3": "side-k3-101c", "A2": "side-a2-103d",
            "A3": "side-a3-101d", "I2": "side-i2-101c", "I3": "side-i3-101c"}


def _marked(run):
    @wraps(run)
    def tagged(*args, **kwargs):
        return dict(run(*args, **kwargs), proposal_method=mask.POLICY)
    return tagged


@contextmanager
def installed():
    """Bind only in a dedicated CLI process, including its serial offline verifier."""
    with ExitStack() as stack:
        for module, name, value in (
                (observation_v4, "POLICY", mask.POLICY), (observation_v4, "evaluate", mask.top),
                (side_plan, "VERSION", ROUTE_VERSION), (side_vision, "_cylinder", mask.can),
                (lamp_vision, "evaluate", mask.lamp), (side_yaw, "_search", mask.fruit_candidate),
                (l1, "run", _marked(l1.run)), (side_trial, "run", _marked(side_trial.run))):
            stack.enter_context(patch.object(module, name, value))
        yield


def _top_dev(model, folder):
    initial = folder / "wrist_initial.npz"
    frame = check_l1._wrist(initial if initial.exists() else folder / "wrist.npz")
    profile, grasp, refusal = mask.top(model, frame)
    row = dict(episode=folder.name, profile=profile, first_candidate=grasp is not None, refusal=refusal)
    if observation_v4.view_allowed(refusal):
        # Only the public reset reference is read. No outcome, target or fixture pose.
        home = np.asarray(json.loads((folder / "case.json").read_text())["base_init_m"])
        try:
            plan = viewpoint.plan_view(model, frame, home, l1.ARM, refusal, profile=profile)
        except ValueError as exc:
            if not str(exc).startswith("geometry_search_viewpoint_"):
                raise
            row["view_error"] = str(exc)
            return row
        row["requests_view"] = True
        if initial.exists():
            sent = json.loads((folder / "viewpoint.json").read_text())["plan"]
            if np.allclose(plan["position"], sent["position"], atol=1.e-8, rtol=0.) and abs(
                    plan["yaw"]-sent["yaw"]) < 1.e-8:
                _, second, reason = mask.top(model, check_l1._wrist(folder / "wrist.npz"), previous=frame)
                if second is not None:
                    reason = observation_v4.alignment_error(model, plan, second)
                row.update(same_view_candidate=reason is None, second_refusal=reason)
    return row


def _side_dev(model, folder, job, index):
    frame = check_l1._wrist(folder / f"wrist_{index+1}.npz")
    row = dict(episode=folder.name, target_index=index+1)
    try:
        if job.startswith("A"):
            side_yaw.evaluate(model, frame)
        elif job.startswith("I"):
            motion = "unseat" if job == "I3" and index == 0 else "lift"
            side_vision.evaluate(model, frame, shape="lamp", lamp_motion=motion)
        else:
            side_vision.evaluate(model, frame, shape="can")
    except ValueError as exc:
        if not str(exc).startswith(("side_vision_", "side_yaw_", "lamp_")):
            raise
        row.update(first_candidate=False, refusal=str(exc))
        if str(exc).startswith("side_yaw_needs_view:"):
            try:
                side_yaw.plan_view(model, frame)
                row["requests_view"] = True
            except ValueError as error:
                if not str(error).startswith("side_yaw_"):
                    raise
                row["view_error"] = str(error)
    else:
        row["first_candidate"] = True
    return row


def offline(dev_100, dev_200, side_dev):
    """Only the two predeclared development blocks. Never counts physical successes."""
    model = X650Model("tilt")
    rows = {job: [] for job in ("K1", "A1", "I1")}
    with installed():
        for start, base in ((101, dev_100), (201, dev_200)):
            for job, seed in product(rows, range(start, start+10)):
                rows[job].append(_top_dev(model, base / job / f"{job}-{seed}"))
        for job, folder in SIDE_DEV.items():
            count = {"I3": 2, "A3": 3}.get(job, 1)
            rows[job] = [_side_dev(model, side_dev / folder, job, i) for i in range(count)]
    counts = {job: dict(frames=len(items), first_candidate=sum(r["first_candidate"] for r in items),
                        proposed_views=sum(r.get("requests_view", False) for r in items))
              for job, items in rows.items()}
    return dict(mode="development_proposals_only", proposal_method=mask.POLICY,
                physics_executed=False, counts=counts, observations=rows)


@contextmanager
def audit_context():
    """Return the standard batch API bound to this arm for a serial replay or run."""
    # Same matrix, per-cache lock, process separation, archive rules and raw
    # evidence audit as the main arm. The two protocols cannot share a manifest.
    from scripts import x650_benchmark as batch

    protocol = dict(batch.PROTOCOL, version="x650-nine-mask-v1", proposal_method=mask.POLICY,
                    observation_policy=mask.POLICY, route_version=ROUTE_VERSION,
                    fixed_top_insertion_m=mask.INSERTION_M)
    original_command, original_replay = batch._command, batch._replay

    def command(plan, out, job, seed):
        cmd = original_command(plan, out, job, seed)
        i = cmd.index("-m") + 1
        cmd[i:i+1] = ["ambench_harness.x650.mask_study", "_worker", cmd[i].split(".")[-1]]
        return cmd

    def replay(out, job, seed, video):
        if json.loads((out / "result.json").read_text()).get("proposal_method") != mask.POLICY:
            raise ValueError("Expected a marked mask-midpoint trial")
        return dict(original_replay(out, job, seed, video), proposal_method=mask.POLICY)

    with installed(), patch.object(batch, "PROTOCOL", protocol), patch.object(batch, "_command", command), \
            patch.object(batch, "_replay", replay):
        yield batch


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] in (["run"], ["verify"]):
        with audit_context() as batch:
            return batch.main(argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["offline"])
    parser.add_argument("--dev-100", type=Path, required=True)
    parser.add_argument("--dev-200", type=Path, required=True)
    parser.add_argument("--side-dev", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(offline(args.dev_100, args.dev_200, args.side_dev), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker = {"l1": l1, "side_trial": side_trial}[sys.argv[2]]
        del sys.argv[1:3]
        with installed():
            worker.main()
    else:
        sys.exit(main())
