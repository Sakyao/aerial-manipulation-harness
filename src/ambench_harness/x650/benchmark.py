"""The X650 nine-task benchmark. Shared by workers and offline evidence checks."""
import argparse
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from ..tools.gripper import JAW_STOP_MARGIN_M
from ..unified import missions
from . import cloud_execution, cloud_grasp, entry_bank, expert_view, grasp_safety
from . import high_lamp, l1, scene_evidence as assets, shelf, side_plan, side_trial

MODULE = "ambench_harness.x650.benchmark"
SELECTORS = {"geometry": "stable", "mask": "midpoint"}
VERSIONS = {"geometry": "x650-nine-measured", "mask": "x650-nine-midpoint"}
SEEDS = tuple(range(1501, 1511))
LAMPS = tuple(high_lamp.ORDERS)
SHELVES = shelf.JOBS
JOBS = ("K1", "K2", "K3", "A1", "A2", "A3", *LAMPS)
BANK = Path(__file__).with_name("wall_keyframes.json")
BANK_SHA256 = "b6e05726074eaec5304fd51a469e8f69493241239d87139e025dfb49333aa84f"


def calibration():
    data = BANK.read_bytes()
    if sha256(data).hexdigest() != BANK_SHA256:
        raise ValueError("Changed expert wall calibration")
    bank = json.loads(data)
    entry_bank.validate(bank)
    return bank


@contextmanager
def installed():
    original = side_plan.station
    bank = calibration()
    # Work backwards from the sampled exposure waypoint. Keep the original
    # approach, including the time it consumes and any tracking error.
    lift = side_plan.survey(np.zeros(3), adaptive=True).tcp[-1]

    def station(case, report, index):
        if not case.get("inspection_lanes"):
            return original(case, report, index)
        job, seed = case["job"], case["seed"]
        order = {(job, seed): side_plan.targets(case)}
        sample = entry_bank.assignments(bank, order)[f"{job}-{seed}"][index]
        # Static scene landmark. Never chase a moving fruit or write state.
        landmark = np.asarray(report["objects"][sample["name"]], float)
        return landmark + sample["relative_m"] - lift

    with (missions.mesh_receiver(),
          patch.object(l1, "start_position", expert_view.overhead_home),
          patch.object(side_plan, "station", station)):
        yield


@contextmanager
def scene(job, method):
    """Scope task-specific expert references and the judge to one flight."""
    if method not in SELECTORS or job not in JOBS:
        raise ValueError("Unknown method or task")
    if job in LAMPS:
        with high_lamp.installed(method):
            yield
    elif job in SHELVES:
        with shelf.installed(method):
            yield
    else:
        yield


def evidence(folder, job, seed, method, *, live=False):
    identity = VERSIONS[method]
    folder = Path(folder)
    extra = folder/"physics.json"
    if extra.exists() or extra.is_symlink():
        raise ValueError("Unexpected physics modification")
    if job in LAMPS:
        record = high_lamp.evidence(folder, job, seed)
        return dict(record, edition=identity, workstation=record)
    record = assets.evidence(folder, job, seed, identity, live=live)
    if job in SHELVES:
        record["workstation"] = shelf.evidence(folder, job, seed)
    return record


def _labels(method):
    return dict(edition=VERSIONS[method], transfer_jaw_margin_m=JAW_STOP_MARGIN_M,
                proposal_method=cloud_grasp.POLICIES[SELECTORS[method]],
                safety_rule=grasp_safety.RULE, pickup_motion=cloud_execution.MOTION)


def _worker(method, argv):
    from . import ros_control
    transport = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    transport.add_argument("--transport", choices=ros_control.MODES, default="direct")
    opts, argv = transport.parse_known_args(argv)
    job = argv[argv.index("--job")+1]
    if method not in SELECTORS or job not in JOBS:
        raise ValueError("Unknown method or job")
    top = job in ("K1", "A1")
    option = "--observation-policy" if top else "--selector"
    if (argv.count(option) != 1 or argv[argv.index(option)+1] != SELECTORS[method]
            or top and ("--no-active-view" not in argv or "--active-view" in argv)):
        raise ValueError("Expected one measured proposal method and a single observation")
    mod = l1 if top else side_trial
    if job.startswith("A"):
        assets._assets()
    with installed(), scene(job, method):
        original = mod.run

        @wraps(original)
        def observed(plant, model, case, state, out, *args, **kwargs):
            actual = kwargs.get("observation_policy" if top else "selector")
            if not top and len(args) > 1:
                actual = args[1]
            if (case["job"] != job or actual != SELECTORS[method] or
                    top and kwargs.get("active_view") is not False):
                raise ValueError("Unexpected job, selector or viewpoint")
            result = original(plant, model, case, state, out, *args, **kwargs)
            record = evidence(out, job, case["seed"], method, live=True)
            return dict(result, **_labels(method), edition_evidence=record)

        solver = argv[argv.index("--arc-solver")+1] if opts.transport == "ros2" else None
        with (patch.object(mod, "run", observed), patch.object(sys, "argv", [sys.argv[0], *argv]),
              ros_control.session(opts.transport, solver)):
            return mod.main()


def protocol(method="geometry"):
    labels = _labels(method)
    return dict(version=VERSIONS[method], method=method, transfer_jaw_margin_m=JAW_STOP_MARGIN_M,
                controller="arc_nmpc", solver_interface="native",
                fast_control=True, observation_policy=labels["proposal_method"], selector=SELECTORS[method],
                route_version=side_plan.VERSION, station_jitter=list(LAMPS), retries=0, require_exit=True,
                viewpoint_mode="single", safety_rule=grasp_safety.RULE, proposal_method=labels["proposal_method"],
                pickup_motion=cloud_execution.MOTION, perception=cloud_execution.PERCEPTION,
                kitchen=shelf.VERSION, industry=high_lamp.VERSION, industrial_posture="vertical",
                fruit_receiver="mesh_xy_v1", fruit_points_nm_sha256=assets.LEMON_POINTS,
                fruit_layers=assets.LEMON_LAYERS, overhead_station=expert_view.RULE,
                wall_station=entry_bank.VERSION, wall_sha256=BANK_SHA256, wall_mode="continuous_survey")


@contextmanager
def audit_context(method):
    from scripts import x650_benchmark as batch
    if method not in VERSIONS:
        raise ValueError("Unknown measured method")
    with installed(), patch.object(batch, "PROTOCOL", protocol(method)):
        yield batch


def verify_episode(out, job, seed, video, method, replay):
    labels = _labels(method)
    with scene(job, method):
        raw = assets._read(out/"result.json")
        if (any(raw.get(key) != value for key, value in labels.items())
                or raw.get("perception") != cloud_execution.PERCEPTION
                or "physics_study" in raw or "physics_sha256" in raw):
            raise ValueError("Unexpected policy, safety rule or physics intervention")
        record = evidence(out, job, seed, method)
        if raw.get("edition_evidence") != record:
            raise ValueError("Missing or inconsistent scene evidence")
        return dict(replay(out, job, seed, video), edition_evidence=record,
                    proposal_method=labels["proposal_method"], safety_rule=grasp_safety.RULE,
                    pickup_motion=cloud_execution.MOTION)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["_worker"]:
        return _worker(args[1], args[2:])
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("method", choices=VERSIONS)
    cli.add_argument("command", nargs=argparse.REMAINDER)
    parsed = cli.parse_args(args)
    with audit_context(parsed.method) as batch:
        return batch.main(parsed.command)


if __name__ == "__main__":
    sys.exit(main())
