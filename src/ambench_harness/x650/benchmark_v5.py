"""Matched X650 geometry and midpoint proposals using only measured wrist geometry.

The v4 scenes, expert delivery references and judges are fixed. Historical fitters,
reframing, grasp retries and the recovery track are excluded from this study.
"""
import argparse
from contextlib import contextmanager, ExitStack
from functools import wraps
import sys
from unittest.mock import patch

from ..unified import missions
from . import benchmark_v2 as assets, benchmark_v4 as layout
from . import cloud_execution, cloud_grasp, grasp_safety, l1, side_trial

VERSIONS = {"geometry": "x650-nine-v5", "mask": "x650-nine-mask-v5"}
SELECTORS = {"geometry": "cloud", "mask": "midpoint"}
LAMPS, SHELVES = layout.LAMPS, layout.SHELVES
SEEDS = tuple(range(1301, 1311))
MODULE = "ambench_harness.x650.benchmark_v5"


@contextmanager
def scene(job, method):
    """Adapt only scene creation, judge and expert reference."""
    if method not in VERSIONS:
        raise ValueError("Unknown proposal method")
    if job in SHELVES:
        from . import shelf_v4
        context = shelf_v4.installed(method, historical=False)
    else:
        context = layout.scene(job, method)
    with context:
        yield


def _evidence(folder, job, seed, method, *, live=False):
    record = layout._evidence(folder, job, seed, method, live=live)
    if job in SHELVES:
        # An archived fitter's pad bias is not used by either v5 method.
        record["workstation"].pop("pad_offset_m", None)
    return dict(record, edition=VERSIONS[method])


def _labels(method):
    return dict(edition=VERSIONS[method], proposal_method=cloud_grasp.POLICIES[SELECTORS[method]],
                safety_rule=grasp_safety.RULE, pickup_motion=cloud_execution.MOTION)


def _worker(method, argv):
    job = argv[argv.index("--job")+1]
    top = job in ("K1", "A1")
    option = "--observation-policy" if top else "--selector"
    if (argv.count(option) != 1 or argv[argv.index(option)+1] != SELECTORS[method]
            or top and ("--no-active-view" not in argv or "--active-view" in argv)):
        raise ValueError("Expected one measured proposal method and a single observation")
    mod = l1 if top else side_trial
    if job.startswith("A"):
        assets._assets()
    with missions.mesh_receiver(), scene(job, method):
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
            evidence = _evidence(out, job, case["seed"], method, live=True)
            return dict(result, **_labels(method), edition_evidence=evidence)

        with patch.object(mod, "run", observed), patch.object(sys, "argv", [sys.argv[0], *argv]):
            return mod.main()


@contextmanager
def audit_context(method):
    from scripts import x650_benchmark as batch
    if method not in VERSIONS or batch.PROTOCOL["version"] != "x650-nine-v1":
        raise ValueError("Expected a fresh geometry or mask v5 context")
    selector = SELECTORS[method]
    labels = _labels(method)
    description = dict(batch.PROTOCOL, version=VERSIONS[method], require_exit=True,
                       observation_policy=labels["proposal_method"], selector=selector,
                       viewpoint_mode="single", safety_rule=grasp_safety.RULE,
                       proposal_method=labels["proposal_method"], pickup_motion=cloud_execution.MOTION,
                       perception=cloud_execution.PERCEPTION, station_jitter=list(LAMPS),
                       kitchen="meat_can_mid_counter_v4", industry="lamp_workstation_v4",
                       fruit_receiver="mesh_xy_v1", fruit_points_nm_sha256=assets.LEMON_POINTS,
                       fruit_layers=assets.LEMON_LAYERS)
    command, replay = batch._command, batch._replay

    def launch(plan, out, job, seed):
        cmd = command(plan, out, job, seed)
        cmd[cmd.index("-m")+1:cmd.index("--job")] = [MODULE, "_worker", method]
        if batch.top_entry(job):
            cmd[cmd.index("--observation-policy")+1] = selector
            cmd[cmd.index("--active-view")] = "--no-active-view"
        else:
            cmd[cmd.index("--selector")+1] = selector
        return cmd

    def check(out, job, seed, video):
        with scene(job, method):
            raw = assets._read(out/"result.json")
            if (any(raw.get(key) != value for key, value in labels.items())
                    or raw.get("perception") != cloud_execution.PERCEPTION
                    or "physics_study" in raw or "physics_sha256" in raw):
                raise ValueError("Unexpected policy, safety rule or physics intervention")
            evidence = _evidence(out, job, seed, method)
            if raw.get("edition_evidence") != evidence:
                raise ValueError("Missing or inconsistent v5 evidence")
            return dict(replay(out, job, seed, video), edition_evidence=evidence,
                        proposal_method=labels["proposal_method"], safety_rule=grasp_safety.RULE,
                        pickup_motion=cloud_execution.MOTION)

    with missions.mesh_receiver(), ExitStack() as stack:
        for key, value in (("LAMPS", LAMPS), ("PROTOCOL", description),
                           ("_command", launch), ("_replay", check)):
            stack.enter_context(patch.object(batch, key, value))
        yield batch


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("method", choices=VERSIONS)
    cli.add_argument("command", nargs=argparse.REMAINDER)
    args = cli.parse_args(argv)
    with audit_context(args.method) as batch:
        return batch.main(args.command)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        sys.exit(_worker(sys.argv[2], sys.argv[3:]))
    sys.exit(main())
