"""Run or verify the X650 v5 periodic recovery trial using a measurement-only policy."""
import argparse
from contextlib import contextmanager
import fcntl
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from ..recovery import progress
from ..unified.stages import digest
from . import recovery_decision as core
from .recovery_decision import io, side_trial

PROTOCOL = "x650-periodic-observed-v1"
EDITION = "v5"
MODULE = "ambench_harness.x650.recovery_observed"
_build_schedule = core._manifest


def _previous(action):
    """Copy only the agent's past actions and corresponding measured tool positions."""
    pose = np.asarray(action["tcp_m"], dtype=float)
    if pose.shape != (3,) or not np.isfinite(pose).all():
        raise ValueError("Invalid past tool position")
    response = core._action(dict(skill=action["skill"], diagnosis=action["diagnosis"]))
    if action["valid"] is not response["valid"]:
        raise ValueError("Invalid previous action")
    return dict(response, tcp_m=pose.tolist())


def observation(tcp, fingers, wrist, history):
    """The reference endpoint is a public expert command, independent of fault and actual door travel."""
    sensor = io.observation(tcp, fingers, wrist)
    if core.GOAL != io.GOAL_M:
        raise ValueError("Unmatched public command")
    delta = np.subtract(sensor["goal_tcp_m"], sensor["history"][-1]["tcp_xyz_xyzw"][:3])
    return dict(instruction=sensor["instruction"], next_skill="push", skills=list(core.SKILLS),
                command_delta_m=delta.tolist(), period_s=core.PERIOD/core.HZ,
                budget_s=(core.QUESTIONS-len(history))*core.PERIOD/core.HZ,
                history=sensor["history"], previous=[_previous(a) for a in history], wrist=sensor["wrist"])


def _query(rec, tick, cell, script, history):
    if tick != len(rec.rows["t"]) or tick != core.START + len(history)*core.PERIOD:
        raise ValueError("Unexpected control tick")
    state = rec.plant.state()
    camera = side_trial.rgbd.snapshot(rec.plant.sim, rec.plant.scene, rec.control.model, state, target=None)
    view = {k: camera[k] for k in ("rgb", "depth", "K", "camera_to_world")}
    rows = core._grid(tick)[:-1]
    tcp = [rec.rows["tcp"][i] for i in rows] + [side_trial.tcp_pose(rec.control.model, state)]
    fingers = [rec.rows["fingers"][i] for i in rows] + [state[5]]
    packet = observation(tcp, fingers, view, history)
    response = (io._external(script, packet) if cell["policy"] == "external"
                else progress.decide(packet, cell["policy"]))
    action = core._action(response)
    number = len(history)
    np.savez_compressed(rec.out/f"view_{number:02d}.npz", **view)
    io._save(rec.out/f"input_{number:02d}.json", packet)
    io._save(rec.out/f"answer_{number:02d}.json", dict(tick=tick, response=response, action=action))
    history.append(dict(action, tcp_m=tcp[-1][:3].tolist()))
    return action["skill"]


def _backend(edition):
    if edition != EDITION:
        raise ValueError("This recovery entry requires v5")
    return import_module(".benchmark_v5", __package__)


def _manifest(edition, seeds, solver, script):
    backend = _backend(edition)
    if core.POLICIES != progress.POLICIES:
        raise ValueError("Incompatible policy catalogue")
    with patch.object(core, "_backend", _backend):
        meta = _build_schedule(edition, seeds, solver, script)
    meta.update(protocol=PROTOCOL, selector=backend.SELECTORS["geometry"], benchmark=backend.VERSIONS["geometry"])
    files = [Path(__file__), Path(backend.__file__), Path(progress.__file__)]
    files.extend(Path(__file__).with_name(name+".py") for name in (
        "benchmark_v4", "shelf_v4", "cloud_grasp", "cloud_execution", "grasp_safety", "rgbd", "flight",
        "check_side", "check_l1", "delivery"))
    meta["sources"].update({p.name:digest(p) for p in files})
    return meta


@contextmanager
def _runtime():
    # Scope the version-specific callbacks to this worker or verifier. Keep the
    # original v3/v4 module and its archived policy/source digest unchanged.
    with patch.multiple(core, PROTOCOL=PROTOCOL, observation=observation, decide=progress.decide,
                        _query=_query, _manifest=_manifest, _backend=_backend):
        yield


def verify(root):
    with _runtime():
        return core.verify(root)


def _config(args):
    return _manifest(args.edition, args.seed, io._build(args.arc_solver), digest(args.policy) if args.policy else None)


def _worker(args):
    meta = io._read(args.output/"manifest.json")
    if meta != _config(args) or not 0 <= args.index < len(meta["cells"]):
        raise ValueError("Changed solver, policy or schedule")
    cell = meta["cells"][args.index]
    argv = ["--job", "K3", "--seed", str(cell["seed"]), "--output", str(args.output/cell["folder"]),
            "--kit-root", str(args.kit_root), "--arc-solver", str(args.arc_solver),
            "--arc-native", "--fast-control", "--selector", meta["selector"], "--video"]
    with _runtime(), core.installed(cell, script=args.policy):
        return _backend(meta["edition"])._worker("geometry", argv)


def _run(args, options):
    meta, root = _config(args), args.output
    args.kit_root.mkdir(parents=True, exist_ok=True)
    with (args.kit_root/".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=False)
        io._save(root/"manifest.json", meta)
        for index, cell in enumerate(meta["cells"]):
            folder = root/cell["folder"]
            print("Launching", cell, flush=True)
            cmd = [sys.executable, "-u", "-B", "-m", MODULE, "_worker", str(index), *options]
            with folder.with_suffix(".log").open("x") as log:
                code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),)).returncode
            if code or _config(args) != meta:
                raise RuntimeError(f"Worker failed or implementation changed. See {folder}.log")
            io._save(folder.with_suffix(".json"), dict(cell=cell, returncode=code,
                     manifest=digest(root/"manifest.json"), files=io._files(folder)))
    result = verify(root)
    io._save(root/"summary.json", result)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    for mode in ("run", "_worker"):
        launch = modes.add_parser(mode, allow_abbrev=False)
        if mode == "_worker":
            launch.add_argument("index", type=int)
        launch.add_argument("--edition", choices=(EDITION,), default=EDITION)
        launch.add_argument("--seed", nargs="+", type=int, required=True)
        for arg in ("output", "kit-root", "arc-solver", "policy"):
            launch.add_argument("--"+arg, type=lambda value:Path(value).resolve(), required=arg != "policy")
    modes.add_parser("verify").add_argument("--input", type=Path, required=True)
    args = cli.parse_args(argv)
    if args.mode == "_worker":
        return _worker(args)
    if args.mode == "run":
        result = _run(args, argv[1:])
    else:
        result = verify(args.input)
        if result != io._read(args.input/"summary.json"):
            raise ValueError("Stored decision summary differs from replay")
    print(json.dumps(result["summary"], indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
