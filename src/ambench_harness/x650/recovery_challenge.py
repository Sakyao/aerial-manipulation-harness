"""One live K3 decision during a physical push. Run or audit from the project root."""
import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ..unified import missions
from ..unified.stages import digest
from . import benchmark, check_l1, recover_protocol, side_plan as plan, side_trial
from .flight import HZ

PROTOCOL = "x650-k3-door-recovery-v1"
GOAL_M = .48
ENDPOINTS = {"nominal": GOAL_M, "short": .30}
BUILTINS = ("continue", "feedback")
SKILLS = ("continue", "finish_push")
HANDOFF = 14 * HZ
SLOT = round(4.5 * HZ)
SAMPLES = range(HANDOFF-HZ, HANDOFF+1, HZ//10)


def _pad(route, count):
    remaining = count - len(route.finish())
    if remaining < 0:
        raise ValueError("Push exceeds its allotted time")
    route.wait("access", "hold_handle", remaining/HZ)


def prefix(case, previous, condition):
    """Shorten the commanded push. No door or robot state is ever assigned."""
    if case["job"] != "K3" or condition not in ENDPOINTS:
        raise ValueError("Expected a K3 door condition")
    route = plan.Route(previous)
    route.move("access", "reach_handle", plan._handle(case["initial_open_m"])-[0., .062, 0.])
    route.move("access", "push", plan._handle(ENDPOINTS[condition]), speed=.065, hold=.45)
    _pad(route, HANDOFF)
    return route.finish()


def tail(case, report, previous, skill):
    """Both choices use the same slot and the original door travel and time limits."""
    if skill not in SKILLS:
        raise ValueError("Unrecognized door skill")
    route = plan.Route(previous)
    # Leave both sides of the split at zero velocity, including finite differences.
    route.wait("access", "hold_handle", .05)
    if skill == "finish_push":
        route.move("access", "finish_push", plan._handle(GOAL_M), speed=.065, hold=.45)
    _pad(route, SLOT)
    route.move("access", "clear_door", route.point-[.30, 0., 0.])
    route.move("access", "front_view", plan.station(case, report, 0), hold=1.)
    path = route.finish()
    if HANDOFF+len(path) > HZ*case["access_budget_s"]:
        raise ValueError("Recovery exceeds K3 access budget")
    return path


def _join(a, b):
    return plan.Schedule(*(np.concatenate((getattr(a, k), getattr(b, k)))
                           for k in ("tcp", "grip", "phases", "segments", "heading")))


def _pixels(encoded):
    """Read only the plain, single-frame PNG format produced by our sensor.

    The receipt separately binds the exact encoded bytes. Different zlib builds
    can compress the same measurements differently on another replay machine.
    """
    from base64 import b64decode
    from io import BytesIO
    from PIL import Image
    if not isinstance(encoded, str) or not 0 < len(encoded) <= 2**20:
        raise ValueError("Invalid camera payload")
    raw = b64decode(encoded, validate=True)
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Expected a PNG frame")
    pos, kinds = 8, []
    while pos < len(raw):
        size = int.from_bytes(raw[pos:pos+4], "big")
        kinds.append(raw[pos+4:pos+8])
        pos += size+12
    if (pos != len(raw) or len(kinds) < 3 or kinds[0] != b"IHDR" or kinds[-1] != b"IEND"
            or set(kinds[1:-1]) != {b"IDAT"}):
        raise ValueError("Unexpected PNG metadata or trailing bytes")
    with Image.open(BytesIO(raw)) as im:
        if im.format != "PNG" or im.size != (384,384):
            raise ValueError("Incorrect PNG dimensions")
        im.verify()
    with Image.open(BytesIO(raw)) as im:
        return im.mode, np.array(im)


def _same_observation(measured, recorded):
    """Allow only lossless encoding differences. Never change a policy packet."""
    if not isinstance(recorded, dict) or not isinstance(recorded.get("wrist"), dict):
        return False
    camera = dict(recorded["wrist"])
    for key in ("rgb_png", "depth_mm_png"):
        a, b = measured["wrist"][key], camera.get(key)
        if a != b:
            first_mode, first = _pixels(a)
            other_mode, other = _pixels(b)
            if first_mode != other_mode or first.dtype != other.dtype or not np.array_equal(first,other):
                return False
            camera[key] = a
    return json.dumps(measured, sort_keys=True, allow_nan=False) == json.dumps(
        dict(recorded, wrist=camera), sort_keys=True, allow_nan=False)


def observation(tcp, fingers, wrist):
    """Whitelist recent measurements, RGB-D, camera calibration and public goals only."""
    tcp, fingers = np.asarray(tcp), np.asarray(fingers)
    n = len(SAMPLES)
    if (tcp.shape != (n, 7) or fingers.shape != (n, 2)
            or not np.isfinite(tcp).all() or not np.isfinite(fingers).all()):
        raise ValueError("Invalid wrist or finger samples")
    history = [dict(ago_s=(HANDOFF-t)/HZ, tcp_xyz_xyzw=pose.tolist(), finger_travel_m=gap.tolist())
               for t, pose, gap in zip(SAMPLES, tcp, fingers)]
    rgb, depth = wrist["rgb"], wrist["depth"]
    if rgb.shape != (384, 384, 3) or rgb.dtype != np.uint8 or depth.shape != rgb.shape[:2]:
        raise ValueError("Invalid door-decision image")
    valid = np.isfinite(depth) & (depth > 0.) & (depth <= 65.535)
    mm = np.rint(np.where(valid, depth, 0.)*1000).astype(np.uint16)
    k, optical = wrist["K"], wrist["camera_to_world"]
    if (not mm.any() or k.shape != (3, 3) or optical.shape != (4, 4) or not np.isfinite(k).all()
            or not np.isfinite(optical).all() or min(k[0, 0], k[1, 1]) <= 0):
        raise ValueError("Missing wrist depth or calibration")
    camera = dict(rgb_png=recover_protocol._png(rgb), depth_mm_png=recover_protocol._png(mm),
                  K=k.tolist(), camera_to_world=optical.tolist())
    return dict(instruction="Open the sliding door for access to the can. Then withdraw to pick.",
                goal_tcp_m=plan._handle(GOAL_M).tolist(), next_skill="clear_door",
                skills=list(SKILLS), budget_s=SLOT/HZ, history=history, wrist=camera)


def decide(packet, policy):
    """A deliberately simple proprioceptive reference. No privileged door measurement."""
    if policy not in BUILTINS:
        raise ValueError("Expected a built-in policy")
    y = np.median([s["tcp_xyz_xyzw"][1] for s in packet["history"][-3:]])
    if policy == "feedback" and packet["goal_tcp_m"][1]-y > .10:
        return dict(diagnosis="blocked", skill="finish_push")
    return dict(diagnosis="normal", skill="continue")


def _interpret(response):
    # Invalid or absent answers cannot earn a correct decision or credited recovery.
    valid = (isinstance(response, dict) and set(response) == {"diagnosis", "skill"}
             and response["diagnosis"] in ("blocked", "normal", "uncertain")
             and response["skill"] in SKILLS)
    return dict(valid=valid, diagnosis=response["diagnosis"] if valid else "invalid",
                skill=response["skill"] if valid else "continue")


def _external(script, packet):
    """A trusted local JSON-lines adapter, separate from the simulation process."""
    with TemporaryDirectory() as directory:
        try:
            proc = subprocess.run([sys.executable, "-I", "-B", str(script)], cwd=directory,
                                  input=json.dumps(packet, allow_nan=False).encode()+b"\n",
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60)
        except subprocess.TimeoutExpired:
            return "timeout"
    if proc.returncode or len(proc.stdout) > 2048:
        return "process_error"
    try:
        response = json.loads(proc.stdout)
        json.dumps(response, allow_nan=False)
    except (ValueError, RecursionError):
        return "invalid_json"
    return response


def _save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def _read(path):
    if path.is_symlink():
        raise ValueError("Unexpected evidence symlink")
    return json.loads(path.read_bytes())


def _query(rec, policy, script):
    if len(rec.rows["t"]) != HANDOFF:
        raise ValueError("Unexpected decision tick")
    state = rec.plant.state()
    frame = side_trial.rgbd.snapshot(rec.plant.sim, rec.plant.scene, rec.control.model,
                                     state, target=missions.DOOR)
    view = {k:frame[k] for k in ("rgb", "depth", "K", "camera_to_world")}
    tcp = [rec.rows["tcp"][k] for k in SAMPLES[:-1]] + [side_trial.tcp_pose(rec.control.model, state)]
    fingers = [rec.rows["fingers"][k] for k in SAMPLES[:-1]] + [state[5]]
    packet = observation(tcp, fingers, view)
    response = _external(script, packet) if policy == "external" else decide(packet, policy)
    action = _interpret(response)
    np.savez_compressed(rec.out/"door_view.npz", **view)
    _save(rec.out/"public.json", packet)
    _save(rec.out/"decision.json", dict(response=response, action=action))
    return action["skill"]


@contextmanager
def installed(cell, *, script=None, replay_skill=None):
    """Scope the insertion to one serial worker or verifier. Keep the original scorer."""
    step = side_trial.Recorder.step

    def access(case, report, index, previous):
        if index:
            raise ValueError("K3 has one access")
        first = prefix(case, previous, cell["condition"])
        if replay_skill is None:
            return first
        return _join(first, tail(case, report, first.tcp[-1], replay_skill))

    def split(rec, index, route):
        initial = not rec.rows["t"]
        step(rec, index, route)
        if initial:
            skill = _query(rec, cell["policy"], script)
            step(rec, index, tail(rec.case, rec.plant.report, route.tcp[-1], skill))

    with patch.object(plan, "VERSION", plan.VERSION+"+"+PROTOCOL), patch.object(plan, "access", access), \
            patch.object(side_trial.Recorder, "step", split if replay_skill is None else step):
        yield


def evaluate(start_m, score, action):
    """Classify by the measured opening, separately from the commanded disturbance."""
    final_m = score["access"]["opening_m"]
    if not all(np.isfinite(m) and -.01 <= m <= missions.DOOR_TRAVEL+.01 for m in (start_m, final_m)):
        raise ValueError("Unexpected sliding-door travel")
    blocked = bool(start_m < missions.MIN_OPEN)
    opened = bool(final_m >= missions.MIN_OPEN)
    requested = action["skill"] == "finish_push"
    return dict(action, opening_at_decision_m=float(start_m), opening_at_access_end_m=final_m,
                blocked=blocked, correct=action["diagnosis"] == ("blocked" if blocked else "normal"),
                false_intervention=not blocked and requested, access_success=opened,
                recovered=blocked and requested and opened, spontaneous=blocked and not requested and opened,
                delivery_success=score["success"], valid_delivery=action["valid"] and score["success"],
                outcome=score["outcome"])


def summarize(rows):
    """Use all actual positives/negatives as denominators, including invalid replies."""
    def counts(items):
        blocked = [r for r in items if r["blocked"]]
        normal = len(items)-len(blocked)
        return dict(flights=len(items), valid=sum(r["valid"] for r in items), blocked=len(blocked), normal=normal,
                    detected=sum(r["diagnosis"] == "blocked" for r in blocked),
                    correct=sum(r["correct"] for r in items),
                    false_interventions=sum(r["false_intervention"] for r in items),
                    recovered=sum(r["recovered"] for r in blocked),
                    spontaneous=sum(r["spontaneous"] for r in blocked),
                    access_success=sum(r["access_success"] for r in items),
                    recovered_and_delivered=sum(r["recovered"] and r["delivery_success"] for r in blocked),
                    delivery_success=sum(r["delivery_success"] for r in items),
                    valid_delivery=sum(r["valid_delivery"] for r in items))
    result = {}
    for policy in sorted({r["policy"] for r in rows}):
        trials = [r for r in rows if r["policy"] == policy]
        result[policy] = dict(total=counts(trials), **{c:counts([r for r in trials if r["condition"] == c])
                                                      for c in ENDPOINTS})
    return result


def _replay(folder, cell, backend):
    record = _read(folder/"decision.json")
    action = _interpret(record["response"])
    if record != dict(response=record["response"], action=action):
        raise ValueError("Incorrect action or fallback")
    with backend.audit_context("geometry") as batch, installed(cell, replay_skill=action["skill"]):
        row = batch._replay(folder, "K3", cell["seed"], True)
    with np.load(folder/"states.npz", allow_pickle=False) as data, \
            np.load(folder/"door_view.npz", allow_pickle=False) as frame:
        check_l1._check_wrist_pose("door_view", side_trial.X650Model("tilt"), frame,
                                   np.r_[data["base"][HANDOFF], data["arm"][HANDOFF]])
        packet = observation(data["tcp"][SAMPLES], data["fingers"][SAMPLES], frame)
        if not _same_observation(packet, _read(folder/"public.json")):
            raise ValueError("Policy input differs from the measured observation")
        if cell["policy"] != "external" and decide(packet, cell["policy"]) != record["response"]:
            raise ValueError("Reference decision did not replay")
        door = data["SlidingDoor"][:, :3]
        if np.linalg.norm(np.diff(door, axis=0), axis=1).max() > .020:
            raise ValueError("Sliding door moved over 20 mm in one tick")
        start = door[HANDOFF, 1]-missions.DOOR_ORIGIN[1]
        # Matching by seed never implies bit-identical PhysX states.
        prefix_digest = sha256(b"".join(data[k][:HANDOFF+1].tobytes()
                               for k in ("base", "arm", "tcp", "fingers", "SlidingDoor"))).hexdigest()
    result = evaluate(start, row["score"], action)
    return dict(cell, **result, prefix_sha256=prefix_digest, public_sha256=digest(folder/"public.json"),
                video=row["video"])


def _manifest(seeds, solver, script):
    if (not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds)
            or not all(isinstance(h, str) and len(h) == 64 and set(h) <= set("0123456789abcdef")
                       for h in [solver] + ([] if script is None else [script]))):
        raise ValueError("Expected distinct non-negative seeds and frozen builds")
    policies = BUILTINS + (("external",) if script is not None else ())
    cells = [dict(seed=s, condition=c, policy=p) for s, c, p in itertools.product(seeds, ENDPOINTS, policies)]
    cells.sort(key=lambda cell:sha256(json.dumps(cell).encode()).digest())
    for i, cell in enumerate(cells):
        cell["folder"] = f"trial_{i:04d}"
    modules = (Path(__file__), Path(benchmark.__file__), Path(recover_protocol.__file__), Path(plan.__file__), Path(side_trial.__file__),
               Path(side_trial.side_score.__file__), Path(side_trial.side_policy.__file__), Path(missions.__file__),
               *(Path(__file__).with_name(name+".py") for name in ("shelf", "cloud_grasp", "cloud_strips",
               "cloud_execution", "grasp_safety", "scene_evidence", "rgbd", "flight", "check_side",
               "check_l1", "delivery", "wrist_geometry")))
    return dict(protocol=PROTOCOL, benchmark=benchmark.VERSIONS["geometry"], selector=benchmark.SELECTORS["geometry"], seeds=seeds, cells=cells, hz=HZ, handoff_tick=HANDOFF,
                slot_ticks=SLOT, min_open_m=missions.MIN_OPEN, endpoints_m=ENDPOINTS,
                solver=solver, script=script, sources={p.name:digest(p) for p in modules})


def _load(root):
    meta = _read(root/"manifest.json")
    if meta != _manifest(meta["seeds"], meta["solver"], meta["script"]):
        raise ValueError("Schedule, conditions or implementation changed")
    return meta


def _files(directory):
    if directory.is_symlink() or any(p.is_symlink() for p in directory.iterdir()):
        raise ValueError("Unexpected trial symlink")
    return {p.name:digest(p) for p in directory.iterdir() if p.is_file()}


def verify(root):
    meta = _load(root)
    backend, rows = benchmark, []
    expected = {c["folder"]+ext for c in meta["cells"] for ext in ("", ".log", ".json")}
    if {p.name for p in root.glob("trial_*")} != expected:
        raise ValueError("Missing or extra K3 flight")
    for cell in meta["cells"]:
        folder = root/cell["folder"]
        receipt = _read(folder.with_suffix(".json"))
        if receipt != dict(cell=cell, returncode=0, manifest=digest(root/"manifest.json"), files=_files(folder)):
            raise ValueError("Unsuccessful worker or altered evidence")
        rows.append(_replay(folder, cell, backend))
    groups = [[r for r in rows if r["condition"] == c and r["seed"] == s]
              for c in ENDPOINTS for s in meta["seeds"]]
    matches = sum(len({r["prefix_sha256"] for r in group}) == 1 for group in groups)
    packets = sum(len({r["public_sha256"] for r in group}) == 1 for group in groups)
    return dict(protocol=PROTOCOL, benchmark=meta["benchmark"], groups=len(groups),
                identical_recorded_prefixes=matches, identical_public_inputs=packets,
                summary=summarize(rows), flights=rows)


def _build(solver):
    from .side_handoff import _fingerprints
    return sha256(json.dumps(_fingerprints(solver)["solver"], sort_keys=True).encode()).hexdigest()


def _config(args):
    return _manifest(args.seed, _build(args.arc_solver), digest(args.policy) if args.policy else None)


def _worker(args):
    meta = _load(args.output)
    if _config(args) != meta:
        raise ValueError("Changed solver or policy")
    cell = meta["cells"][args.index]
    argv = ["--job", "K3", "--seed", str(cell["seed"]), "--output", str(args.output/cell["folder"]),
            "--kit-root", str(args.kit_root), "--arc-solver", str(args.arc_solver),
            "--arc-native", "--fast-control", "--selector", benchmark.SELECTORS["geometry"], "--video"]
    with installed(cell, script=args.policy):
        return benchmark._worker("geometry", argv)


def _run(args, options):
    meta = _config(args)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    _save(root/"manifest.json", meta)
    args.kit_root.mkdir(parents=True, exist_ok=True)
    with (args.kit_root/".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for index, cell in enumerate(meta["cells"]):
            folder = root/cell["folder"]
            print("Launching", cell, flush=True)
            cmd = [sys.executable, "-u", "-B", "-m", "ambench_harness.x650.recovery_challenge",
                   "_worker", str(index), *options]
            with folder.with_suffix(".log").open("x") as log:
                with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),)) as child:
                    code = child.wait()
            if code or _config(args) != meta:
                raise RuntimeError(f"Worker failed or implementation changed. See {folder}.log")
            _save(folder.with_suffix(".json"), dict(cell=cell, returncode=code,
                  manifest=digest(root/"manifest.json"), files=_files(folder)))
    result = verify(root)
    _save(root/"summary.json", result)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("run", "_worker"):
        launch = modes.add_parser(mode)
        if mode == "_worker":
            launch.add_argument("index", type=int)
        launch.add_argument("--seed", nargs="+", type=int, required=True)
        for arg in ("output", "kit-root", "arc-solver", "policy"):
            launch.add_argument("--"+arg, type=lambda value:Path(value).resolve(), required=arg != "policy")
    modes.add_parser("verify").add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "_worker":
        return _worker(args)
    if args.mode == "run":
        result = _run(args, argv[1:])
    else:
        result = verify(args.input)
        if result != _read(args.input/"summary.json"):
            raise ValueError("Stored recovery summary differs from replay")
    print(json.dumps(result["summary"], indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
