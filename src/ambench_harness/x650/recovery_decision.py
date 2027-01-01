"""Periodic K3 policy decisions during one uninterrupted X650 access and delivery."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from ..recovery import progress
from ..unified import missions
from ..unified.stages import digest
from . import benchmark, check_l1, recovery_challenge as io, side_plan as plan, side_trial
from .flight import HZ

PROTOCOL = "x650-k3-periodic-observed"
CONDITIONS = ("nominal", "interruption")
POLICIES = progress.POLICIES
EXTERNAL = ("external", "comparison")
SKILLS = ("continue", "observe", "replan", "stop")
START = 4 * HZ
PERIOD = HZ // 2
QUESTIONS = 26
GOAL = .48
# Discrete velocity levels. One change of level per tick, even when pausing.
RAMP = round(.75*HZ)
STEP = .065/HZ * .5*(1-np.cos(np.pi*np.arange(RAMP+1)/RAMP))
BRAKING = np.cumsum(STEP)


def _limit(seed):
    return random.Random(f"{PROTOCOL}:{seed}").randint(250, 330)/1000


def reach(case, previous):
    if case["job"] != "K3":
        raise ValueError("Expected a K3 work order")
    route = plan.Route(previous)
    route.move("access", "reach_handle", plan._handle(case["initial_open_m"]-.062))
    io._pad(route, START)
    return route.finish()


@dataclass(frozen=True)
class _Interval(plan.Schedule):
    # Each 0.5 s segment retains its two neighboring reference positions.
    before: np.ndarray
    after: np.ndarray

    @property
    def velocity(self):
        return np.gradient(np.vstack((self.before, self.tcp, self.after)), axis=0)[1:-1]*HZ


class Push:
    """Causal reference generator. Only this actuator and the offline judge know the fault."""
    def __init__(self, case, condition):
        if condition not in CONDITIONS:
            raise ValueError("Unknown condition")
        # A one-shot fault in the actuator truncates the active command.
        # Replanning always emits the same public goal, even on a healthy run.
        self.pending = _limit(case["seed"]) if condition == "interruption" else None
        self.target = GOAL
        self.position = case["initial_open_m"]-.062
        self.previous = plan._handle(self.position)
        self.level = 0
        self.tick = START
        self.onset = None
        self.replanned = None

    def _next(self, target):
        # Highest admissible next speed that still leaves space to decelerate.
        braking = int(np.searchsorted(BRAKING, target-self.position, side="right"))-1
        return max(0, self.level-1, min(self.level+1, braking))

    def advance(self, skill):
        if skill not in SKILLS:
            raise ValueError("Unknown push skill")
        # A new route requested before a disturbance cannot cancel a future disturbance.
        if skill == "replan":
            self.target = GOAL
            if self.onset is not None and self.replanned is None:
                self.replanned = self.tick  # For offline scoring only.
        count = HZ if skill == "stop" else PERIOD
        before = self.previous
        path = []
        for _ in range(count):
            path.append(plan._handle(self.position))
            if skill in ("observe", "stop"):
                self.level = max(self.level-1, 0)
            else:
                if self.pending is not None and self._next(self.pending) != self._next(self.target):
                    self.onset = self.tick
                    self.target, self.pending = self.pending, None
                self.level = self._next(self.target)
            self.position += STEP[self.level]
            self.tick += 1
        self.previous = path[-1]
        return _Interval(np.array(path), np.full(count, plan.OPEN), np.repeat("access", count),
                         np.repeat("push_"+skill, count), np.zeros(count), before, plan._handle(self.position))

    def withdraw(self, case, report):
        if self.level:
            raise ValueError("Finish braking before withdrawing")
        route = plan.Route(plan._handle(self.position))
        route.wait("access", "settle_push", .05)
        route.move("access", "clear_door", route.point-[.30, 0., 0.])
        route.move("access", "front_view", plan.station(case, report, 0), hold=1.)
        final = route.finish()
        if self.tick+len(final) > HZ*case["access_budget_s"]:
            raise ValueError("Over K3 access budget")
        return final


def _drive(case, report, condition, choose, execute):
    """One call per regular observation. No decision times depend on fault state."""
    motion = Push(case, condition)
    for _ in range(QUESTIONS):
        skill = choose(motion.tick)
        if skill == "stop":
            break
        execute(motion.advance(skill))
    execute(motion.advance("stop"))
    execute(motion.withdraw(case, report))
    return motion


def _grid(tick):
    return range(tick-HZ, tick+1, HZ//10)


def _previous(action):
    """Copy only the agent's past actions and corresponding measured tool positions."""
    pose = np.asarray(action["tcp_m"], dtype=float)
    if pose.shape != (3,) or not np.isfinite(pose).all():
        raise ValueError("Invalid past tool position")
    response = _action(dict(skill=action["skill"], diagnosis=action["diagnosis"]))
    if action["valid"] is not response["valid"]:
        raise ValueError("Invalid previous action")
    return dict(response, tcp_m=pose.tolist())


def observation(tcp, fingers, wrist, history):
    """The reference endpoint is a public expert command, independent of fault and actual door travel."""
    sensor = io.observation(tcp, fingers, wrist)
    if GOAL != io.GOAL_M:
        raise ValueError("Unmatched public command")
    delta = np.subtract(sensor["goal_tcp_m"], sensor["history"][-1]["tcp_xyz_xyzw"][:3])
    return dict(instruction=sensor["instruction"], next_skill="push", skills=list(SKILLS),
                command_delta_m=delta.tolist(), period_s=PERIOD/HZ,
                budget_s=(QUESTIONS-len(history))*PERIOD/HZ,
                history=sensor["history"], previous=[_previous(a) for a in history], wrist=sensor["wrist"])


decide = progress.decide


def _action(response):
    valid = (isinstance(response, dict) and set(response) == {"skill", "diagnosis"}
             and response["diagnosis"] in ("normal", "deviation", "uncertain") and response["skill"] in SKILLS)
    if not valid:
        return dict(valid=False, skill="continue", diagnosis="invalid")
    return dict(valid=True, **response)


def _query(rec, tick, cell, script, history):
    if tick != len(rec.rows["t"]) or tick != START + len(history)*PERIOD:
        raise ValueError("Unexpected control tick")
    state = rec.plant.state()
    camera = side_trial.rgbd.snapshot(rec.plant.sim, rec.plant.scene, rec.control.model, state, target=None)
    view = {k: camera[k] for k in ("rgb", "depth", "K", "camera_to_world")}
    rows = _grid(tick)[:-1]
    tcp = [rec.rows["tcp"][i] for i in rows] + [side_trial.tcp_pose(rec.control.model, state)]
    fingers = [rec.rows["fingers"][i] for i in rows] + [state[5]]
    packet = observation(tcp, fingers, view, history)
    response = (io._external(script, packet) if cell["policy"] in EXTERNAL
                else decide(packet, cell["policy"]))
    action = _action(response)
    number = len(history)
    np.savez_compressed(rec.out/f"view_{number:02d}.npz", **view)
    io._save(rec.out/f"input_{number:02d}.json", packet)
    io._save(rec.out/f"answer_{number:02d}.json", dict(tick=tick, response=response, action=action))
    history.append(dict(action, tcp_m=tcp[-1][:3].tolist()))
    return action["skill"]


@contextmanager
def installed(cell, *, script=None, decisions=None):
    """Install the live controller or regenerate its commands for this experiment."""
    step = side_trial.Recorder.step
    evidence = {}

    def access(case, report, index, previous):
        if index or evidence:
            raise ValueError("Expected a single K3 access")
        first = reach(case, previous)
        if decisions is None:
            return first
        parts = [first]
        it = iter(decisions)

        def choose(tick):
            answer = next(it, None)
            if answer is None or answer["tick"] != tick:
                raise ValueError("Missing or mistimed question")
            return answer["action"]["skill"]

        evidence["motion"] = _drive(case, report, cell["condition"], choose, parts.append)
        if next(it, None) is not None:
            raise ValueError("Unexpected policy response after withdrawal")
        return plan.Schedule(*(np.concatenate([getattr(p, k) for p in parts])
                               for k in ("tcp", "grip", "phases", "segments", "heading")))

    def split(rec, index, route):
        first = not rec.rows["t"]
        step(rec, index, route)
        if first:
            history = []
            evidence["motion"] = _drive(rec.case, rec.plant.report, cell["condition"],
                                        lambda t:_query(rec, t, cell, script, history),
                                        lambda part:step(rec, index, part))

    with patch.object(plan, "VERSION", plan.VERSION+"+"+PROTOCOL), patch.object(plan, "access", access), \
            patch.object(side_trial.Recorder, "step", split if decisions is None else step):
        yield evidence


def evaluate(answers, travel, motion, score):
    """Judge requested interruption, observed blockage, decisions and final physics independently."""
    onset = motion.onset
    if (not answers or not np.isfinite(travel).all() or min(travel) < -.01
            or max(travel) > missions.DOOR_TRAVEL+.01):
        raise ValueError("Missing decisions or invalid door travel")
    opened = score["access"]["opening_m"] >= missions.MIN_OPEN
    detected = corrected = blocked = stalled = false_alarm = unnecessary = False
    first_detection = None
    valid = True
    for item in answers:
        t, action = item["tick"], item["action"]
        valid &= action["valid"]
        # The impulse first affects the transition from onset to onset+1.
        exposed = onset is not None and t > onset and (motion.replanned is None or t <= motion.replanned)
        problem = exposed and travel[t] < missions.MIN_OPEN
        if problem:
            blocked = True
            stalled |= bool(np.ptp(travel[t-PERIOD:t+1]) <= .005)
        if action["diagnosis"] == "deviation":
            if problem:
                detected = True
                if first_detection is None:
                    first_detection = t
            else:
                false_alarm = True
        if action["skill"] == "replan":
            if problem:
                corrected = True
            else:
                unnecessary = True
    recovered = corrected and opened
    clean = valid and not false_alarm and not unnecessary
    diagnosed_recovery = bool(detected and recovered and clean)
    return dict(questions=len(answers), valid=valid, onset_tick=onset, blocked=blocked, stalled=stalled,
                first_detection_tick=first_detection, detected=detected, false_alarm=false_alarm,
                detection_delay_s=None if first_detection is None else (first_detection-onset)/HZ,
                unnecessary_replan=unnecessary, correction_requested=corrected,
                observations=sum(a["action"]["skill"] == "observe" for a in answers),
                stopped=answers[-1]["action"]["skill"] == "stop",
                access_success=bool(opened), opening_m=score["access"]["opening_m"], recovered=bool(recovered),
                spontaneous=bool(blocked and opened and not corrected),
                detected_and_recovered=diagnosed_recovery,
                detected_recovered_delivered=diagnosed_recovery and score["success"],
                valid_delivery=valid and score["success"], delivery_success=score["success"], outcome=score["outcome"])


def summarize(rows):
    def stats(group):
        keys = ("questions", "valid", "blocked", "stalled", "detected", "false_alarm", "unnecessary_replan",
                "correction_requested", "observations", "stopped", "access_success", "recovered",
                "spontaneous", "detected_and_recovered", "detected_recovered_delivered",
                "valid_delivery", "delivery_success")
        return dict(flights=len(group), triggered=sum(r["onset_tick"] is not None for r in group),
                    **{k:sum(r[k] for r in group) for k in keys})
    return {policy:{condition:stats([r for r in rows if r["policy"] == policy and r["condition"] == condition])
                    for condition in CONDITIONS} for policy in sorted({r["policy"] for r in rows})}


def _answers(folder, data, policy):
    names = sorted(folder.glob("answer_*.json"))
    if not 1 <= len(names) <= QUESTIONS:
        raise ValueError("Incorrect observation count")
    for pattern in ("view_{:02d}.npz", "input_{:02d}.json", "answer_{:02d}.json"):
        if {p.name for p in folder.glob(pattern.replace("{:02d}", "*"))} != {
                pattern.format(i) for i in range(len(names))}:
            raise ValueError("Missing or extra observation records")
    model = side_trial.X650Model("tilt")
    history, results = [], []
    for i, name in enumerate(names):
        tick = START+i*PERIOD
        if tick >= len(data["tcp"]):
            raise ValueError("Observation past end of trial")
        answer = io._read(name)
        action = _action(answer["response"])
        if answer != dict(tick=tick, response=answer["response"], action=action):
            raise ValueError("Invalid response, action or clock")
        with np.load(folder/f"view_{i:02d}.npz", allow_pickle=False) as frame:
            check_l1._check_wrist_pose(name.name, model, frame, np.r_[data["base"][tick], data["arm"][tick]])
            packet = observation(data["tcp"][_grid(tick)], data["fingers"][_grid(tick)], frame, history)
        if not io._same_observation(packet, io._read(folder/f"input_{i:02d}.json")):
            raise ValueError("Policy input is inconsistent with the sensor stream")
        if policy not in EXTERNAL and answer["response"] != decide(packet, policy):
            raise ValueError("Reference policy changed")
        history.append(dict(action, tcp_m=data["tcp"][tick, :3].tolist()))
        results.append(answer)
    return results


def _replay(folder, cell, backend):
    with np.load(folder/"states.npz", allow_pickle=False) as raw:
        data = {k:raw[k] for k in ("base", "arm", "tcp", "fingers", "SlidingDoor")}
    answers = _answers(folder, data, cell["policy"])
    with backend.audit_context("geometry") as batch, installed(cell, decisions=answers) as evidence:
        row = batch._replay(folder, "K3", cell["seed"], True)
    door = data["SlidingDoor"][:, :3]
    if np.linalg.norm(np.diff(door, axis=0), axis=1).max() > .020:
        raise ValueError("Unexpected door discontinuity")
    result = evaluate(answers, door[:, 1]-missions.DOOR_ORIGIN[1], evidence["motion"], row["score"])
    return dict(cell, **result, initial_input=digest(folder/"input_00.json"), video=row["video"])


def _manifest(seeds, solver, script, comparison=None):
    sources = io._manifest(seeds, solver, script)["sources"]
    for p in (Path(__file__), Path(progress.__file__)):
        sources[p.name] = digest(p)
    if comparison is not None and (not script or comparison == script or not isinstance(comparison,str)
                                   or len(comparison) != 64 or not set(comparison) <= set("0123456789abcdef")):
        raise ValueError("A second policy requires two distinct external adapters")
    policies = POLICIES + (EXTERNAL if comparison else EXTERNAL[:1] if script else ())
    cells = [dict(seed=s, condition=c, policy=p) for s, c, p in itertools.product(seeds, CONDITIONS, policies)]
    cells.sort(key=lambda cell:sha256(json.dumps(cell).encode()).digest())
    for index, cell in enumerate(cells):
        cell["folder"] = f"trial_{index:04d}"
    return dict(protocol=PROTOCOL, benchmark=benchmark.VERSIONS["geometry"], selector=benchmark.SELECTORS["geometry"], seeds=seeds, cells=cells, hz=HZ,
                **({"comparison":comparison} if comparison else {}),
                min_open_m=missions.MIN_OPEN, first_tick=START, interval_ticks=PERIOD,
                max_questions=QUESTIONS, solver=solver, script=script, sources=sources)


def _config(args):
    other = getattr(args, "comparison_policy", None)
    return _manifest(args.seed, io._build(args.arc_solver), digest(args.policy) if args.policy else None,
                     digest(other) if other else None)


def verify(root):
    meta = io._read(root/"manifest.json")
    if meta != _manifest(meta["seeds"], meta["solver"], meta["script"], meta.get("comparison")):
        raise ValueError("Schedule, conditions or implementation changed")
    backend = benchmark
    expected = {c["folder"]+ext for c in meta["cells"] for ext in ("", ".log", ".json")}
    if {p.name for p in root.glob("trial_*")} != expected:
        raise ValueError("Missing or extra K3 flight")
    rows = []
    for cell in meta["cells"]:
        folder = root/cell["folder"]
        receipt = io._read(folder.with_suffix(".json"))
        if receipt != dict(cell=cell, returncode=0, manifest=digest(root/"manifest.json"), files=io._files(folder)):
            raise ValueError("Unsuccessful worker or altered evidence")
        rows.append(_replay(folder, cell, backend))
    groups = [[r for r in rows if (r["seed"], r["condition"]) == key]
              for key in itertools.product(meta["seeds"], CONDITIONS)]
    return dict(protocol=PROTOCOL, benchmark=meta["benchmark"], summary=summarize(rows), flights=rows,
                groups=len(groups), identical_initial_inputs=sum(
                    len({r["initial_input"] for r in group}) == 1 for group in groups))


def _worker(args):
    meta = io._read(args.output/"manifest.json")
    if _config(args) != meta:
        raise ValueError("Changed solver, policy or schedule")
    cell = meta["cells"][args.index]
    argv = ["--job", "K3", "--seed", str(cell["seed"]), "--output", str(args.output/cell["folder"]),
            "--kit-root", str(args.kit_root), "--arc-solver", str(args.arc_solver),
            "--arc-native", "--fast-control", "--selector", benchmark.SELECTORS["geometry"], "--video"]
    adapter = args.comparison_policy if cell["policy"] == "comparison" else args.policy
    with installed(cell, script=adapter):
        return benchmark._worker("geometry", argv)


def _run(args, options):
    meta = _config(args)
    root = args.output
    args.kit_root.mkdir(parents=True, exist_ok=True)
    with (args.kit_root/".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=False)
        io._save(root/"manifest.json", meta)
        for index, cell in enumerate(meta["cells"]):
            folder = root/cell["folder"]
            print("Launching", cell, flush=True)
            cmd = [sys.executable, "-u", "-B", "-m", "ambench_harness.x650.recovery_decision",
                   "_worker", str(index), *options]
            with folder.with_suffix(".log").open("x") as log:
                with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),)) as child:
                    code = child.wait()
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
        launch = modes.add_parser(mode)
        if mode == "_worker":
            launch.add_argument("index", type=int)
        launch.add_argument("--seed", nargs="+", type=int, required=True)
        launch.add_argument("--comparison-policy", type=lambda value:Path(value).resolve(),
                            help="Optional second adapter with the same public measurements and budget")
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
