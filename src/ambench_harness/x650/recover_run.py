"""Independent K1 recovery experiment. Production L1 entry points are untouched."""
import argparse
from contextlib import ExitStack
import base64
import io
import itertools
import json
import os
from pathlib import Path
import secrets
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from . import check_l1, delivery, l1, observation, recover_protocol as protocol, rgbd, workcell
from .delivery import ARM, HZ
from .flight import DEFAULT_FORCE_LIMIT_N, DEFAULT_SLEW_REFERENCE, DT, FlightControl
from .l1 import OPEN, save_json
from .model import X650Model
from .mpc import LoadCompensation
from .viewpoint import plan_view
from ..unified.stages import digest


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _config(device, native, video):
    return dict(protocol=protocol.PROTOCOL, job="K1", platform="x650_tilt", engine="isaac_lab_physx",
                controller="arc_nmpc", solver_interface="native" if native else "python",
                observation_policy=observation.POLICY, method="geometry", device=device, video=video,
                retries=0, hz=HZ, compensation_limit_n=DEFAULT_FORCE_LIMIT_N,
                finger_slew_from="reference" if DEFAULT_SLEW_REFERENCE else "measurement",
                handoff_tick=protocol.HANDOFF, extra_ticks=protocol.EXTRA, short_m=protocol.SHORT_M)


def _frame(plant, model, case, state):
    return rgbd.snapshot(plant.sim, plant.scene, model, state, target=case["target"])


def _fly(plant, control, case, home, folder, condition, agent, video, *, experiment=None):
    """The physics clock advances only at control.step(), including re-observation."""
    model, report = control.model, plant.report
    initial = plant.stock_pose()
    target = case["target"]
    xyz = workcell.measured_center(report, target, initial)
    expected = Rotation.from_quat(np.roll(report["rotations"][target], -1))
    if (np.linalg.norm(xyz-report["objects"][target]) > .010 or
            (Rotation.from_quat(initial[3:]).inv()*expected).magnitude() > .04):
        raise RuntimeError("Invalid reset")
    if video:
        rgbd.aim_overview(plant.scene)
    for _ in range(HZ):
        control.step(plant.state(), home, 0., ARM, OPEN)
    settled = plant.stock_pose()
    save_json(folder/"settle.json", dict(initial=initial, settled=settled,
              displacement_m=np.linalg.norm(workcell.measured_center(report, target, settled) -
                                            report["objects"][target]),
              turn_rad=(Rotation.from_quat(settled[3:]).inv()*expected).magnitude()))
    frame = _frame(plant, model, case, plant.state())
    profile, grasp, failure = observation.evaluate(model, frame)
    view = None
    if failure:
        np.savez_compressed(folder/"wrist_initial.npz", **frame)
        if not observation.view_allowed(failure):
            return dict(excluded="no_grasp", detail=failure)
        try:
            view = plan_view(model, frame, home, ARM, failure, profile=profile)
        except ValueError as exc:
            if not str(exc).startswith("geometry_search_viewpoint_"):
                raise
            return dict(excluded="no_grasp", detail=str(exc))
    else:
        np.savez_compressed(folder/"wrist.npz", **frame)
    plan = delivery.trajectory(model, home, ARM, grasp, case["destination"], view=view)
    refs = protocol.path(plan, condition)
    states, flight, velocities, frames = [], [], [], []
    stopped = None
    with ExitStack() as streams:
        if video:
            from imageio_ffmpeg import write_frames
            writer = write_frames(str(folder/"overview.mp4"), size=(960, 720), fps=delivery.FPS,
                                  codec="libx264", macro_block_size=2, ffmpeg_log_level="error",
                                  output_params=["-threads", "1"])
            writer.send(None)
            streams.callback(writer.close)
        for k in range(protocol.LENGTH):
            state = plant.state()
            if view is not None and k == delivery.VIEW_TICK:
                current = _frame(plant, model, case, state)
                np.savez_compressed(folder/"wrist.npz", **current)
                save_json(folder/"viewpoint.json", dict(plan=view, failure=failure, tick=k))
                profile, grasp, failure = observation.evaluate(model, current, previous=frame)
                if failure is None:
                    failure = observation.alignment_error(model, view, grasp)
                if failure:
                    stopped = dict(excluded="no_grasp", detail=failure)
                    break
                plan = delivery.trajectory(model, home, ARM, grasp, case["destination"], view=view)
                refs = protocol.path(plan, condition)
            t = k/HZ
            states.append(np.r_[t, plant.stock_pose(), delivery.tcp_pose(model, state), state[5]])
            if video and k % (HZ//delivery.FPS) == 0:
                writer.send(np.ascontiguousarray(rgbd.overview_frame(plant.sim, plant.scene)))
                frames.append(k)
            if k == protocol.HANDOFF:
                a = np.asarray(states)
                save_json(folder/"grasp.json", grasp)
                first = protocol.classify(case, report, a, condition)
                save_json(folder/"first.json", first)
                if not first["verified"]:
                    stopped = dict(excluded="handoff_not_realized", first=first)
                    break
                fresh = _frame(plant, model, case, state)
                np.savez_compressed(folder/"wrist_handoff.npz",
                                    **{k: v for k, v in fresh.items() if k != "mask"})
                packet = protocol.observation(a, fresh, case["destination"])
                save_json(folder/"public.json", packet)
                start = perf_counter()
                # Exactly one policy call. No scene handles, masks, labels or stage verdicts.
                public = load(folder/"public.json")
                if experiment is None:
                    action = protocol.validate(protocol.decide(public, agent))
                else:
                    proposal, receipt = experiment.decide(public, agent)
                    action = protocol.validate(proposal)
                    save_json(folder/"decision.json", receipt)
                latency = perf_counter()-start
                save_json(folder/"action.json", action)
                refs = protocol.path(plan, condition, action["delta_xy_m"])
            _, phase, p, v, yaw, grip = refs
            velocities.append(v[k].copy())
            command = control.step(state, p[k], yaw[k], ARM, grip[k], v[k])
            flight.append(np.r_[t, phase[k], state[0], Rotation.from_matrix(state[1]).as_quat(),
                                state[4], state[6], p[k], yaw[k], grip[k], delivery.skid_height(state),
                                command.thrust, control.compensation.bias])
    a = np.asarray(states)
    trace = dict(states=a, flight=np.asarray(flight), velocities=np.asarray(velocities))
    if stopped:
        # At the stopping observation no command was issued. Preserve only the
        # measured part of a flight row, including the clock and planned phase.
        trace["boundary"] = np.r_[k/HZ, refs[1][k], state[0], Rotation.from_matrix(state[1]).as_quat(),
                                  state[4], state[6]]
    np.savez_compressed(folder/"trace.npz", **trace)
    if video:
        np.savetxt(folder/"video_ticks.csv", frames, fmt="%d", comments="", header="physics_tick")
    if stopped:
        return dict(stopped, ticks=len(flight), video_frames=len(frames))
    return dict(excluded=None, first=first, final=protocol.score(case, report, a, action),
                action=action, decision_wall_s=latency, video_frames=len(frames))


def run(args, *, experiment=None):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    config = _config(args.device, args.arc_native, args.video)
    isolated = getattr(args, "isolated", False)
    if isolated:
        config["execution"] = "fresh_kit_per_episode"
    agents = protocol.AGENTS
    if experiment is not None:
        config = experiment.configure(config)
        agents = experiment.agents
    schedule = [dict(seed=s, condition=c, agent=a) for s, c, a in itertools.product(
        args.seed, protocol.CONDITIONS, agents)]
    secrets.SystemRandom().shuffle(schedule)
    save_json(root/"schedule.json", dict(config=config, seeds=args.seed, episodes=schedule))
    cache = args.kit_root.resolve() if args.kit_root else root/"kit"
    cache.mkdir(parents=True, exist_ok=True)
    solver_dir = args.arc_solver.resolve()
    if isolated:
        from .recover_isolated import launch
        for i, item in enumerate(schedule):
            launch(root, cache, solver_dir, i, item["agent"], experiment)
        _summary(root, experiment)
    else:
        _physics(root, cache, solver_dir, config, schedule, experiment)


def _summary(root, experiment):
    summary = verify(root, experiment=experiment)
    save_json(root/"recovery_summary.json", summary)
    print(json.dumps(summary["metrics"], indent=2), flush=True)


def _physics(root, cache, solver_dir, config, schedule, experiment, *, index=None):
    from .arc_nmpc import open_solver
    model = X650Model("tilt")
    solver = open_solver(solver_dir, native=config["solver_interface"] == "native")
    device, video = config["device"], config["video"]
    from .kit_runtime import prepare
    prepare(cache)
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True, physics="physx", device=device,
                      visualizer=["none"], visualizer_explicit=True, multi_gpu=False).app
    plant = None
    try:
        from .isaac_import import convert
        from .isaac_plant import IsaacPlant
        usd = convert(model, root/("usd" if index is None else f"usd_{index:04d}"))
        for i in (range(len(schedule)) if index is None else (index,)):
            item = schedule[i]
            folder = root/f"item_{i:04d}"
            folder.mkdir()
            if index is not None:
                save_json(folder/"process.json", dict(pid=os.getpid(), parent_pid=os.getppid()))
            case = workcell.make_case(item["seed"], "K1")
            prepared = workcell.compose(case, folder)
            home = l1.start_position(model, case, prepared[1])
            case.update(platform="x650_tilt", arm_init_deg=np.rad2deg(ARM).tolist(),
                        reset_link="gripper_tcp_link", base_init_m=home.tolist(), finger_init_m=OPEN)
            save_json(folder/"case.json", case)
            if plant is None:
                def setup(cfg, sim_utils):
                    report = workcell.add_scene(cfg, sim_utils, case, folder, prepared=prepared)
                    rgbd.configure(cfg, overview=video)
                    return report
                plant = IsaacPlant(model, usd, DT, device, setup_scene=setup, start_pos=home,
                                   start_arm=ARM, start_grip=OPEN)
            else:
                plant.reset_table(home, prepared[1], case["target"])
            control = FlightControl(plant, model, LoadCompensation(DT, force_limit=DEFAULT_FORCE_LIMIT_N),
                                    slew_reference=DEFAULT_SLEW_REFERENCE, arc_solver=solver)
            print("K1 recovery", i+1, "/", len(schedule), flush=True)
            try:
                r = _fly(plant, control, case, home, folder, item["condition"], item["agent"], video,
                         experiment=experiment)
            finally:
                nmpc = control.controller.save(folder)
            files = {p.name: digest(p) for p in folder.iterdir()
                     if p.is_file() and p.suffix in (".json", ".npz", ".csv", ".mp4")}
            save_json(folder/"recovery.json", dict(r, item=item, config=config, nmpc=nmpc,
                      mass_kg=plant.stock_mass(), files=files))
            print("Recorded", folder.name, r["excluded"] or r["final"]["outcome"], flush=True)
        if index is None:
            _summary(root, experiment)
    finally:
        if plant is not None:
            plant.close()
        app.close(exit_code=1 if sys.exc_info()[0] is not None else 0)


def _verify_packet(packet, states, fresh, destination):
    """Compare pixels, not platform-dependent PNG compression."""
    from PIL import Image
    expected = protocol.observation(states, fresh, destination)
    given = dict(packet, wrist=dict(packet["wrist"]))
    for key in ("rgb_png", "depth_mm_png"):
        def decode(value):
            with Image.open(io.BytesIO(base64.b64decode(value, validate=True))) as im:
                if im.format != "PNG" or im.info:
                    raise ValueError("Unexpected handoff image metadata")
                return np.array(im)
        if not np.array_equal(decode(expected["wrist"].pop(key)), decode(given["wrist"].pop(key))):
            raise ValueError("Handoff image mismatch")
    if given != expected:
        raise ValueError("Non-sensor data or inconsistent history in policy observation")


def _retry_view(folder, model, initial, home, frame):
    profile, _, failure = observation.evaluate(model, initial)
    if not observation.view_allowed(failure):
        raise ValueError("Unjustified re-observation")
    view = plan_view(model, initial, home, ARM, failure, profile=profile)
    if initial["frame"] >= frame["frame"] or initial["depth"].shape != frame["depth"].shape:
        raise ValueError("Re-observation must use a fresh wrist frame")
    check_l1._timeline("initial K", initial["K"], frame["K"])
    check_l1._match("view", load(folder/"viewpoint.json"),
                    dict(plan=view, tick=delivery.VIEW_TICK, failure=failure))
    return view


def _check_video(folder, record, samples):
    # A failed handoff was observed and filmed before the final command was withheld.
    enabled = samples > 0 and record["config"]["video"]
    names = {"overview.mp4", "video_ticks.csv"}
    if names.intersection(record["files"]) != (names if enabled else set()):
        raise ValueError("Missing or unexpected recovery video or video clock")
    count = len(range(0, samples, HZ // delivery.FPS)) if enabled else 0
    check_l1._match("video_frames", record.get("video_frames", 0 if not samples else None), count)
    if enabled:
        check_l1._video(folder, samples)


def _motion(folder, model, record, settled, ticks):
    """Verify every executed step and (only on early stops) the uncommanded boundary."""
    handoff = record["excluded"] == "handoff_not_realized"
    samples = ticks + int(handoff)
    shapes = dict(states=(samples, 17), flight=(ticks, 29), velocities=(ticks, 3))
    if record["excluded"] is not None:
        shapes["boundary"] = (16,)
    if not (folder/"trace.npz").is_file():
        raise ValueError("Missing executed prefix trace.npz, cannot verify this archive")
    with np.load(folder/"trace.npz", allow_pickle=False) as data:
        if set(data.files) != set(shapes):
            raise ValueError(f"Incomplete or unexpected trace evidence, expected {sorted(shapes)}")
        trace = {k: data[k] for k in shapes}
    for key, shape in shapes.items():
        x = trace[key]
        if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError(f"Expected finite {key} of shape {shape}")
    a, b = trace["states"], trace["flight"]
    check_l1._timeline("settled stock", a[0, 1:8], settled)
    check_l1._timeline("states time", a[:, 0], np.arange(samples)/HZ, 1.e-9)
    for start in (4, 11):
        check_l1._timeline("state quaternion", np.linalg.norm(a[:, start:start+4], axis=1),
                           np.ones(samples), 1.e-4)
    measured = b[:, :16]
    if "boundary" in trace:
        boundary = trace["boundary"]
        check_l1._timeline("boundary time and phase", boundary[:2],
                           np.array([ticks/HZ, protocol.PHASE_INDEX[ticks]]), 1.e-9)
        if abs(np.linalg.norm(boundary[5:9])-1.) > 1.e-4:
            raise ValueError("Invalid boundary quaternion")
        if handoff:
            measured = np.vstack((measured, boundary))
    check_l1._check_tcp(model, a, measured)
    limit = record["config"]["compensation_limit_n"]
    if np.any(np.abs(b[:, -3:]) > np.array([limit, limit/2, limit/2])+1.e-8):
        raise ValueError("Inconsistent compensation limits")
    check_l1._nmpc(folder, "arc_nmpc", {"ticks": ticks, **record}, ticks)
    _check_video(folder, record, samples)
    return trace


def _references(trace, model, home, case, condition, grasp, view, delta=(0., 0.)):
    plan = delivery.trajectory(model, home, ARM, grasp, case["destination"], view=view)
    t, phase, p, v, yaw, grip = protocol.path(plan, condition, delta)
    b = trace["flight"]
    check_l1._timeline("references", np.c_[b[:, 0:2], b[:, 16:21]],
                       np.c_[t, phase, p, yaw, grip][:len(b)], 1.e-9)
    check_l1._timeline("velocities", trace["velocities"], v[:len(b)], 1.e-9)


def _check_rejection(folder, model, home, record, *, case=None, settled=None):
    """A filtered-out item must have actually been rejected by Geometry Search."""
    if (set(record["files"]) & {"public.json", "action.json", "grasp.json", "first.json",
                               "wrist_handoff.npz", "decision.json"}
            or set(record) & {"action", "first", "final"}):
        raise ValueError("No grasp with unexpected recovery evidence")
    initial = check_l1._wrist(folder/"wrist_initial.npz")
    if (folder/"wrist.npz").exists():
        frame = check_l1._wrist(folder/"wrist.npz")
        view = _retry_view(folder, model, initial, home, frame)
        _, grasp, reason = observation.evaluate(model, frame, previous=initial)
        if reason is None:
            reason = observation.alignment_error(model, view, grasp)
        trace = _motion(folder, model, record, settled, delivery.VIEW_TICK)
        check_l1._check_wrist_pose("initial", model, initial, trace["flight"][0, 2:12])
        check_l1._check_wrist_pose("wrist", model, frame, trace["boundary"][2:12])
        # Even if a proposal failed only at alignment, it never commanded the aircraft.
        _references(trace, model, home, case, record["item"]["condition"], None, view)
    else:
        profile, _, reason = observation.evaluate(model, initial)
        if observation.view_allowed(reason):
            try:
                plan_view(model, initial, home, ARM, reason, profile=profile)
            except ValueError as exc:
                if not str(exc).startswith("geometry_search_viewpoint_"):
                    raise
                reason = str(exc)
            else:
                raise ValueError("Missing approved view change")
        if {"trace.npz", "viewpoint.json"}.intersection(record["files"]):
            raise ValueError("Zero-step rejection with unexpected flight evidence")
        _check_video(folder, record, 0)
        check_l1._nmpc(folder, "arc_nmpc", {"ticks": 0, **record}, 0)
    if reason is None or reason != record["detail"]:
        raise ValueError("Cannot reproduce grasp refusal")


def _read_episode(folder, item, config, model, *, experiment=None):
    r = load(folder/"recovery.json")
    if r["config"] != config or r["item"] != item:
        raise ValueError("Schedule or controller mismatch")
    files = {p.name: digest(p) for p in folder.iterdir() if p.name != "recovery.json" and p.is_file()
             and p.suffix in (".json", ".npz", ".csv", ".mp4")}
    if files != r["files"]:
        raise ValueError(f"{folder.name}: archive checksum mismatch")
    if ("decision.json" in files) != (experiment is not None and r["excluded"] is None):
        raise ValueError("Unexpected or missing model decision")
    case = load(folder/"case.json")
    native = workcell.make_case(item["seed"], "K1")
    scene = load(folder/(native["scene"]+".json"))
    layer = folder/(native["scene"]+".usda")
    if layer.is_file() and digest(layer) != scene["layer_sha256"]:
        raise ValueError("Scene layer does not match its manifest")
    check_l1._match("scene", scene, dict(seed=item["seed"], receiver=native["receiver"],
                                        destination=native["destination"]))
    if r["nmpc"]["interface"] != config["solver_interface"]:
        raise ValueError("Unexpected controller")
    home = l1.start_position(model, native, scene)
    native.update(platform="x650_tilt", arm_init_deg=np.rad2deg(ARM).tolist(),
                  reset_link="gripper_tcp_link", base_init_m=home.tolist(), finger_init_m=OPEN)
    check_l1._match("case", case, native)
    settled = check_l1._settle(folder, case, scene, r)
    if r["excluded"] == "no_grasp":
        _check_rejection(folder, model, home, r, case=case, settled=settled)
        return r, None
    k = protocol.HANDOFF
    if r["excluded"] not in (None, "handoff_not_realized"):
        raise ValueError("Unknown recovery exclusion")
    trace = _motion(folder, model, r, settled, k if r["excluded"] else protocol.LENGTH)
    a, b = trace["states"], trace["flight"]
    initial = check_l1._wrist(folder/"wrist_initial.npz") if (folder/"wrist_initial.npz").exists() else None
    frame = check_l1._wrist(folder/"wrist.npz")
    if ("viewpoint.json" in files) != (initial is not None):
        raise ValueError("Missing or unexpected viewpoint evidence")
    view = None
    if initial is not None:
        view = _retry_view(folder, model, initial, home, frame)
        check_l1._check_wrist_pose("initial", model, initial, b[0, 2:12])
    check_l1._check_wrist_pose("wrist", model, frame, b[delivery.VIEW_TICK if view else 0, 2:12])
    _, grasp, failure = observation.evaluate(model, frame, previous=initial)
    if failure or (view and observation.alignment_error(model, view, grasp)):
        raise ValueError("Cannot reproduce the visual grasp")
    check_l1._match("grasp", load(folder/"grasp.json"), grasp)
    first = protocol.classify(case, scene, a[:k+1], item["condition"])
    check_l1._match("first", r["first"], first)
    check_l1._match("first.json", load(folder/"first.json"), first)
    if not first["verified"]:
        if (r["excluded"] != "handoff_not_realized" or set(r) & {"action", "final"}
                or set(files) & {"public.json", "action.json", "wrist_handoff.npz"}):
            raise ValueError("Invalid handoff was evaluated")
        _references(trace, model, home, case, item["condition"], grasp, view)
        return r, None
    if r["excluded"] is not None:
        raise ValueError("Missing execution")
    packet, action = load(folder/"public.json"), load(folder/"action.json")
    protocol.validate(action)
    check_l1._match("action", r["action"], action)
    with np.load(folder/"wrist_handoff.npz", allow_pickle=False) as data:
        fresh = {name: data[name] for name in data.files}
    if set(fresh) != {"depth", "rgb", "K", "camera_to_world", "frame"} or fresh["frame"].item() <= frame["frame"]:
        raise ValueError("Unexpected or stale handoff frame")
    check_l1._timeline("handoff K", fresh["K"], frame["K"])
    check_l1._check_wrist_pose("handoff", model, fresh, b[k, 2:12])
    _verify_packet(packet, a[:k+1], fresh, case["destination"])
    if experiment is None:
        expected_action = protocol.decide(packet, item["agent"])
    else:
        expected_action, r["decision"] = experiment.replay(packet, item["agent"], load(folder/"decision.json"))
    check_l1._match("decision", action, expected_action)
    _references(trace, model, home, case, item["condition"], grasp, view, action["delta_xy_m"])
    final = protocol.score(case, scene, a, action)
    check_l1._match("final", r["final"], final)
    return r, trace


def verify(root, *, experiment=None):
    root = Path(root)
    plan = load(root/"schedule.json")
    cfg, seeds, episodes = plan["config"], plan["seeds"], plan["episodes"]
    agents = protocol.AGENTS if experiment is None else experiment.agents
    expected = set(itertools.product(seeds, protocol.CONDITIONS, agents))
    config = _config(cfg["device"], cfg["solver_interface"] == "native", cfg["video"])
    isolated = cfg.get("execution") == "fresh_kit_per_episode"
    if isolated:
        config["execution"] = "fresh_kit_per_episode"
    if experiment is not None:
        config = experiment.configure(config)
    if (not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds)
            or len(episodes) != len(expected)
            or {(x["seed"], x["condition"], x["agent"]) for x in episodes} != expected
            or cfg != config):
        count = "four" if len(agents) == 2 else str(len(agents)*len(protocol.CONDITIONS))
        raise ValueError(f"Expected exactly {count} matched runs per K1 seed")
    if isolated:
        from .recover_isolated import check_processes
        check_processes(root, len(episodes))
    model = X650Model("tilt")
    groups = []
    for seed in seeds:
        cases = {c: {} for c in protocol.CONDITIONS}
        traces = {}
        conditions = set()
        for i, item in enumerate(episodes):
            if item["seed"] != seed:
                continue
            folder = root/f"item_{i:04d}"
            r, trace = _read_episode(folder, item, cfg, model, experiment=experiment)
            conditions.add((r["mass_kg"], r["files"]["case.json"],
                            r["files"][f"K1_native_{seed}.json"]))
            cases[item["condition"]][item["agent"]] = dict(r, directory=folder.name)
            if trace is not None:
                traces[item["condition"], item["agent"]] = trace
        checks = {}
        pairs = list(itertools.combinations(agents, 2))
        if len(traces) == len(agents)*len(protocol.CONDITIONS) and len(conditions) == 1:
            for c in protocol.CONDITIONS:
                for a, b in pairs:
                    name = c if len(pairs) == 1 else f"{c}/{a}/{b}"
                    checks[name] = protocol.compare(traces[c, a], traces[c, b], protocol.HANDOFF)
            for agent in agents:
                checks[agent] = protocol.compare(traces["nominal", agent], traces["short", agent], protocol.START)
        matched = (len(checks) == len(pairs)*len(protocol.CONDITIONS)+len(agents)
                   and all(v["passed"] for v in checks.values()))
        groups.append(dict(seed=seed, cases=cases, matched=matched, same_scene=len(conditions)==1, checks=checks))
    aggregate = protocol.aggregate if experiment is None else experiment.aggregate
    return dict(config=cfg, metrics=aggregate(groups), groups=groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", nargs="+", type=int, default=[201])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--kit-root", type=Path)
    parser.add_argument("--arc-solver", type=Path)
    parser.add_argument("--arc-native", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--isolated", action="store_true", help="Start a fresh Isaac process per episode")
    parser.add_argument("--verify", type=Path, help="Recheck existing recovery archive without Isaac")
    args = parser.parse_args(argv)
    if args.verify is not None:
        print(json.dumps(verify(args.verify), indent=2, allow_nan=False))
        return
    if not args.output or not args.arc_solver or min(args.seed) < 0 or len(args.seed) != len(set(args.seed)):
        parser.error("Supply --output NEW_DIR --arc-solver BUILD and unique nonnegative seeds")
    run(args)
