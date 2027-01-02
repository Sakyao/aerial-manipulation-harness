"""Continuous sensor-only tabletop trials and post-flight replay, separate from the expert suite."""
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import json
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .physics_device import DEFAULT as DEFAULT_PHYSICS_DEVICE
from ..unified import missions
from . import check_l1, delivery, l1, rgbd, tabletop_choice, workcell
from . import tabletop_policy as skills, tabletop_wire as wire
from .flight import DT, HZ, make_control
from .model import X650Model
from .mpc import LoadCompensation

PROTOCOL = "x650-tabletop-rgbd"
JOBS = ("K1", "A1")
CONDITIONS = ("nominal", "interrupted")
# Common initial vehicle position in the two environments. The policy and
# controller get no precomputed observation waypoint or destination.
INITIAL = (-.70, 0., 2.735)
PHASES = ("pick", "carry", "lower", "open", "retreat")
REFERENCE = "native_arc_odometry_rgbd"
INTERRUPT_FRACTION = .48


def _station(*_):
    return np.array(INITIAL)


def _sensor(cfg, *, overview):
    rgbd.configure(cfg, overview=overview, instance=False)


def apply_disturbance(start, goal, condition):
    """Change only the command delivered to the controller. Never write plant state."""
    if condition not in CONDITIONS:
        raise ValueError("Unknown condition")
    if condition == "nominal":
        return np.asarray(goal)
    return np.asarray(start) + INTERRUPT_FRACTION*np.subtract(goal, start)


def _protocol(item, sensor, state, act, invoke, reply, *, selector=None, model=None):
    """Harness. Blind decisions are made via invoke. This layer enforces a command budget."""
    mode, response, condition = item
    if mode == "dynamic":
        if selector is None:
            raise ValueError("Missing dynamic policy")
        mode = "vlm"
    if mode not in skills.MODES or response not in skills.RESPONSES or condition not in CONDITIONS:
        raise ValueError("Unknown experimental cell")
    events, tick = [], 0
    start = np.asarray(state(), dtype=float)
    packet = sensor("survey", tick)
    if selector is not None:
        choice = selector(packet)
        if choice["skill"] == "stop":
            stop = dict(skill="stop", reason=choice["reason"])
            return [dict(tick=tick, action=stop, selection=choice)], None, None
        if choice["skill"] != "overhead_transfer":
            raise ValueError("Sensor adapter does not match measured posture")
        if "tools" in choice:
            from . import view_tools
            initial, path = view_tools.survey(selector.model, selector.router, packet, arm=skills.ARM, base=start)
            choice["initial_view"] = initial
            if initial["skill"] == "stop":
                choice.update(skill="stop", reason=initial["reason"])
                return [dict(tick=tick, action=initial, selection=choice)], None, None
            if path is not None:
                act(path, np.full(len(path), -1, dtype=int))
                events.append(dict(tick=0, action=initial, stop_tick=len(path)))
                tick += len(path)
                packet = sensor("search", tick)
                start = np.asarray(state(), float)
            selector.locate(packet, choice)
            if choice["skill"] == "stop":
                events.append(dict(tick=tick, action=dict(skill="stop", reason=choice["reason"])))
                events[0]["selection"] = choice
                return events, None, None
            invoke = partial(selector.router.invoke, invoke)
    resolution = choice.get("resolution") if selector is not None else None
    if resolution is not None and mode != "vlm":
        raise ValueError("Unexpected role-based decision")
    raw = resolution["resolved"] if resolution is not None else reply(packet["rgb"]) if mode == "vlm" else None
    instruction = dict(kind="survey", mode=mode, reply=raw)
    action, data = invoke(instruction, dict(packet, base=start))
    events.append(dict(tick=tick, action=action))
    if selector is not None:
        events[0]["selection"] = choice
    if action["skill"] == "stop":
        return events, None, None
    if action["skill"] != "approach":
        raise ValueError("Expected approach or abstention")
    goal, loc = action["goal"], action["localization"]
    motion = data["commands"]
    if condition != "nominal":
        if selector is not None:
            # Interrupt the selected route itself without substituting another planner.
            cut = max(1, int(len(motion)*INTERRUPT_FRACTION))
            hold = np.repeat(motion[cut-1:cut], HZ, axis=0)
            hold[:,3:6] = 0.
            motion = np.concatenate((motion[:cut], hold))
        else:
            motion = skills.navigate(start, apply_disturbance(start, goal, condition))
    for issued in range(1, skills.MAX_COMMANDS+1):
        if tick+len(motion) > HZ*skills.MAX_NAVIGATION_S:
            if selector is None:
                raise ValueError("Motion exceeds shared navigation budget")
            events[-1].update(veto="navigation_budget")
            return events, None, None
        if model is not None:
            try:
                events[-1]["path_check"] = skills.check_approach(model, packet, state(), motion)
            except (skills.Abstain, skills.grasp_safety.Refusal) as exc:
                events[-1].update(veto=str(exc))
                return events, None, None
        act(motion, np.full(len(motion), -1, dtype=int))
        tick += len(motion)
        query = dict(kind="feedback", goal=goal, issued=issued, response=response,
                     remaining=skills.MAX_NAVIGATION_S-tick/HZ)
        action, data = invoke(query, dict(base=state()))
        events.append(dict(tick=tick, action=action))
        if action["skill"] == "stop":
            return events, None, None
        if action["skill"] == "inspect":
            break
        if action["skill"] != "replan" or response == "single":
            raise ValueError("No unrequested second approach")
        motion = data["commands"]
    else:
        raise ValueError("Decision exceeded action budget")
    packet = sensor("close", tick)
    action, data = invoke(dict(kind="acquire", localization=loc), dict(packet, base=state()))
    events.append(dict(tick=tick, action=action))
    if action["skill"] == "stop":
        return events, None, None
    if action["skill"] != "pick_place":
        raise ValueError("Expected measured transfer")
    act(data["commands"], data["phase"])
    return events, tick, data["mask"]


def _score(case, report, rows, events, transfer_at):
    if transfer_at is None:
        return delivery.no_grasp(events[-1].get("veto") or events[-1]["action"]["reason"])
    trace = rows["measured"][transfer_at:].copy()
    trace[:, 0] = np.arange(len(trace))/HZ
    names = [PHASES[i] for i in rows["phase"][transfer_at:]]
    return workcell.score(case, report, trace, names, expected_ticks=delivery.TICKS)


def _log_frame(out, streams):
    from imageio_ffmpeg import write_frames
    writer = write_frames(str(out/"overview.mp4"), size=(960, 720), fps=delivery.FPS,
                          codec="libx264", macro_block_size=2, output_params=["-threads", "1"])
    writer.send(None)
    streams.callback(writer.close)
    return writer


def _run(plant, model, case, home, out, video, *, cell, ground, arc_solver, fast_control, select_skill=None, **unused):
    if not fast_control or not np.allclose(home, INITIAL):
        raise ValueError("Trial requires fixed reset and native ARC")
    control = make_control(plant, model, LoadCompensation(DT, force_limit=6.),
                           slew_reference=True, arc_solver=arc_solver, fast_control=True)
    rows = {k:[] for k in ("measured", "vehicle", "reference", "phase", "thrust")}
    frames, answers, calls = [], [], []
    articles = [] if case.get('experiment') == tabletop_choice.PROTOCOL else None

    def sensor(name, tick):
        state = plant.state()
        frame = rgbd.snapshot(plant.sim, plant.scene, model, state, target=None)
        if set(frame) != skills.FIELDS | {"frame"}:
            raise ValueError("Private sensor channel found")
        frame.pop("frame")
        # Use on-board FK, not an object pose or the renderer camera pose.
        frame["camera_to_world"] = rgbd.wrist_pose(model, state)
        clean = skills.public_frame(frame)
        np.savez_compressed(out/(name+".npz"), **clean)
        return clean

    def decide(header, data):
        started = time.monotonic()
        result = wire.request(header, data)
        calls.append(time.monotonic()-started)
        return result

    def ask(rgb):
        answer = ground(rgb, case["instruction"])
        answers.append(answer)
        l1.save_json(out/"grounding.json", answer)
        return answer["raw"]

    with ExitStack() as streams:
        if video:
            rgbd.aim_overview(plant.scene)

        def act(commands, labels):
            nonlocal writer
            if (commands.shape != (len(labels), 8) or not np.isfinite(commands).all()
                    or np.any(commands[:, 7] < -1e-10) or np.any(commands[:, 7] > skills.OPEN+1e-10)):
                raise ValueError("Invalid execution reference")
            for step, phase in zip(commands, labels):
                k = len(rows["phase"])
                state = plant.state()
                # Private telemetry is written for the judge. Nothing reads it before the policy ends.
                if articles is not None:
                    articles.append(tabletop_choice.record(plant))
                rows["measured"].append(np.r_[k/HZ, plant.stock_pose(), delivery.tcp_pose(model, state), state[5]])
                rows["vehicle"].append(np.r_[state[0], Rotation.from_matrix(state[1]).as_quat(), state[4],
                                              state[6], state[2], state[3]])
                rows["reference"].append(step)
                rows["phase"].append(phase)
                if video and k % (HZ//delivery.FPS) == 0:
                    image = rgbd.overview_frame(plant.sim, plant.scene)
                    if writer is None:
                        writer = _log_frame(out, streams)
                    writer.send(np.ascontiguousarray(image))
                    frames.append(k)
                cmd = control.step(state, step[:3], step[6], skills.ARM, step[7], step[3:6])
                rows["thrust"].append(cmd.thrust)

        writer = None
        try:
            for _ in range(HZ):
                control.step(plant.state(), home, 0., skills.ARM, skills.OPEN)
            initial = plant.state()
            start = np.r_[initial[0], Rotation.from_matrix(initial[1]).as_quat(), initial[4]]
            events, transfer_at, mask = _protocol(cell, sensor, lambda: np.array(plant.state()[0], copy=True),
                                                  act, decide, ask, selector=select_skill, model=model)
            if articles is not None:
                articles.append(tabletop_choice.record(plant))
            final = plant.state()
            final_state = np.r_[final[0], Rotation.from_matrix(final[1]).as_quat(), final[4]]
        finally:
            info = control.controller.save(out)
    if frames:
        np.savetxt(out/"video_ticks.csv", frames, fmt="%d", header="physics_tick", comments="")
    if mask is not None:
        np.save(out/"predicted_region.npy", mask)
    arrays = {k:np.array(v) for k,v in rows.items()}
    np.savez_compressed(out/"flight.npz", **arrays, start=start, final=final_state)
    l1.save_json(out/"events.json", events)
    # General judge sees the whole task only after every physical action.
    score = _score(case, plant.report, arrays, events, transfer_at)
    protocol = PROTOCOL
    if articles is not None:
        np.save(out/"articles.npy", np.stack(articles))
        score = tabletop_choice.audit(case, plant.report, events, arrays["measured"], np.stack(articles), score)
        protocol = tabletop_choice.PROTOCOL
    ticks = len(rows["phase"])
    return dict(score, protocol=protocol, cell=cell, controller=REFERENCE, hz=HZ,
                engine="isaac_lab_physx", job=case["job"], seed=case["seed"], ticks=ticks,
                transfer_at=transfer_at, navigation_s=(ticks if transfer_at is None else transfer_at)/HZ,
                seconds=ticks/HZ, video_frames=len(frames), nmpc=info, policy_seconds=calls,
                observations=1+int((out/"close.npz").exists())+int((out/"search.npz").exists()), model_calls=len(answers)+int(select_skill is not None)
                +len(events[0].get("selection", {}).get("resolution", {}).get("calls", []))
                +len(events[0].get("selection", {}).get("tools", [])),
                replans=sum(e["action"]["skill"] == "replan" for e in events),
                manipulation_attempts=int(transfer_at is not None))


def run(job, seed, out, cell, kit, solver, ground, video, *, paired_language=False, select_skill=None, device=DEFAULT_PHYSICS_DEVICE):
    if job not in JOBS or type(seed) is not int or seed < 0:
        raise ValueError("Unsupported tabletop scene")
    if select_skill is not None and (paired_language or cell[0] not in ("vlm", "dynamic")):
        raise ValueError("Visual selection requires a single public order")
    args = ["--job", job, "--seed", str(seed), "--output", str(out), "--arc-native", "--fast-control",
            "--arc-solver", str(solver), "--kit-root", str(kit), "--device", device, "--no-active-view"]
    if video:
        args.append("--video")
    setup = dict(case_factory=tabletop_choice.make_case, scene_adder=tabletop_choice.add_scene) if paired_language else {}
    with missions.mesh_receiver():
        return l1.main(args, station=_station, sensor_setup=_sensor, **setup,
                       trial=partial(_run, cell=cell, ground=ground, select_skill=select_skill))


def _read(folder, name):
    return json.loads((folder/name).read_text())


def verify(folder, cell, job, seed, *, video, paired_language=False, select_skill=None, require_rgb_hash=False):
    """Replay measurements and commands, then apply the external judge to the untouched trace."""
    folder = Path(folder)
    result, case = _read(folder, "result.json"), _read(folder, "case.json")
    report = _read(folder, case["scene"]+".json")
    check_l1._match("reset", case, dict(job=job, seed=seed, base_init_m=INITIAL))
    with np.load(folder/"flight.npz", allow_pickle=False) as trace:
        data = dict(trace)
    model = X650Model("tilt")
    n = len(data["phase"])
    if any(len(data[k]) != n or not np.isfinite(data[k]).all() for k in
           ("measured", "vehicle", "reference", "phase", "thrust")):
        raise ValueError("Inconsistent flight arrays")
    if n:
        np.testing.assert_allclose(data["measured"][:, 0], np.arange(n)/HZ, atol=1e-10)
        np.testing.assert_allclose(data["start"], data["vehicle"][0, :10], atol=1e-6)
        if (not np.isfinite(data["thrust"]).all() or np.any(data["thrust"] < -1e-5)
                or np.max(np.linalg.norm(np.diff(data["vehicle"][:, :3], axis=0), axis=1), initial=0) > .03):
            raise ValueError("Nonphysical control or discontinuous odometry")
    ticks = 0

    def state():
        return data["vehicle"][ticks, :10] if ticks < n else data["final"]

    def camera(name, tick):
        if ticks != tick:
            raise ValueError("Wrong sensor tick")
        with np.load(folder/(name+".npz"), allow_pickle=False) as archive:
            frame = skills.public_frame(dict(archive))
        check_l1._check_wrist_pose(name, model, frame, state())
        np.testing.assert_allclose(frame["K"], rgbd.wrist_intrinsics(), atol=.01)
        return frame

    def replay(commands, phase):
        nonlocal ticks
        stop = ticks+len(phase)
        np.testing.assert_array_equal(data["phase"][ticks:stop], phase)
        np.testing.assert_allclose(data["reference"][ticks:stop], commands, atol=2e-6, rtol=0)
        ticks = stop

    def answer(rgb):
        record = _read(folder, "grounding.json")
        if record["prompt"] != skills.ground_prompt(case["instruction"]) or record["decoding"] != "greedy":
            raise ValueError("Different grounding prompt")
        if rgb is not None and (select_skill is not None or require_rgb_hash):
            from hashlib import sha256
            if record.get("rgb_sha256") != sha256(rgb.tobytes()).hexdigest():
                raise ValueError("Wrong model input pixels")
        return record["raw"]

    with missions.mesh_receiver():
        events, start, mask = _protocol(cell, camera, lambda: state()[:3], replay,
                                        partial(wire.evaluate, model), answer, selector=select_skill, model=model)
        verdict = _score(case, report, data, events, start)
    protocol = PROTOCOL
    if paired_language:
        tabletop_choice.verify_case(folder, case, report)
        poses = np.load(folder/"articles.npy", allow_pickle=False)
        verdict = tabletop_choice.audit(case, report, events, data["measured"], poses, verdict)
        protocol = tabletop_choice.PROTOCOL
    elif "experiment" in case or (folder/"articles.npy").exists() or len(report["objects"]) != 1:
        raise ValueError("Unexpected change to the single-article protocol")
    selection = events[0].get("selection", {})
    split_calls = selection.get("resolution", {}).get("calls", [])
    asked = cell[0] in ("vlm", "dynamic") and selection.get("skill") != "stop" and not split_calls
    if ticks != n or asked != (folder/"grounding.json").is_file():
        raise ValueError("Unaccounted actions or inference")
    if (mask is not None) != (folder/"predicted_region.npy").exists():
        raise ValueError("Mismatched region presence")
    if mask is not None:
        np.testing.assert_array_equal(mask, np.load(folder/"predicted_region.npy", allow_pickle=False))
    check_l1._match("events", _read(folder, "events.json"), json.loads(wire._json(events)))
    count = len(range(0, n, HZ//delivery.FPS)) if video else 0
    expected = dict(verdict, protocol=protocol, cell=list(cell), controller=REFERENCE, hz=HZ,
                    engine="isaac_lab_physx", job=job, seed=seed, ticks=n,
                    seconds=n/HZ, transfer_at=start, navigation_s=(n if start is None else start)/HZ,
                    video_frames=count, model_calls=int(asked)+int(select_skill is not None)+len(split_calls)
                    +len(selection.get("tools", [])),
                    observations=1+sum(e["action"]["skill"] in ("inspect","change_view") for e in events),
                    replans=sum(e["action"]["skill"] == "replan" for e in events),
                    manipulation_attempts=int(start is not None))
    check_l1._match("result", result, json.loads(wire._json(expected)))
    if any((folder/(file+".npz")).exists() != any(e["action"]["skill"] == name for e in events)
           for file, name in (("close","inspect"), ("search","change_view"))):
        raise ValueError("Inconsistent number of exposures")
    if result["nmpc"]["interface"] != "native":
        raise ValueError("Missing native solver")
    check_l1._nmpc(folder, "arc_nmpc", result, n)
    if count:
        check_l1._video(folder, n)
    elif (folder/"overview.mp4").exists() or (folder/"video_ticks.csv").exists():
        raise ValueError("Unexpected video evidence")
    return dict(expected, detail=verdict.get("detail"), verified=True,
                selected_actions=[e["action"]["skill"] for e in events],
                model_reply=answer(None) if asked else None,
                policy_seconds=result["policy_seconds"])
