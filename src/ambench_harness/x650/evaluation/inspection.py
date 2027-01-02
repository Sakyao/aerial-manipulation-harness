"""Independent physical view-search and approach trials. Only this adapter knows the scene.

Search measures *coverage*, not semantic detection. The navigation client
receives an explicit waypoint (optionally perturbed), not the actor pose. The
trusted visibility and settlement checks run only after all actions finish.
"""
from functools import partial
import json
import random

import numpy as np
from scipy.spatial.transform import Rotation

from ...unified import missions
from .. import (agent_tools, benchmark, check_l1, delivery, entry_bank, expert_view, grasp_safety, grasp_stage,
                l1, physics_device, rgbd, ros_control, side_plan, side_trial, tabletop_policy,
                tabletop_wire, view_tools, workcell)
from ..flight import DT, HZ, make_control, DEFAULT_FORCE_LIMIT_N
from ..model import X650Model
from ..mpc import LoadCompensation
from . import phases
from .plan import require

PROTOCOL = "x650_local_inspection"


def side_case(job, seed, *, industrial_layout):
    case = side_trial.make_case(job, seed, industrial_layout=industrial_layout)
    if "initial_open_m" in case:
        # Access is a separate operation. Spawn at the open end of the rail.
        case["initial_open_m"] = missions.DOOR_TRAVEL
    return case


def setup(model, case, scene, phase, index, error_mm, *, mirror=False):
    """Privileged reset only. Does not replay the preceding pickup or delivery."""
    job, seed = case["job"], case["seed"]
    if job in grasp_stage.TOP:
        name, arm = case["target"], delivery.ARM
        nominal = expert_view.overhead_home(model, case, scene)
    else:
        offset, arm = side_plan.posture(model)
        names = list(side_plan.targets(case))
        name = names[index-1]
        if case.get("inspection_lanes"):
            assignment = entry_bank.assignments(benchmark.calibration(), {(job, seed): names})
            _, nominal = entry_bank.position(model, case, scene, index, assignment[f"{job}-{seed}"][index-1])
        else:
            nominal = side_plan.station(case, scene, index-1)-offset
    rng = random.Random(f"inspection:{seed}:{index}")
    sign = rng.choice((-1., 1.)) * (-1. if mirror else 1.)
    require(not mirror or phase == "search", "Only initial search views can be mirrored")
    optical = model.fk(arm=arm)["wrist_camera_optical_link"][:3,:3]
    right, forward = optical[:,0], optical[:,2]
    if phase == "search":
        start = nominal+sign*rng.uniform(.43,.49)*right
        goal = None
    else:
        start = nominal-rng.uniform(.25,.32)*forward+sign*rng.uniform(.08,.14)*right
        goal = nominal+sign*error_mm/1000.*right
    return name, arm.copy(), start, goal, nominal


def public(packet, model):
    """Copy an explicit allowlist. Exclude masks, renderer poses, IDs and target names."""
    state = tuple(np.array(packet[k], copy=True) for k in expert_view.STATE)
    return phases.Observation("Inspect the local work area.", packet["rgb"].copy(), packet["depth"].copy(),
        packet["K"].copy(), rgbd.wrist_pose(model, state), state[0],
        view_tools.BUDGET_S-int(packet["tick"])/HZ)


def tool_reply(folder, *, live):
    """One answer to one exposure. Replay cannot contact the model or select another view."""
    from scripts import x650_rgb_service as service

    def ask(label, prompt, rgb):
        require(label == "tool_1", "Unexpected extra method choice")
        path = folder/"tool_1_reply.json"
        if live:
            require(not path.exists(), "Duplicate decision")
            item = service.question(prompt, rgb)
            service.save(path, item)
        else:
            item = read(path)
        require(item["prompt"] == prompt and item["rgb_sha256"] == service._image(prompt, rgb),
                "Mismatched inspection decision or initial image")
        return item["raw"]
    return ask


def run_policy(model, phase, method, arm, start, goal, sense, move, *, ask=None, arc=False):
    """Identical dispatch on live physics and replay. No judge feedback or automatic retry."""
    method = method.removesuffix("@mirror")
    dynamic = method == "dynamic"
    history, trace, known = [], [], set()
    tick = 0
    expected = start
    for k in range(3 if phase == "search" else 2):
        obs = sense(k, tick, expected)
        row = dict(tick=tick, map=view_tools.map_update(obs, known))
        trace.append(row)
        router = None
        if dynamic and k == 0:
            skill = "find_view" if phase == "search" else "inspect_site"
            router = agent_tools.Router(skill, obs.instruction, ask, arc=arc)
            row["tools"] = router.trace
        try:
            if phase == "search":
                def scan(policy):
                    return phases.evaluate_search(partial(view_tools.next_view, method=policy),
                                                  initial=obs, history=history)
                if router:
                    request = router.next_view(obs.rgb, scan, scanning=True)
                    # Commit to this two-exposure scan. No second decision after a missed target.
                    method = router.trace[0]["backend"]
                else:
                    request = scan(method)
                if request["action"] != "move":
                    row["action"] = request["action"]
                    break
                if "arc" in request:
                    row["exploration"] = request["arc"]
                history.append(request)
                waypoint = np.asarray(request["goal"])
                approach = "nominal"
            elif k == 0:
                waypoint, approach = goal, method
            else:
                row["action"] = "submit"
                break
            def transit(policy):
                return phases.evaluate_navigation(partial(view_tools.approach, method=policy),
                                                  initial=obs, estimate=waypoint)
            proposal = (router.approach(obs.rgb, transit) if router and phase == "navigation"
                        else transit(approach))
            if proposal["action"] != "move":
                row["action"] = "stop"
                break
            if "arc" in proposal:
                row["planning"] = proposal["arc"]
            commands = proposal["commands"]
            proof = view_tools.check_motion(model, obs, commands, arm)
        except (agent_tools.Declined, tabletop_policy.Abstain, grasp_safety.Refusal) as exc:
            row.update(action="stop", reason=str(exc))
            break
        row.update(action="move", waypoint=waypoint.tolist(), ticks=len(commands), safety=proof)
        move(commands)
        tick += len(commands)
        expected = waypoint
    return trace, tick


def judge(model, case, scene, setup_data, phase, method, index, error_mm, packets, trace, tick):
    name, arm, start, goal, nominal = setup_data
    expected = start
    checks = []
    for row, packet in zip(trace, packets, strict=True):
        view = expected if case["job"] in grasp_stage.TOP else expected+side_plan.posture(model)[0]
        checks.append(grasp_stage.check_packet(model, packet, case, scene, name, arm, view))
        if row["action"] == "move":
            expected = np.asarray(row["waypoint"])
    first, last = checks[0], checks[-1]
    changed = max(float(np.linalg.norm(p["landmark"]-packets[0]["landmark"])) for p in packets)
    complete = trace[-1]["action"] == "submit"
    reason = trace[-1].get("reason") if not complete else None
    if first["reasons"] and set(first["reasons"])-{
            "empty_instance", "touches_border", "insufficient_margin", "insufficient_area",
            "fragmented_instance", "landmark_occluded", "landmark_behind_camera"}:
        reason = "invalid_start"
    if changed > .01:
        reason = "object_displaced"
    covered = [i for i, check in enumerate(checks[1:], 1) if check["qualified"]]
    if phase == "search":
        if first["qualified"]:
            reason = "already_covered_at_reset"
        elif not covered or trace[-1]["map"]["occupied"] <= trace[0]["map"]["occupied"]:
            reason = reason or "no_new_usable_view"
    elif not last["qualified"] or len(packets) != 2:
        reason = reason or next(iter(last["reasons"]), "missing_handoff")
    if not complete:
        reason = reason or "declined"
    error = None if goal is None else float(np.linalg.norm(packets[-1]["base_position"]-nominal))
    return dict(protocol=PROTOCOL, engine="isaac_lab_physx", controller="arc_nmpc", job=case["job"],
                seed=case["seed"], phase=phase, method=method, index=index, error_mm=error_mm,
                success=reason is None, outcome=reason or "usable_view", ticks=tick, views=len(trace),
                checks=checks, candidates=covered, initial_pixels=first.get("pixels", 0),
                visited_voxels=trace[-1]["map"]["occupied"], handoff_error_m=error,
                target_displacement_m=changed, trace=trace, retries=0)


def vehicle(state):
    p, r, v, w, arm, fingers, tilt = state
    return np.concatenate((p, Rotation.from_matrix(r).as_quat(), arm, tilt, v, w, fingers))


class Trial:
    def __init__(self, phase, method, index, error_mm, *, arc=False):
        self.arc = arc
        self.spec = phase, method, index, error_mm
        self.mirror = method.endswith("@mirror")
        self.phase, self.index, self.error_mm = phase, index, error_mm

    def station(self, model, case, scene):
        return setup(model, case, scene, self.phase, self.index, self.error_mm, mirror=self.mirror)[2]

    def top(self, plant, model, case, home, out, video, *, arc_solver, **unused):
        l1.save_json(out/"scene.json", plant.report)
        return self.run(plant, model, case, out, arc_solver)

    def side(self, plant, model, case, solver, out, video, selector, fast_control):
        return self.run(plant, model, case, out, solver)

    def run(self, plant, model, case, out, solver):
        params = setup(model, case, plant.report, self.phase, self.index, self.error_mm, mirror=self.mirror)
        name, arm, start, goal, _ = params
        require(np.array_equal(start, case["base_init_m"]), "Different inspection start")
        ctl = make_control(plant, model, LoadCompensation(DT, force_limit=DEFAULT_FORCE_LIMIT_N),
                           slew_reference=True, arc_solver=solver, fast_control=True)
        packets, inputs, positions, thrust = [], [], [], []

        def sense(k, tick, expected):
            view = expected if case["job"] in grasp_stage.TOP else expected+side_plan.posture(model)[0]
            packet = grasp_stage.capture_packet(plant, model, name, view, tick, case=case)
            np.savez_compressed(out/f"view_{k}.npz", **packet)
            packets.append(packet)
            return public(packet, model)

        def move(commands):
            for ref in commands:
                state = plant.state()
                positions.append(vehicle(state))
                inputs.append(ref)
                command = ctl.step(state, ref[:3], ref[6], arm, ref[7], ref[3:6])
                thrust.append(command.thrust)
        for _ in range(HZ):
            ctl.step(plant.state(), start, 0., arm, side_plan.OPEN)
        trace, tick = run_policy(model, self.phase, self.spec[1], arm, start, goal, sense, move,
                                 ask=tool_reply(out, live=True), arc=self.arc)
        info = ctl.controller.save(out)
        np.savez_compressed(out/"flight.npz", vehicle=np.asarray(positions).reshape(-1,22),
                            thrust=np.asarray(thrust).reshape(-1,4), reference=np.asarray(inputs).reshape(-1,8),
                            final=vehicle(plant.state()))
        result = judge(model, case, plant.report, params, *self.spec, packets, trace, tick)
        return dict(result, nmpc=info)


def fly(job, seed, out, kit, plan, method, index, error_mm):
    trial = Trial(plan["phase"], method, index, error_mm, arc=bool(plan.get("arc_planner_sha256")))
    params = ["--job",job,"--seed",str(seed),"--kit-root",str(kit),"--output",str(out),
              "--device",physics_device.planned(plan),"--arc-solver",plan["solver"],"--arc-native","--fast-control"]
    with missions.mesh_receiver(), benchmark.scene(job, "geometry"), ros_control.session(
            plan["transport"], plan["solver"]):
        if job in grasp_stage.TOP:
            return l1.main(params+["--no-active-view"], station=trial.station, trial=trial.top)
        if job in benchmark.LAMPS:
            params.extend(["--industrial-layout", plan["layout"]])
        return side_trial.main(params, case_factory=side_case, station=trial.station, trial=trial.side)


def read(path):
    return json.loads(path.read_text())


def replay(out, job, seed, plan, method, index, error_mm):
    """No live model, no simulator, no trust in the saved policy or judge output."""
    model = X650Model("tilt")
    phase = plan["phase"]
    case, scene, result = [read(out/f"{n}.json") for n in ("case","scene","result")]
    require(scene == read(out/(case["scene"]+".json")), "Changed scene")
    with missions.mesh_receiver(), benchmark.scene(job, "geometry"):
        base = workcell.make_case(seed, job) if job in grasp_stage.TOP else side_case(
            job, seed, industrial_layout=plan["layout"] if job in benchmark.LAMPS else "fixed")
        params = setup(model, base, scene, phase, index, error_mm, mirror=method.endswith("@mirror"))
        _, arm, start, goal, _ = params
        base.update(platform="x650_tilt", arm_init_deg=np.rad2deg(arm).tolist(),
                    reset_link="gripper_tcp_link", base_init_m=start.tolist(), finger_init_m=side_plan.OPEN)
        check_l1._match("reset", case, base)
        with np.load(out/"flight.npz", allow_pickle=False) as archive:
            data = dict(archive)
        n = len(data["vehicle"])
        require(data["vehicle"].shape == (n,22) and data["final"].shape == (22,)
                and data["reference"].shape == (n,8) and data["thrust"].shape == (n,4)
                and all(np.isfinite(v).all() for v in data.values()) and (data["thrust"] >= -1.e-6).all(),
                "Inconsistent physical trajectory")
        poses = np.vstack((data["vehicle"],data["final"]))
        require(np.max(np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1), initial=0.) < .03,
                "Discontinuous base")
        packets, count = [], 0

        def sense(k, tick, expected):
            require(count == tick and tick <= n, "Changed observation tick")
            packet = grasp_stage.load_packet(out/f"view_{k}.npz")
            require(int(packet["tick"]) == tick, "Mismatched exposure time")
            state = tuple(packet[key] for key in expert_view.STATE)
            np.testing.assert_allclose(vehicle(state), poses[tick], rtol=0., atol=1.e-6)
            np.testing.assert_allclose(packet["K"], rgbd.wrist_intrinsics(), rtol=0., atol=.01)
            packets.append(packet)
            return public(packet, model)

        def move(refs):
            nonlocal count
            np.testing.assert_allclose(data["reference"][count:count+len(refs)], refs, rtol=0., atol=1.e-7)
            count += len(refs)

        trace, tick = run_policy(model, phase, method, arm, start, goal, sense, move,
                                 ask=tool_reply(out, live=False), arc=bool(plan.get("arc_planner_sha256")))
        require(count == n == tick and len(list(out.glob("view_*.npz"))) == len(packets), "Unaccounted actions")
        fresh = judge(model, case, scene, params, phase, method, index, error_mm, packets, trace, tick)
    physics_device.verify(result, physics_device.planned(plan))
    ros_control.verify(out, plan["transport"])
    check_l1._nmpc(out,"arc_nmpc", result, n)
    fresh = json.loads(tabletop_wire._json(fresh))
    check_l1._match("inspection", result, fresh)
    return fresh
