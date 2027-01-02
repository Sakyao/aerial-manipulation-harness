"""Independent X650 grasp entry. Shared by preparation and fresh physical tests.

Preparation has no tested method. Only earlier targets use a privileged
expert, and their real deliveries are checked before a later entry. During
testing the worker reaches the same entry physically, checks the match and
passes the frozen sensor packet to the selected method exactly once.
"""
from hashlib import sha256
from io import BytesIO

import numpy as np

from .physics_device import DEFAULT as DEFAULT_PHYSICS_DEVICE
from ..unified import missions
from ..unified.stages import digest
from . import benchmark as high
from . import cloud_execution, cloud_grasp, cloud_strips, delivery, entry_bank, expert_view as qa
from . import point_object, l1, rgbd, side_plan as plan, side_score, side_trial, workcell
from .flight import DT, HZ, DEFAULT_FORCE_LIMIT_N, DEFAULT_SLEW_REFERENCE, make_control
from .mpc import LoadCompensation


METHODS = dict(cloud_grasp.POLICIES, stable=cloud_strips.POLICY,
               pointed="rgb_point_depth_component_then_strips",
               surface="rgb_point_depth_edges_and_support_then_strips",
               segmented="rgb_point_sam_max_score_then_strips")
RGB_METHODS = ("pointed", "segmented", "surface")
TOP = tuple(j for j in workcell.JOBS if j not in high.LAMPS)
EXPERT_ROUTE = "mesh_clearance"
SIDE_MARGIN_M = .004


def mesh_heading(vertices, opening):
    """Privileged setup only. Keep both open pads clear of the entire mesh.

    Vertices are world-aligned offsets from the object's authored landmark.
    Test both turn directions in order of increasing angle. Bounding each
    side separately matters when the landmark is off the mesh midpoint.
    """
    points = np.asarray(vertices, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all() or not np.isfinite(opening) or opening <= 0.):
        raise ValueError("Invalid expert grasp envelope")
    for degree in range(41):
        for angle in ((degree, -degree) if degree else (0,)):
            yaw = np.deg2rad(angle)
            span = points[:, 1]*np.cos(yaw)-points[:, 0]*np.sin(yaw)
            if np.max(np.abs(span))+SIDE_MARGIN_M <= opening/2:
                return float(yaw)
    raise ValueError("No open-jaw approach within the expert yaw limit")


def expert_transfer(model, case, report, view, index, route=EXPERT_ROUTE):
    """Construct only the privileged prefix needed to reach a later grasp."""
    if route not in (None, EXPERT_ROUTE):
        raise ValueError("Unknown expert prefix")
    point = plan.nominal_pick(case, report, index)
    if route == EXPERT_ROUTE and case.get("inspection_lanes"):
        name = plan.targets(case)[index]
        yaw = mesh_heading(report["support_vertices"][name], model.opening(plan.OPEN))
        return plan.transfer(case, view, point, index, yaw=yaw)
    return plan.transfer(case, view, point, index)


def targets(job, seed):
    """Plan every target from the work order, including unvisited positions."""
    with high.scene(job, "geometry"):
        if job in TOP:
            return [workcell.make_case(seed, job)["target"]]
        return list(plan.targets(side_trial.make_case(job, seed)))


def load_packet(path, expected=None):
    raw = path.read_bytes()
    if path.is_symlink() or (expected is not None and sha256(raw).hexdigest() != expected):
        raise ValueError("Changed expert input")
    with np.load(BytesIO(raw), allow_pickle=False) as values:
        return dict(values)


def match(frozen, live):
    """Never substitute a camera pose, robot state, object state or command."""
    for key in (*cloud_grasp.INPUTS, "instance", "tick"):
        if not np.array_equal(frozen[key], live[key], equal_nan=True):
            return "changed_"+key
    for key in (*qa.STATE, "actors", "landmark", "view"):
        if (frozen[key].shape != live[key].shape or
                not np.allclose(frozen[key], live[key], rtol=0., atol=1.e-6)):
            return "changed_"+key
    return None


def actor_keys(report, case):
    keys = sorted(side_score.path_key(name) for name in report["objects"])
    if case["job"] == "K3":
        keys.append("SlidingDoor")
    return keys


def observation_prefix(case, view):
    """Allow a full second at the final station, within the original pick budget."""
    prefix = plan.observation_prefix(case, view)
    if prefix is None:
        return ()
    moving = np.flatnonzero(np.any(prefix.tcp != prefix.tcp[-1], axis=1))
    stationary = len(prefix)-(int(moving[-1])+1 if len(moving) else 0)
    if stationary >= HZ:
        return (prefix,)
    hold = plan.Route(prefix.tcp[-1], grip=prefix.grip[-1], yaw=prefix.heading[-1])
    hold.wait("pick", "expert_settle", (HZ-stationary)/HZ)
    return prefix, hold.finish()


def check_packet(model, packet, case, report, name, arm, view):
    """Recompute the landmark and commanded station also during offline audit."""
    top = case["job"] in TOP
    actors = packet["actors"]
    keys = [side_score.path_key(name)] if top else actor_keys(report, case)
    if (actors.shape != (len(keys), 7) or not np.isfinite(actors).all()
            or not np.allclose(np.linalg.norm(actors[:, 3:], axis=1), 1., atol=1.e-4, rtol=0.)):
        raise ValueError("Invalid actor record")
    pose = actors[keys.index(side_score.path_key(name))]
    center = workcell.measured_center(report, name, pose) if "anchors" in report else pose[:3]
    if (not np.array_equal(packet["view"], view) or packet["landmark"].shape != (3,) or
            not np.allclose(packet["landmark"], center, rtol=0., atol=1.e-8)):
        raise ValueError("Inconsistent station or actor landmark")
    base = view if top else view-plan.posture(model)[0]
    return qa.inspect(model, packet, arm, expected_base=base)


def capture_packet(plant, model, target, view, tick, *, case):
    """Measure one physical state and one render. Keep oracle fields separate."""
    state = plant.state()
    frame = rgbd.snapshot(plant.sim, plant.scene, model, state, target=target, record_instance=True)
    report = plant.report
    if case["job"] in TOP:
        pose = plant.stock_pose()
        actors = np.array([pose])
    else:
        keys = actor_keys(report, case)
        actors = np.stack([side_trial._actor(plant, key) for key in keys])
        pose = actors[keys.index(side_score.path_key(target))]
    landmark = (workcell.measured_center(report, target, pose) if "anchors" in report else pose[:3])
    packet = dict(frame, **dict(zip(qa.STATE, state, strict=True)), tick=tick, view=view,
                  landmark=landmark, actors=actors)
    return packet


def observe(plant, model, target, arm, view, tick, *, case):
    packet = capture_packet(plant, model, target, view, tick, case=case)
    return packet, check_packet(model, packet, case, plant.report, target, arm, view)


def isolated_route(case, index, view, receipt):
    """Just the measured pickup. No delivery plan, previous cycle or new observation."""
    if receipt.get("refusal"):
        hold = plan.Route(view)
        hold.wait("pick", "refused", .5)
        return hold.finish()
    direction = plan.withdrawal_direction(case, index)
    return cloud_execution.side_pickup(view, receipt["decision"], direction).finish()


def isolated_score(case, scene, data, index, refusal):
    """Re-use the original 120 Hz extraction and continuous-hold judge for this target."""
    name = plan.targets(case)[index]
    key = side_score.path_key(name)
    if (not 2 <= len(data["t"]) <= 18*HZ or not np.all(data["cycle"] == index)
            or not np.all(data["phase"] == "pick")):
        raise ValueError("Unexpected independent pickup trajectory")
    start = workcell.measured_center(scene, name, data[key][0])
    if np.linalg.norm(start-scene["objects"][name]) > .01:
        raise ValueError("Detached target at grasp entry")
    trace = np.column_stack((data["t"], data[key], data["tcp"], data["fingers"]))
    score = workcell.score(dict(case, target=name), scene, trace, data["phase"].tolist(), side_entry=True)
    held = bool(score["stages"]["grasp"])
    if refusal and held:
        raise ValueError("Grasp after refusal")
    outcome = "no_grasp" if refusal else ("grasp_success" if held else score["outcome"])
    return dict(target=name, stages=dict(grasp=held), outcome=outcome,
                continuous_hold_s=score["continuous_hold_s"], max_extraction_m=score["max_extraction_m"],
                **side_score._orchard(case, scene, data, len(trace), []))


def execute(model, method, packet, case, report, index, prefix_ticks, move, receipt, top_run, *,
            isolated=False, answer=None):
    """No stage metadata, actor poses, landmarks or outcomes enter the policy."""
    if (answer is not None) != (method in RGB_METHODS):
        raise ValueError("Expected exactly one independent RGB answer for the pointed method")
    if method in RGB_METHODS:
        camera = {k:np.array(packet[k], copy=True) for k in ("rgb","depth","K","camera_to_world")}
        fields = {"rgb_sha256", "raw"} | ({"segmentation"} if method=="segmented" else set())
        if (set(answer) != fields or
                sha256(camera["rgb"].tobytes()).hexdigest() != answer["rgb_sha256"]):
            raise ValueError("Mismatched RGB observation")
        if method == "surface":
            from . import surface_region
            frame, receipt["perception"] = surface_region.predict(camera, answer["raw"], 2*plan.OPEN)
        elif method == "pointed":
            frame, receipt["perception"] = point_object.predict(camera, answer["raw"], 2*plan.OPEN)
        else:
            from . import click_segment
            rgb = camera["rgb"]
            status, pixel = point_object.parse(answer["raw"], *rgb.shape[1::-1])
            mask = click_segment.region(rgb, pixel, answer["segmentation"])
            frame = dict(camera, mask=mask)
            receipt["perception"] = dict(status=status, pixel=pixel, raw=answer["raw"],
                region_sha256=sha256(mask.tobytes()).hexdigest(), pixels=int(mask.sum()),
                method=click_segment.PROTOCOL)
        method = "stable"
    else:
        frame = {k: np.array(packet[k], copy=True) for k in qa.SENSOR}
    view = np.array(packet["view"], copy=True)
    if top_run is not None:
        _, grasp, refusal = cloud_execution.top(model, frame, view, method)
        if refusal:
            receipt["refusal"] = refusal
            return delivery.no_grasp(refusal)
        receipt["decision"] = grasp
        return top_run(grasp)
    if isolated:
        direction = plan.withdrawal_direction(case, index)
        grasp, refusal = cloud_execution.side(model, frame, method, view, direction)
        if grasp is not None:
            receipt["decision"] = grasp
            if len(isolated_route(case, index, view, receipt)) > 18*HZ:
                refusal = "pick_time_budget"
        if refusal:
            receipt["refusal"] = refusal
        move(isolated_route(case, index, view, receipt))
        return refusal
    _, refusal = cloud_execution.after_observation(
        model, case, report, index, method, move, view, frame, receipt, prefix_ticks)
    return refusal


def stage_verdict(case, index, score):
    """Only count the selected grasp. Preserve the existing judges' verdicts."""
    if case["job"] in TOP:
        passed = score["stages"]["grasp"]
    elif case["job"] in high.LAMPS:
        key = side_score.path_key(plan.targets(case)[index]).removesuffix("_lamp")
        passed = score["stages"][key+"_grasp"]
    else:
        if len(score["cycles"]) <= index:
            return None
        passed = score["cycles"][index]["stages"]["grasp"]
    return None if passed is None else bool(passed)


class Flight:
    """One fresh Kit process with no retry and no post-reset teleports."""
    def __init__(self, method=None, target=None, source=None, hashes=None, *, expert_route=EXPERT_ROUTE,
                 assignment=None, answer=None):
        if (answer is not None) != (method in RGB_METHODS):
            raise ValueError("Wrong prediction policy")
        self.answer = answer
        if expert_route not in (None, EXPERT_ROUTE):
            raise ValueError("Unknown expert prefix")
        self.expert_route = expert_route
        if method is None:
            if (target is not None and assignment is None) or source is not None or hashes is not None:
                raise ValueError("Expert collection takes no reference or method")
        elif (method not in METHODS or type(target) is not int or target < 1
              or source is None or not hashes or len(hashes) < target):
            raise ValueError("Expected a registered method, target and admitted source")
        self.method, self.target, self.source, self.hashes = method, target, source, hashes
        if assignment is not None and (type(target) is not int or target < 1):
            raise ValueError("An isolated entry requires a target")
        self.assignment = assignment
        self.geometry = None

    def station(self, model, case, scene):
        self.geometry = entry_bank.preflight(model, case, scene, self.target, self.assignment)
        return np.asarray(self.geometry["base_m"])

    def overhead(self, plant, model, case, home, out, video, *, arc_solver, **kwargs):
        return self.run(plant, model, case, arc_solver, out, video, top=True)

    def lateral(self, plant, model, case, solver, out, video, selector, fast_control):
        return self.run(plant, model, case, solver, out, video, top=False)

    def run(self, plant, model, case, solver, out, video, *, top):
        report = plant.report
        home = np.asarray(case["base_init_m"])
        if top:
            arm = delivery.ARM
            names = [case["target"]]
            l1.save_json(out/"scene.json", report)
        else:
            offset, arm = plan.posture(model)
            names = plan.targets(case)
        if self.source is not None:
            for filename in ("case.json", "scene.json"):
                if digest(out/filename) != digest(self.source/filename):
                    raise ValueError("Changed case or scene")
        if self.target and self.target > len(names):
            raise ValueError("Target outside work order")
        control = make_control(plant, model, LoadCompensation(DT, force_limit=DEFAULT_FORCE_LIMIT_N),
                               slew_reference=DEFAULT_SLEW_REFERENCE, arc_solver=solver, fast_control=True)
        rec = None if top else side_trial.Recorder(out, plant, control, case, offset, arm, video)
        if video:
            if top:
                rgbd.aim_overview(plant.scene)
            else:
                side_trial._overview(plant, report)
        result = dict(job=case["job"], seed=case["seed"], stage="grasp", rule=qa.RULE,
                      engine="isaac_lab_physx", controller="arc_nmpc", retries=0,
                      method=METHODS.get(self.method), target=self.target, entries=[],
                      outcome="not_entered", grasped=None)
        if self.assignment is not None:
            if top or not self.geometry or not np.array_equal(home, self.geometry["base_m"]):
                raise ValueError("Unverified isolated start")
            result.update(initialization=entry_bank.VERSION, geometry=self.geometry)
        try:
            for _ in range(HZ):
                control.step(plant.state(), home, 0., arm, plan.OPEN)
            self._reach(plant, model, case, out, control, rec, names, arm, home, result, video)
        finally:
            if rec is not None:
                rec.close()
            result["nmpc"] = control.controller.save(out)
            result["ticks"] = result["nmpc"]["solves"]-HZ
        result["scene_evidence"] = high.evidence(out, case["job"], case["seed"], "geometry", live=True)
        return result

    def _reach(self, plant, model, case, out, control, rec, names, arm, home, result, video):
        top = rec is None
        report = plant.report
        isolated = self.assignment is not None
        previous = home if top or isolated else plan.start(case, report)
        for i, name in enumerate(names):
            if isolated and i+1 != self.target:
                continue
            view, before, tick = home, 0, 0
            if isolated:
                view = np.asarray(self.geometry["view_m"])
            elif not top:
                access = plan.access(case, report, i, previous)
                if access is not None:
                    rec.step(i, access)
                    if side_score.access_failed(case, rec.rows, -1):
                        result["outcome"] = "expert_access_failed"
                        return
                view = plan.station(case, report, i)
                for prefix in observation_prefix(case, view):
                    rec.step(i, prefix)
                    view, before = prefix.tcp[-1], before+len(prefix)
                tick = len(rec.rows["t"])
            packet, check = observe(plant, model, name, arm, view, tick, case=case)
            if isolated:
                check = entry_bank.check_wall(check, case, report, packet)
            path = out/f"input_{i+1}.npz"
            np.savez_compressed(path, **packet)
            entry = dict(index=i+1, name=name, tick=tick, sha256=digest(path), check=check)
            result["entries"].append(entry)
            print("Expert view", i+1, name, check, flush=True)
            if not top:
                rec.selected.append(dict(tick=tick, target=name, mask_pixels=int(packet["mask"].sum()),
                                         input_file=path.name, sha256=entry["sha256"]))
            if not check["qualified"]:
                result["outcome"] = "invalid_expert_view"
                return
            if self.source is not None:
                ref = self.source/path.name
                frozen = load_packet(ref, self.hashes[i])
                entry.update(source_sha256=self.hashes[i], mismatch=match(frozen, packet),
                             rgb_equal=bool(np.array_equal(frozen["rgb"], packet["rgb"])))
                if entry["mismatch"]:
                    result["outcome"] = "different_start"
                    return
                if i+1 == self.target:
                    receipt = {}
                    def transfer(grasp):
                        return delivery.execute(plant, control, case, home, grasp, out, video)

                    decision = execute(model, self.method, frozen, case, report, i, before,
                                       lambda route: rec.step(i, route), receipt, transfer if top else None,
                                       isolated=isolated, answer=self.answer)
                    l1.save_json(out/"decision.json", receipt)
                    if isolated:
                        score = isolated_score(case, report, rec.arrays(), i, decision)
                        passed = score["stages"]["grasp"]
                    else:
                        score = (decision if top else side_score.score(
                            case, report, rec.arrays(), at_boundary=True, refusal=decision))
                        passed = stage_verdict(case, i, score)
                    result.update(outcome="scored" if passed is not None else "unscored",
                                  grasped=passed, physical_judge=score)
                    return
            if isolated or i+1 == len(names):
                result["outcome"] = "prepared"
                return
            # Privileged prefix for later independent entries. No measured
            # policy participates and a failed delivery cannot be replayed.
            route = expert_transfer(model, case, report, view, i, self.expert_route)
            if before+np.count_nonzero(route.phases == "pick") > 18*HZ:
                result["outcome"] = "expert_pick_time_budget"
                return
            rec.step(i, route)
            previous = route.tcp[-1]
            boundary = side_score.score(case, report, rec.arrays(), at_boundary=True)
            l1.save_json(out/f"boundary_{i+1}.json", boundary)
            if not side_score.boundary_passed(case, boundary):
                result["outcome"] = "expert_prefix_failed"
                return


def fly(job, seed, folder, kit, solver, *, method=None, target=None, source=None, hashes=None,
        expert_route=EXPERT_ROUTE, assignment=None, answer=None, device=DEFAULT_PHYSICS_DEVICE,
        transport="direct"):
    """Use the existing X650 scene, asset validation, Kit and controller setup."""
    trial = Flight(method, target, source, hashes, expert_route=expert_route, assignment=assignment, answer=answer)
    args = ["--job", job, "--seed", str(seed), "--kit-root", str(kit), "--output", str(folder),
            "--device", device, "--arc-solver", str(solver), "--arc-native", "--fast-control", "--video"]
    if job.startswith("A"):
        high.assets._assets()
    from . import ros_control
    with missions.mesh_receiver(), high.scene(job, "geometry"), ros_control.session(transport, solver):
        if job in TOP:
            return l1.main(args+["--no-active-view", "--slew-reference"],
                           trial=trial.overhead, station=qa.overhead_home)
        if job in high.LAMPS:
            args.append("--station-jitter")
        if assignment is not None:
            return side_trial.main(args, trial=trial.lateral, station=trial.station)
        return side_trial.main(args, trial=trial.lateral)
