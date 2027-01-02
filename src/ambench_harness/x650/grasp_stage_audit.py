"""Recompute independent entry checks and grasp scores from physical evidence."""
import json
from pathlib import Path

import numpy as np

from ..unified import missions
from ..unified.stages import digest
from . import benchmark as high, check_l1, delivery, entry_bank, expert_view as qa
from . import grasp_stage as stage, side_plan as plan, side_score, side_trial, workcell
from .model import X650Model
from . import physics_device, ros_control


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular file {path}")
    return json.loads(path.read_bytes())


def evidence_files(out):
    """Bind all numerical inputs, trajectories, decisions and controller records."""
    paths = sorted(p for p in out.iterdir() if p.suffix in (".json", ".npz", ".csv")
                   and p.name != "exit.json")
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise ValueError("Expected regular evidence files")
    return {p.name: digest(p) for p in paths}


def _setup(job, seed, out, case, scene, model, geometry=None):
    top = job in stage.TOP
    base = workcell.make_case(seed, job) if top else side_trial.make_case(job, seed)
    if job in high.LAMPS:
        base["station_jitter"] = True
    if top:
        arm, home = delivery.ARM, qa.overhead_home(model, base, scene)
    else:
        offset, arm = plan.posture(model)
        home = plan.start(base, scene)-offset if geometry is None else np.asarray(geometry["base_m"])
    base.update(platform="x650_tilt", arm_init_deg=np.rad2deg(arm).tolist(),
                reset_link="gripper_tcp_link", base_init_m=home.tolist(), finger_init_m=plan.OPEN)
    check_l1._match("case", case, base)
    # Recomputing a trigonometric projection on a different CPU can move the
    # last bit. Require the packet to match the exact command actually sent.
    if not np.allclose(case["base_init_m"], home, rtol=0., atol=1.e-12):
        raise ValueError("Changed initial station")
    if (case["job"] != job or case["seed"] != seed or
            scene != read(out/(case["scene"]+".json"))):
        raise ValueError("Unexpected stage scene")
    return arm, np.asarray(case["base_init_m"])


def _side_route(data, cursor, i, route):
    if route is None:
        return cursor
    end = cursor+len(route)
    segment = slice(cursor, end)
    if (not np.array_equal(data["phase"][segment], route.phases)
            or not np.array_equal(data["segment"][segment], route.segments)
            or not np.all(data["cycle"][segment] == i)):
        raise ValueError("Wrong expert prefix")
    check_l1._timeline("expert reference", data["reference"][segment],
                       np.column_stack((route.tcp, route.grip)))
    check_l1._timeline("expert heading", data["heading"][segment], route.heading)
    return end


def _replay_score(out, case, scene, data):
    receipt = read(out/"decision.json")
    refusal = receipt.get("refusal")
    if not refusal and "decision" not in receipt:
        raise ValueError("Missing decision")
    if case["job"] not in stage.TOP:
        return side_score.score(case, scene, data, at_boundary=True, refusal=refusal)
    if refusal:
        if (out/"states.csv").exists():
            raise ValueError("Unexpected trajectory following refusal")
        return delivery.no_grasp(refusal)
    states = check_l1._csv(out/"states.csv",
        "t,x,y,z,qx,qy,qz,qw,tcp_x,tcp_y,tcp_z,tcp_qx,tcp_qy,tcp_qz,tcp_qw,left,right")
    phases = np.asarray(delivery.PHASES)[np.searchsorted(delivery.BOUNDS, states[:, 0], side="right")]
    return workcell.score(case, scene, states, phases.tolist(), expected_ticks=delivery.TICKS)


def _replay_isolated(out, case, scene, data, index, packet):
    receipt = read(out/"decision.json")
    route = stage.isolated_route(case, index, packet["view"], receipt)
    if len(data["t"]) != len(route) or _side_route(data, 0, index, route) != len(route):
        raise ValueError("Changed independent pickup length")
    # The first recorded state is sampled before applying the first action.
    for k, expected in (("arm", packet["arm"]), ("fingers", packet["fingers"]), ("tilt", packet["tilt"])):
        check_l1._timeline("initial "+k, data[k][0], expected)
    check_l1._timeline("initial base", data["base"][0, :3], packet["base_position"])
    for k, pose in zip(stage.actor_keys(scene, case), packet["actors"], strict=True):
        check_l1._timeline("initial "+k, data[k][0], pose)
    return stage.isolated_score(case, scene, data, index, receipt.get("refusal"))


def _replay_action(out, model, method, frozen, case, scene, i, before, top,
                   isolated, answer, cursor, data):
    """Reconstruct the selection and all post-exposure side commands from the same observation."""
    generated = {}
    routes = []
    stage.execute(model, method, frozen, case, scene, i, before, routes.append, generated,
                  (lambda _grasp:None) if top else None, isolated=isolated, answer=answer)
    recorded = read(out/"decision.json")
    if set(generated) != set(recorded) or generated.get("perception") != recorded.get("perception"):
        raise ValueError("Changed receipt, point or predicted region")
    check_l1._match("replayed grasp", recorded, generated)
    if not top:
        stop = cursor
        for route in routes:
            stop = _side_route(data, stop, i, route)
        if stop != len(data["t"]):
            raise ValueError("Unaccounted commands after model decision")


def _inspect(out, job, seed, method, target, source, hashes, result, expert_route, assignment=None, answer=None):
    model = X650Model("tilt")
    case, scene = read(out/"case.json"), read(out/"scene.json")
    geometry = None
    if assignment is not None:
        geometry = entry_bank.preflight(model, case, scene, target, assignment)
        check_l1._match("independent initialization", result,
                        dict(initialization=entry_bank.VERSION, geometry=geometry))
        if any(out.glob("boundary_*.json")) or len(result["entries"]) != 1:
            raise ValueError("Unexpected prefix in isolated trial")
    elif "initialization" in result:
        raise ValueError("Unexpected direct initialization")
    arm, home = _setup(job, seed, out, case, scene, model, geometry)
    top = job in stage.TOP
    names = [case["target"]] if top else plan.targets(case)
    entries = result["entries"]
    if not 0 <= len(entries) <= (target or len(names)):
        raise ValueError("Wrong number of observations")
    if len(list(out.glob("input_*.npz"))) != len(entries):
        raise ValueError("Unexpected observation file count")
    if result["scene_evidence"] != high.evidence(out, job, seed, "geometry"):
        raise ValueError("Inconsistent scene evidence")
    if method:
        for key in ("case.json", "scene.json"):
            if digest(out/key) != digest(source/key):
                raise ValueError("Different work orders for identical inputs")
    data = {} if top else stage.load_packet(out/"states.npz")
    ticks = len(data.get("t", ()))
    cursor, previous = 0, home if top or geometry else plan.start(case, scene)
    outcome, passed, failure = None, None, None
    for i, name in enumerate(names):
        if geometry and i+1 != target:
            continue
        view, before = home, 0
        if geometry:
            view = np.asarray(geometry["view_m"])
        elif not top:
            access = plan.access(case, scene, i, previous)
            cursor = _side_route(data, cursor, i, access)
            if access is not None and side_score.access_failed(case, data, cursor-1):
                outcome = "expert_access_failed"
                break
            view = plan.station(case, scene, i)
            for prefix in stage.observation_prefix(case, view):
                cursor = _side_route(data, cursor, i, prefix)
                view = prefix.tcp[-1]
                before += len(prefix)
        j = 0 if geometry else i
        if len(entries) <= j:
            raise ValueError("Missing planned observation")
        entry = entries[j]
        path = out/f"input_{i+1}.npz"
        packet = stage.load_packet(path, entry["sha256"])
        check = stage.check_packet(model, packet, case, scene, name, arm, view)
        if geometry:
            check = entry_bank.check_wall(check, case, scene, packet)
        check_l1._match("entry", entry, dict(index=i+1, name=name, tick=cursor, check=check))
        if int(packet["tick"]) != cursor:
            raise ValueError("Unexpected exposure tick")
        if not check["qualified"]:
            outcome = "invalid_expert_view"
            break
        if method:
            frozen = stage.load_packet(source/path.name, hashes[i])
            mismatch = stage.match(frozen, packet)
            check_l1._match("paired input", entry, dict(
                source_sha256=hashes[i], mismatch=mismatch,
                rgb_equal=bool(np.array_equal(frozen["rgb"], packet["rgb"]))))
            if mismatch:
                outcome = "different_start"
                break
            if i+1 == target:
                _replay_action(out, model, method, frozen, case, scene, i, before, top,
                               bool(geometry), answer, cursor, data)
                score = (_replay_isolated(out, case, scene, data, i, packet) if geometry
                         else _replay_score(out, case, scene, data))
                check_l1._match("physical judge", result["physical_judge"], score)
                passed = score["stages"]["grasp"] if geometry else stage.stage_verdict(case, i, score)
                outcome = "scored" if passed is not None else "unscored"
                if passed is not True:
                    failure = read(out/"decision.json").get("refusal") or score["outcome"]
                if top and score["outcome"] != "no_grasp":
                    ticks = delivery.TICKS
                break
        if geometry or i+1 == len(names):
            outcome = "prepared"
            break
        route = stage.expert_transfer(model, case, scene, view, i, expert_route)
        if before+np.count_nonzero(route.phases == "pick") > 18*stage.HZ:
            outcome = "expert_pick_time_budget"
            break
        cursor = _side_route(data, cursor, i, route)
        previous = route.tcp[-1]
        boundary = side_score.score(case, scene, {k:v[:cursor] for k,v in data.items()}, at_boundary=True)
        check_l1._match("expert boundary", read(out/f"boundary_{i+1}.json"), boundary)
        if not side_score.boundary_passed(case, boundary):
            outcome = "expert_prefix_failed"
            break
    measured = outcome in ("scored", "unscored")
    if (len(entries) != (1 if geometry else i if outcome == "expert_access_failed" else i+1)
            or measured != (out/"decision.json").is_file() or (not measured and cursor != ticks)
            or result["outcome"] != outcome or result["grasped"] is not passed):
        raise ValueError("Inconsistent grasp-stage termination")
    check_l1._nmpc(out, "arc_nmpc", result, ticks)
    return dict(method=method, job=job, seed=seed, target=target, outcome=outcome,
                grasped=passed, failure=failure, entries=entries, targets=names)


def expert_folder(root, key, plan_data):
    """Read unchanged flights in place. Their original exit receipts stay intact."""
    prior = plan_data.get("reuse")
    if prior and key in prior["receipts"]:
        root = Path(prior["root"])
        if (digest(root/"plan.json") != prior["plan_sha256"]
                or digest(root/"expert"/key/"exit.json") != prior["receipts"][key]):
            raise ValueError("Changed source for inherited expert input")
    return root/"expert"/key


def inspect_flight(root, cell, plan_data):
    group, job, seed = cell
    key = f"{job}-{seed}"
    out = expert_folder(root, key, plan_data) if group == "expert" else root/group/key
    receipt = read(out/"exit.json")
    if (receipt["returncode"] != 0 or receipt["plan_sha256"] != digest(out.parent.parent/"plan.json")
            or (out/"failure.txt").exists() or receipt["files"] != evidence_files(out)):
        raise ValueError("Worker failed or evidence changed")
    result = read(out/"result.json")
    physics_device.verify(result, physics_device.planned(plan_data))
    ros_control.verify(out, plan_data.get("transport", "direct"))
    method, target, source, hashes = worker_args(plan_data, cell)
    check_l1._match("flight", result, dict(job=job, seed=seed, stage="grasp", rule=qa.RULE,
        engine="isaac_lab_physx", controller="arc_nmpc", method=stage.METHODS.get(method),
        target=target, retries=0, nmpc=dict(interface="native", solver="acados", failures=0)))
    with missions.mesh_receiver(), high.scene(job, "geometry"):
        row = _inspect(out, job, seed, method, target, source, hashes, result, plan_data.get("expert_route"),
                       assignment_for(plan_data, cell, target), answer_for(plan_data, cell, target))
        return dict(row, evidence_dir=str(out), inherited=out.parent.parent != root)


def answer_for(plan, cell, target):
    group, job, seed = cell
    method = group.split("-",1)[0]
    if method not in stage.RGB_METHODS:
        return None
    key = f"{job}-{seed}-{target}"
    answer = plan["answers"][key]
    if method == "segmented":
        return dict(answer,segmentation=plan["segments"][key])
    return answer


def assignment_for(plan_data, cell, target):
    _, job, seed = cell
    choices = plan_data.get("wall_starts", {}).get(f"{job}-{seed}")
    if choices is None:
        return None
    if type(target) is not int or not 1 <= target <= len(choices):
        raise ValueError("Missing independent wall target")
    return choices[target-1]


def worker_args(plan_data, cell):
    group, job, seed = cell
    if list(cell) not in plan_data["cells"]:
        raise ValueError("Unknown flight")
    if group == "expert":
        return None, None, None, None
    method, index = group.split("-")
    key = f"{job}-{seed}"
    if method == "expert":
        if plan_data["mode"] != "prepare" or not assignment_for(plan_data, cell, int(index)):
            raise ValueError("Unexpected independent preparation cell")
        return None, int(index), None, None
    source = (Path(plan_data["input"])/f"expert-{index}"/key
              if key in plan_data.get("wall_starts", {}) else expert_folder(Path(plan_data["input"]), key, plan_data))
    return method, int(index), source, plan_data["hashes"][key]
