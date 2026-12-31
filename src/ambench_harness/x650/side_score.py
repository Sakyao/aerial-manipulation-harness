"""Read-only scoring of a continuous horizontal work order from 120 Hz telemetry."""
import numpy as np
from scipy.spatial.transform import Rotation

from ..unified import missions
from . import high_score, side_plan as plan, workcell
from .flight import HZ


def access_failed(case, data, tick):
    """Termination only. No state or suggested action is passed to the policy."""
    return (case["job"] == "K3" and
            data["SlidingDoor"][tick][1] - missions.DOOR_ORIGIN[1] < missions.MIN_OPEN)


def boundary_passed(case, partial):
    if case["job"] == "I3":
        return bool(partial["stages"]["old_retreat"])
    return partial["outcome"] == "cycle_pending"


def path_key(path):
    return path.rsplit("/", 1)[-1]


def _center(report, target, pose):
    return pose[:, :3] + Rotation.from_quat(pose[:, 3:]).apply(report["anchors"][target])


def _orchard(case, report, data, end, delivered):
    """Use the same 10 mm end-of-cycle and prior-delivery rules as the benchmark."""
    changed, outside, peak = [], [], {}
    for name in case["protected_fruit"]:
        center = _center(report, name, data[path_key(name)][:end])
        error = np.linalg.norm(center-report["objects"][name], axis=1)
        peak[name] = float(error.max())
        if error[-1] > .010:
            changed.append(name)
    order = missions.order_for(case)
    for name in delivered:
        pose = data[path_key(name)][end-1]
        point = workcell.measured_center(report, name, pose)
        relative = Rotation.from_quat(pose[3:]) * missions.rotation(report["rotations"][name]).inv()
        extent = np.abs(relative.as_matrix()) @ (np.array(report["sizes"][name])/2)
        vertices = report.get("support_vertices", {}).get(name)
        clearance = missions.receiver_clearance(case, point, order.destination, relative,
                                                extent, vertices, order.half_side)
        bottom = missions.support_height(point, relative, extent, vertices)
        if clearance < 0 or abs(bottom-order.destination[2]) > .016:
            outside.append(name)
    return dict(protected_fruit_moved=changed, peak_displacement_m=peak, displaced_targets=outside)


def _validate(case, report, data, *, max_cycles=None):
    limit = len(plan.targets(case)) if max_cycles is None else max_cycles
    if case["job"] in ("A2", "A3"):
        for name in plan.targets(case):
            missions.receiver_vertices(case, report.get("support_vertices", {}).get(name))
    t = data["t"]
    n = len(t)
    if (t.shape != (n,) or n < 2 or not np.allclose(t, np.arange(n)/HZ, rtol=0, atol=1.e-8)
            or data["fingers"].shape != (n, 2) or not np.isfinite(data["fingers"]).all()):
        raise ValueError("Expected synchronized 120 Hz trajectory")
    poses = ["tcp", "base"] + [path_key(name) for name in report["objects"]]
    if case["job"] == "K3":
        poses.append("SlidingDoor")
    for key in poses:
        a = data[key]
        if (a.shape != (n, 7) or not np.isfinite(a).all()
                or not np.allclose(np.linalg.norm(a[:, 3:], axis=1), 1., rtol=0, atol=1e-4)):
            raise ValueError(f"Invalid XYZ and XYZW for {key}")
    if (data["cycle"].shape != (n,) or data["phase"].shape != (n,)
            or data["cycle"][0] != 0 or data["cycle"][-1] >= limit
            or not np.isin(np.diff(data["cycle"]), [0, 1]).all()):
        raise ValueError("Out-of-order cycles")


def score(case, report, data, *, at_boundary=False, refusal=None, independent_orders=False):
    _validate(case, report, data)
    job = case["job"]
    if independent_orders and job != "A3":
        raise ValueError("Independent orders require the continuous multi-pick judge")
    if job.startswith("I"):
        scored = high_score.evaluate(case, data["t"], data["tcp"], data["fingers"],
                            data.get("new_lamp"), data.get("old_lamp"))
        if refusal is not None:
            if scored["success"]:
                raise ValueError("Refusal after a completed exchange")
            scored.update(outcome="no_grasp", detail=refusal)
        return scored
    cycles, pre, delivered = [], {}, []
    names = plan.targets(case)
    failure = None
    for index, name in enumerate(names):
        ids = np.flatnonzero(data["cycle"] == index)
        if not len(ids):
            if independent_orders:
                failure = failure or "decision_stopped"
                break
            if at_boundary:
                failure = "cycle_pending"
                break
            raise ValueError("Missing required cycle")
        phase = data["phase"][ids]
        before = "access" if job == "K3" else "return" if index else None
        start = np.count_nonzero(phase == before) if before else 0
        if before and (not start or not np.all(phase[:start] == before)
                       or start/HZ > case[before+"_budget_s"]):
            raise ValueError("Invalid or missing prerequisite")
        pick = ids[start:]
        if job == "K3":
            travel = data["SlidingDoor"][:, 1] - missions.DOOR_ORIGIN[1]
            pre = dict(initial_open_m=float(travel[0]), opening_m=float(travel[start-1]),
                       peak_open_m=float(travel.max()), access_ticks=int(start))
            if abs(pre["initial_open_m"] - case["initial_open_m"]) > .005:
                raise ValueError("Invalid door reset")
            if pre["opening_m"] < missions.MIN_OPEN:
                failure = "door_not_open"
                break
        if len(pick) < 2:
            raise ValueError("Missing transfer trajectory")
        if job.startswith("A"):
            point = workcell.measured_center(report, name, data[path_key(name)][pick[0]])
            if np.linalg.norm(point-report["objects"][name]) > .01:
                failure = "invalid_reference_already_detached"
                break
        trace = np.column_stack((np.arange(len(pick))/HZ, data[path_key(name)][pick],
                                 data["tcp"][pick], data["fingers"][pick]))
        trial = workcell.score(dict(case, target=name), report, trace, phase[start:].tolist(),
                               side_entry=True)
        if refusal is not None and index == data["cycle"][-1]:
            if trial["stages"]["grasp"] or set(phase[start:]) != {"pick"}:
                raise ValueError("Refusal after a grasp attempt")
            trial.update(outcome="no_grasp", detail=refusal)
        trial.update(target=name, start_tick=int(pick[0]), stop_tick=int(pick[-1])+1)
        if trial["success"]:
            delivered.append(name)
        if job.startswith("A"):
            orchard = _orchard(case, report, data, ids[-1]+1, delivered)
            trial.update(orchard)
            if orchard["protected_fruit_moved"]:
                trial.update(success=False, outcome="protected_fruit_moved")
            if orchard["displaced_targets"]:
                trial.update(success=False, outcome="prior_fruit_outside_bin")
                delivered = [item for item in delivered if item not in orchard["displaced_targets"]]
        cycles.append(trial)
        if not trial["success"]:
            # Scoring may measure each later order. No missing delivery is erased.
            failure = failure or trial["outcome"]
            if not independent_orders:
                break
    return dict(success=failure is None and len(delivered) == len(names),
                outcome=failure or "delivery_success", access=pre, cycles=cycles,
                required=len(names), delivered=delivered, grasps=sum(r["stages"]["grasp"] for r in cycles))
