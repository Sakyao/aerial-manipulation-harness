"""Native L1 scenes and offline scoring of continuous X650 observations."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ..unified import HZ, missions, scene
from .lift import SIZE
from .model import X650Model


JOBS = ("K1", "A1", "I1")
ROOT = Path(__file__).resolve().parents[3]


def make_case(seed=101, job="I1"):
    if job not in JOBS:
        raise ValueError("Expected an L1 job (K1, A1 or I1)")
    case, = missions.suite(dict(mission="work_order", jobs=[job], seeds=[seed]))
    return case


def _check_case(case, report=None):
    job = case["job"]
    if (job not in JOBS or case["mode"] != "native"
            or case["target"] != "/World/" + missions.JOBS[job][1]):
        raise ValueError("Expected a native L1 work order")
    if report is not None and (report["seed"] != case["seed"] or case["target"] not in report["objects"]):
        raise ValueError("Expected a matching L1 case and scene")


def root_position(report, target):
    """Initial USD rigid-body origin, subtracting the rotated benchmark landmark offset."""
    orientation = missions.rotation(report["rotations"][target])
    return np.asarray(report["objects"][target]) - orientation.apply(report["anchors"][target])


def measured_center(report, target, pose):
    """benchmark landmark from a live Isaac Lab root pose (XYZ, xyzw)."""
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1.) > 1.e-4:
        raise ValueError("Expected a finite root XYZ and unit xyzw quaternion")
    return pose[:3] + Rotation.from_quat(pose[3:]).apply(report["anchors"][target])


def compose(case, output_dir):
    """Build the same per-seed USD and manifest used by the native work order."""
    _check_case(case)
    return compose_native(case, output_dir)


def compose_native(case, output_dir):
    """Resolve local assets for either vertical or side-entry benchmark work orders."""
    if case["mode"] != "native" or case["job"] not in missions.JOBS:
        raise ValueError("Expected a native benchmark work order")
    root = Path(output_dir).resolve()
    path = root / (case["scene"] + ".usda")
    air = Path(os.environ.get("AIRVLA_ROOT", ROOT / "benchmarks/air_vla")).expanduser()
    objects = Path(os.environ.get("AMBENCH_OBJECTS",
                                   ROOT / "benchmarks/ambench/source/ambench/ambench/assets/objects")).expanduser()
    cache = Path(os.environ.get("AMBENCH_ASSET_CACHE", Path.home() / "ambench_assets")).expanduser()
    # Only resolve files the selected scene actually references. I1 needs no external props.
    report = scene.compose(path, case, air, objects, cache, lambda p: str(p.resolve(strict=True)))
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path, report


def add_scene(cfg, sim_utils, case, output_dir, *, prepared=None):
    """Reference the selected native scene before creating InteractiveScene."""
    from isaaclab.assets import RigidObjectCfg
    from pxr import UsdGeom

    path, report = compose(case, output_dir) if prepared is None else prepared
    _check_case(case, report)
    stage = sim_utils.get_current_stage()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    target = case["target"]
    if stage.GetPrimAtPath(target) or not world.GetReferences().AddReference(str(path), "/World"):
        raise RuntimeError(f"Cannot add the {case['job']} scene at /World: {path}")
    if not stage.GetPrimAtPath(target):
        raise RuntimeError(f"Missing dynamic target {target}")
    # The USD already owns shape, mass, collision and pose. No actor spawner or
    # post-reset position writes. Isaac Lab 3 expects xyzw, benchmark stores wxyz.
    quat = np.roll(report["rotations"][target], -1)
    cfg.stock = RigidObjectCfg(prim_path=target, spawn=None,
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(root_position(report, target).tolist()),
                                                  rot=tuple(quat.tolist())))
    return report


def score(case, report, trace, phases, *, expected_ticks=None, side_entry=False):
    """Replay measured states through the benchmark judge, without issuing commands.

    One row per 120 Hz physics tick: t, target root XYZ + xyzw, pad midpoint TCP
    XYZ + xyzw, measured left and right finger travel. Time starts after
    settling. Supply expected_ticks from the planned schedule to detect a
    truncated final hold even when enough frames remain for physical success.
    """
    from ..unified.transfer import TransferTrial
    from .search import calibrated_hand

    class ObservedTransfer(TransferTrial):
        def _advance_phase(self, phase):
            # The X650 has already executed its own trajectory.
            self.phase = phase

    a = _observations(case, report, trace, phases, side_entry=side_entry)
    if expected_ticks is not None and len(a) != expected_ticks:
        raise ValueError(f"Expected {expected_ticks} scheduled physics ticks, received {len(a)}")
    ordered = ("pick", "carry", "lower", "open", "retreat")

    trial = ObservedTransfer(dict(case=case, method="geometry", output=".", reference=".", duration=18.))
    trial.start_task({}, report)
    # As in TransferTrial, width is summed *joint travel*. Both stops and
    # measurements omit the same 1.4 mm residual gap. The finger front is
    # 18 mm ahead of the X650 pad midpoint in tool +X.
    trial.adapter = SimpleNamespace(gripper=calibrated_hand(X650Model("tilt")))
    # StationTrial.point converts each root to the visible landmark exactly once.
    poses = a[:, [1, 2, 3, 7, 4, 5, 6]]
    tools = a[:, [8, 9, 10, 14, 11, 12, 13]]
    widths = a[:, 15] + a[:, 16]
    trial.initial = {"poses": {case["target"]: poses[0]}}
    for i, phase in enumerate(phases):
        if phase != trial.phase:
            # benchmark scores the last state of the previous phase at each boundary.
            trial._finish_lift(float(a[i-1, 0]))
        # Same budget cutoffs as TransferTrial.update. Never score past timeout.
        limit = (trial.request["duration"] if phase == "pick"
                 else trial.carry_start + case["carry_budget_s"])
        if a[i, 0] >= limit - 1e-9:
            trial.outcome = phase + "_timeout"
            break
        pose = poses[i, :3], poses[i, 3:]
        trial.current_point = trial.point(*pose)
        trial._score_pose(float(a[i, 0]), pose, tools[i], float(widths[i]))
    last = trial.phase
    if trial.outcome is None:
        if last == "retreat":
            trial._finish_lift(float(a[-1, 0]))
        elif last == "pick" and not trial.judge.stages["grasp"]:
            trial.outcome = "extraction_not_held"
        else:
            trial.outcome = last + "_incomplete"
    judge = trial.judge
    stages = dict(judge.stages)
    reached = ordered[:ordered.index(last)+1]
    if stages["grasp"] and "carry" in reached and stages["transport"] is None:
        stages["transport"] = False
    if stages["transport"] and "open" in reached and stages["release"] is None:
        stages["release"] = False
    stages["place"] = judge.placed if stages["transport"] and "lower" in reached else None
    stages["retreat"] = trial.success if trial.eligible_starts.get("retreat") else None
    return dict(success=trial.success, outcome=trial.outcome, stages=stages,
                eligible_starts=trial.eligible_starts, last_phase=last,
                max_extraction_m=trial.max_lift, continuous_hold_s=trial.max_hold,
                clearance_m=judge.clearance, disturbed_on_retreat=judge.disturbed,
                dropped_in_transit=judge.lost, final_stock_m=trial.current_point.tolist())


def _observations(case, report, trace, phases, *, side_entry=False):
    a = np.asarray(trace, dtype=float)
    if (a.ndim != 2 or a.shape[1] != 17 or len(a) != len(phases) or len(a) < 2
            or not np.isfinite(a).all()
            or not np.allclose(a[:, 0], np.arange(len(a))/HZ, rtol=0, atol=1e-6)):
        raise ValueError("Expected consecutive 120 Hz object root, TCP and finger observations")
    ordered = ("pick", "carry", "lower", "open", "retreat")
    sequence = tuple(phase for i, phase in enumerate(phases) if i == 0 or phase != phases[i-1])
    if sequence != ordered[:len(sequence)]:
        raise ValueError(f"Missing or out-of-order phases: {sequence}")
    for start in (4, 11):
        if not np.allclose(np.linalg.norm(a[:, start:start+4], axis=1), 1., rtol=0, atol=1e-4):
            raise ValueError("Expected unit xyzw quaternions")
    if side_entry:
        job = case["job"]
        if (job not in ("K2", "K3", "A2", "A3") or case["mode"] != "native"
                or case["target"] not in report["objects"] or report["seed"] != case["seed"]
                or case["task"] != missions.JOBS[job][1]
                or case["target"] not in case.get("targets", ["/World/" + case["task"]])):
            raise ValueError("Expected a native side-entry work order and matching target")
    else:
        _check_case(case, report)
    return a


def audit(case, report, trace, phases):
    """Independent I1 consistency diagnostics. No controller or benchmark score inputs.

    Compare the two measured pad faces to the nominal 45 mm stock width.
    Near-contact geometry cannot establish actual contact force. The gap
    and drift limits are specific to the X650 slow lift, not benchmark thresholds.
    """
    from .search import calibrated_hand

    if case["job"] != "I1":
        raise ValueError("The stock geometry audit only applies to I1")
    a = _observations(case, report, trace, phases)
    phase = np.asarray(phases)
    stock, tcp = Rotation.from_quat(a[:, 4:8]), Rotation.from_quat(a[:, 11:15])
    target = case["target"]
    initial_delta = a[0, 1:4] - report["objects"][target]
    nominal = missions.rotation(report["rotations"][target])
    angle = float((nominal.inv() * stock[0]).magnitude())
    settled = np.array(case["layout"]["stock"][:3]) + [0., 0., SIZE[2]/2]
    initial_valid = bool(np.linalg.norm(initial_delta) <= .010 and angle <= .04)
    hand = calibrated_hand(X650Model("tilt"))
    gap = a[:, 15] + a[:, 16] + hand.aperture(-1.)
    rel = tcp.inv().apply(a[:, 1:4] - a[:, 8:11])
    rot = tcp.inv() * stock
    # Project the box onto the measured closing axis, in TCP coordinates.
    projected = np.abs(rot.as_matrix()[:, 1]) @ np.asarray(SIZE)
    off_center = rel[:, 1] - (a[:, 15] - a[:, 16])/2
    face_error = np.abs(off_center) + np.abs(gap - projected)/2
    height = a[:, 3] - a[0, 3]
    risen = np.flatnonzero((phase == "pick") & (height > .003))
    pick_end = np.count_nonzero(phase == "pick")
    n = HZ//2 + 1
    first = int(risen[0]) if len(risen) else None
    windows = {}

    def check(name, indices, *, lifted=False):
        if len(indices) == 0:
            windows[name] = dict(observed=False, consistent=False)
            return False
        # Compare every window to the same pre-lift grasp, including phase boundaries.
        i = first if first is not None else indices[0]
        drift = np.linalg.norm(rel[indices] - rel[i], axis=1)
        turn = (rot[i].inv() * rot[indices]).magnitude()
        checks = dict(gap_matches=bool(np.max(np.abs(gap[indices]-SIZE[1])) <= .004),
                      faces_aligned=bool(face_error[indices].max() <= .005),
                      pad_overlap=bool(np.max(np.abs(rel[indices, 0])) < SIZE[2]/2 + hand.front
                                       and np.max(np.abs(rel[indices, 2])) < SIZE[0]/2 + .0093),
                      relative_pose_stable=bool(drift.max() <= .005 and turn.max() <= .04))
        if lifted:
            checks["extracted"] = bool(height[indices].min() >= .10)
        windows[name] = dict(observed=True, consistent=all(checks.values()), **checks,
            start_s=float(a[indices[0], 0]), end_s=float(a[indices[-1], 0]), samples=len(indices),
            min_gap_mm=float(gap[indices].min()*1000), max_gap_mm=float(gap[indices].max()*1000),
            min_lift_mm=float(height[indices].min()*1000),
            max_face_error_mm=float(face_error[indices].max()*1000),
            max_relative_drift_mm=float(drift.max()*1000), max_relative_turn_rad=float(turn.max()))
        return windows[name]["consistent"]

    before = check("before_lift", np.arange(first-n, first) if first is not None and first >= n else [])
    rise = check("lifting", np.arange(first, pick_end) if first is not None else [])
    after = check("after_lift", np.arange(pick_end-n, pick_end) if pick_end >= n else [], lifted=True)
    carry = check("carry", np.flatnonzero(phase == "carry"), lifted=True)
    lower = check("lower", np.flatnonzero(phase == "lower"))
    step = float(np.linalg.norm(np.diff(a[:, 1:4], axis=0), axis=1).max())
    return dict(initial_valid=initial_valid, initial_delta_m=initial_delta.tolist(),
                settled_position_error_mm=float(1000*np.linalg.norm(a[0, 1:4]-settled)),
                initial_angle_rad=angle, windows=windows, max_stock_step_mm=step*1000,
                grasp_consistent=before and rise and after, transport_consistent=carry and lower,
                audit_passed=initial_valid and before and rise and after and carry and lower and step <= .02)
