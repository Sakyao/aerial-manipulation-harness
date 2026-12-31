"""Expert-only calibration and independent starts for horizontal fruit walls.

A sample is a simultaneous measured displacement in the wall frame (+X in,
+Y along the wall, +Z up). Never rotate with fruit yaw, fit independently by
axis, or condition on what happened after the exposure. The tested policy
does not receive this module's records.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import expert_view as qa, rgbd, side_clearance, side_plan
from .model import X650Model
from .targets import base_for_pad_center

VERSION = "x650-wall-keyframes-1"
FRAME = "wall_xyz_measured_tcp_minus_landmark"
WALL_JOBS = ("A2", "A3")


def _measured_tcp(model, packet):
    hand = model.fk(arm=packet["arm"])["gripper_tcp_link"]
    return packet["base_position"] + packet["base_rotation"] @ hand[:3, 3]


def extract(model, case, scene, trace, entry, packet):
    """Use the first exposure. A final exposure need not have a later control row."""
    from . import grasp_stage as stage

    i, tick, name = entry["index"]-1, entry["tick"], entry["name"]
    if (not case.get("inspection_lanes") or i < 0 or side_plan.targets(case)[i] != name
            or int(packet["tick"]) != tick or not 0 < tick <= len(trace["t"])
            or trace["cycle"][tick-1] != i or trace["segment"][tick-1] != "expert_settle"):
        raise ValueError("Not the settled wall exposure")
    prefix = stage.observation_prefix(case, side_plan.station(case, scene, i))
    view = prefix[-1].tcp[-1]
    check = stage.check_packet(model, packet, case, scene, name, side_plan.posture(model)[1], view)
    if check["reasons"] != entry["check"]["reasons"] or check["qualified"] != entry["check"]["qualified"]:
        raise ValueError("Changed expert admission")
    if not check["qualified"]:
        return None
    tcp = _measured_tcp(model, packet)
    if tick < len(trace["t"]) and (
            trace["cycle"][tick] != i or trace["segment"][tick] not in ("align", "align_yaw")
            or not np.allclose(trace["tcp"][tick, :3], tcp, atol=1.e-6, rtol=0.)):
        raise ValueError("Exposure does not precede alignment")
    if np.linalg.norm(packet["landmark"]-scene["objects"][name]) > .01:
        raise ValueError("Fruit already detached at exposure")
    return dict(job=case["job"], seed=case["seed"], index=i+1, name=name, tick=tick,
                packet_sha256=entry["sha256"], relative_m=np.round(tcp-packet["landmark"], 9).tolist(),
                arm_rad=packet["arm"].tolist(), rotation=packet["base_rotation"].tolist(),
                velocity_m_s=packet["velocity"].tolist(), angular_rad_s=packet["angular_velocity"].tolist())


def collect(flights, source_hash):
    """Consume audited expert rows, keeping every missing and rejected position."""
    from .grasp_stage import load_packet
    from .grasp_stage_audit import read

    model = X650Model("tilt")
    samples, excluded = [], []
    for row in sorted(flights, key=lambda r:(r["seed"], r["job"])):
        if row["job"] not in WALL_JOBS or row["method"] is not None or row["target"] is not None:
            raise ValueError("Expected pre-registered wall expert flights")
        path = Path(row["evidence_dir"])
        case, scene = read(path/"case.json"), read(path/"scene.json")
        files = read(path/"exit.json")["files"]
        trace = load_packet(path/"states.npz", files["states.npz"])
        names = side_plan.targets(case)
        if (case["job"], case["seed"], names) != (row["job"], row["seed"], row["targets"]):
            raise ValueError("Calibration order mismatch")
        for i, name in enumerate(names, 1):
            key = dict(job=row["job"], seed=row["seed"], index=i, name=name)
            if i > len(row["entries"]):
                excluded.append(dict(key, reasons=["not_reached"]))
                continue
            e = row["entries"][i-1]
            file = f"input_{i}.npz"
            if (e["index"], e["name"], e["sha256"]) != (i, name, files[file]):
                raise ValueError("Wrong calibration packet")
            packet = load_packet(path/file, e["sha256"])
            sample = extract(model, case, scene, trace, e, packet)
            if sample is None:
                excluded.append(dict(key, reasons=e["check"]["reasons"]))
            else:
                samples.append(sample)
    bank = dict(version=VERSION, rule=qa.RULE, frame=FRAME, plan_sha256=source_hash,
                planned=len(samples)+len(excluded), samples=samples, excluded=excluded)
    validate(bank)
    return bank


def validate(bank):
    samples, excluded = bank["samples"], bank["excluded"]
    if (bank["version"] != VERSION or bank["rule"] != qa.RULE or bank["frame"] != FRAME
            or not samples or bank["planned"] != len(samples)+len(excluded)):
        raise ValueError("Empty or incompatible wall calibration")
    keys = {(r["job"], r["seed"], r["index"]) for r in samples+excluded}
    if len(keys) != bank["planned"]:
        raise ValueError("Duplicate calibration target")
    for s in samples:
        vec = np.asarray(s["relative_m"], float)
        if (s["job"] not in WALL_JOBS or type(s["seed"]) is not int or s["seed"] < 0
                or vec.shape != (3,) or not np.isfinite(vec).all() or vec[0] >= 0.
                or np.shape(s["velocity_m_s"]) != (3,) or np.shape(s["angular_rad_s"]) != (3,)
                or np.shape(s["arm_rad"]) != (3,) or np.shape(s["rotation"]) != (3, 3)
                or np.linalg.norm(s["velocity_m_s"]) > .05 or np.linalg.norm(s["angular_rad_s"]) > .1):
            raise ValueError("Invalid measured wall offset")
    json.dumps(bank, allow_nan=False)


def assignments(bank, orders, replica=0):
    """One draw per identity, before rendering. Never draw from the same scene seed."""
    validate(bank)
    if type(replica) is not int or replica < 0:
        raise ValueError("Expected a nonnegative start replica")
    result = {}
    for (job, seed), names in orders.items():
        if job not in WALL_JOBS:
            continue
        pool = [s for s in bank["samples"] if s["seed"] != seed]
        if not pool:
            raise ValueError("No calibration sample independent of the test seed")
        rows = []
        for name in names:
            tag = f"{VERSION}/{seed}/{name}".encode()
            start = int.from_bytes(sha256(tag).digest()[:8], "big")
            sample = pool[(start+replica) % len(pool)]
            rows.append(dict(name=name, sample_sha256=sample["packet_sha256"],
                             relative_m=sample["relative_m"]))
        result[f"{job}-{seed}"] = rows
    if not result:
        raise ValueError("No fruit wall in the requested jobs")
    return result


def position(model, case, scene, index, assignment):
    """Reset an open horizontal wrist with an undisturbed wall. No stored velocities."""
    name = assignment["name"]
    if (not case.get("inspection_lanes") or not 1 <= index <= len(case["targets"])
            or case["targets"][index-1] != name or case["seed"] != scene["seed"]):
        raise ValueError("Independent target does not match the wall")
    view = np.asarray(scene["objects"][name], float) + assignment["relative_m"]
    base = base_for_pad_center(model, view, yaw=0., arm=side_plan.posture(model)[1])
    return view, base


def check_wall(check, case, scene, packet):
    """The whole initial wall, including unselected and protected fruit, must remain in place."""
    from .workcell import measured_center

    reasons = list(check["reasons"])
    for name, actor in zip(sorted(scene["objects"]), packet["actors"], strict=True):
        if np.linalg.norm(measured_center(scene, name, actor)-scene["objects"][name]) > .01:
            reasons.append("disturbed_initial_wall")
            break
    return dict(check, qualified=not reasons, reasons=reasons)


def _bounds(model, case, scene, base, arm):
    """Conservative initial whole-robot vs fixture and fruit AABB separation."""
    stage = side_clearance._stage(dict(case, platform="x650_tilt"), scene)
    boxes = [shape.bounds() for shape in side_clearance._fixtures(stage, case, {})]
    for key, center in scene["objects"].items():
        points = np.asarray(scene["support_vertices"][key]) + center
        lo, hi = points.min(axis=0), points.max(axis=0)
        boxes.append(((lo+hi)/2, (hi-lo)/2))
    centers, half = (np.stack(v) for v in zip(*boxes))
    frames = model.fk(arm=arm, grip=side_plan.OPEN)
    robot = [shape.bounds() for shape in side_clearance._robot(model, frames)]
    body, extent = (np.stack(v) for v in zip(*robot))
    gaps = np.abs(body[:, None]+base-centers) - extent[:, None] - half
    return float(gaps.max(axis=2).min())


def preflight(model, case, scene, index, assignment):
    """One nominal station. Invalid geometry never initiates a new draw."""
    view, base = position(model, case, scene, index, assignment)
    arm = side_plan.posture(model)[1]
    camera = model.fk(arm=arm)["wrist_camera_optical_link"]
    name = assignment["name"]
    boxes = {}
    for key, center in scene["objects"].items():
        points = np.asarray(scene["support_vertices"][key]) + center
        q = (points-base-camera[:3, 3]) @ camera[:3, :3] @ rgbd.wrist_intrinsics().T
        if not np.isfinite(q).all() or np.min(q[:, 2]) <= .01:
            raise ValueError("Invalid fruit projection")
        pixel = q[:, :2]/q[:, 2:]
        boxes[key] = pixel.min(axis=0), pixel.max(axis=0)
    lo, hi = boxes.pop(name)
    border = float(min(lo.min(), rgbd.WRIST_SIZE-1-hi.max()))
    separation = float(min(np.maximum(lo-high, low-hi).max() for low, high in boxes.values()))
    gap = _bounds(model, case, scene, base, arm)
    if not (border >= qa.PLAN_INSET and separation > 0 and gap > qa.MAX_STATION_ERROR_M):
        raise ValueError(f"Invalid wall start: border={border}, image gap={separation}, clearance={gap}")
    return dict(view_m=view.tolist(), base_m=base.tolist(), predicted_margin_px=border,
                neighbor_gap_px=separation, initial_clearance_m=gap)
