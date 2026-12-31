"""Compare measured direct X650 L1 runs with 0 and +80 mm transport offsets.

python -m ambench_harness.x650.compare_carry ROOT --peer BEND --seed 201 202 203
Optional --gpu 0 --peer-gpu 1 are operator-supplied renderer labels. The PhysX
device field alone cannot identify the GPU that rendered the camera frames.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import carry_variant, check_l1, stage_trace
from .delivery import HZ, TICKS
from .observation import POLICY
from ..unified.stages import digest


START = round(carry_variant.START_S*HZ)
MID = round((carry_variant.START_S + carry_variant.END_S)*HZ/2)
ATOL = 1e-6  # same per-column numerical tolerance as check_l1._timeline
ALLOC = ",".join(f"{step}_{axis}" for step in ("raw", "corrected", "allocated")
                 for axis in ("fx", "fy", "fz", "mx", "my", "mz"))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _settings(info, result):
    if (info["observation_policy"] != POLICY or info["controller"] != "arc_nmpc"
            or "ros_reference_ticks" in result or not info["settle_checked"]):
        raise ValueError("Expected verified direct X650 L1 NMPC with the current observation policy")
    keys = ("observation_policy", "controller", "solver_interface", "finger_slew_from",
            "compensation_limit_n", "viewpoint_mode")
    fields = ("platform", "engine", "device", "method", "perception", "hz", "retries")
    settings = {k: info[k] for k in keys} | {k: result[k] for k in fields}
    for key in ("solver", "algorithm", "qp", "horizon_s", "horizon_steps"):
        settings[key] = result["nmpc"][key]
    return settings


def _camera(path, info):
    frames = ("wrist_initial", "wrist") if info["viewpoint_tick"] is not None else ("wrist",)
    result = []
    for name in frames:
        with np.load(path/(name+".npz"), allow_pickle=False) as source:
            a = {k: source[k] for k in ("K", "depth", "mask", "camera_to_world", "rgb")}
        if (a["depth"].shape != (384, 384) or a["rgb"].shape != (384, 384, 3)
                or a["K"].shape != (3, 3) or a["camera_to_world"].shape != (4, 4)
                or not np.isfinite(a["K"]).all() or not np.isfinite(a["camera_to_world"]).all()
                or (result and not np.array_equal(a["K"], result[0]["K"]))):
            raise ValueError(f"{path}: unexpected camera calibration")
        result.append(a)
    return result


def _compare_frames(left, right):
    if not np.array_equal(left[0]["K"], right[0]["K"]):
        raise ValueError("Mismatched camera intrinsics")
    paired = list(zip(left, right))
    same_count = len(left) == len(right)
    exact = {k: same_count and all(np.array_equal(a[k], b[k]) for a, b in paired)
             for k in ("depth", "mask", "camera_to_world", "rgb")}
    return dict(counts=[len(left), len(right)], exact=exact,
                mask_pixels_different=[int(np.count_nonzero(a["mask"] != b["mask"])) for a, b in paired],
                depth_pixels_different=[int(np.count_nonzero(a["depth"] != b["depth"])) for a, b in paired],
                policy_inputs_exact=all(exact[k] for k in ("depth", "mask", "camera_to_world")))


def _load(path, expected):
    # stage_trace.episode first calls check_l1.check_episode on the complete
    # archive, including nominal/modified references, camera FK and score.
    row = stage_trace.episode(path)
    info = row["verified"]
    if info["carry_offset_m"] != expected:
        raise ValueError(f"{path}: expected carry_offset_m={expected}")
    result = _read(path/"result.json")
    row.update(settings=_settings(info, result), frames=_camera(path, info),
               mass_kg=result["object_mass_kg"], dropped=result.get("dropped_in_transit"))
    for name in ("wrist.npz", "wrist_initial.npz", "allocation.csv", "control_inputs.npz"):
        if (path/name).is_file():
            row["sha256"][name] = digest(path/name)
    if info["outcome"] == "no_grasp":
        return row
    case = _read(path/"case.json")
    scene = _read(path/(case["scene"]+".json"))
    a, b = [np.loadtxt(path/name, delimiter=",", skiprows=1) for name in ("states.csv", "flight.csv")]
    # The root translation can differ from the benchmark landmark, particularly on A1.
    row["object"] = a[:, 1:4] + Rotation.from_quat(a[:, 4:8]).apply(scene["anchors"][case["target"]])
    row["states"], row["flight"] = a, b
    row["allocation"] = check_l1._csv(path/"allocation.csv", ALLOC, HZ+TICKS)[HZ:]
    row["velocity"] = np.gradient(b[:, 16:19], 1./HZ, axis=0)
    inputs = path/"control_inputs.npz"
    if inputs.is_file():
        with np.load(inputs, allow_pickle=False) as src:
            row["inputs"] = src["data"][HZ:]
    return row


def _difference(a, b):
    difference = np.abs(a-b)
    ticks = np.flatnonzero(np.any(difference != 0., axis=1))
    return dict(exact=not len(ticks), max_abs=float(difference.max()),
                first_different_tick=int(ticks[0]) if len(ticks) else None)


def _prefix(first, second):
    profiles = []
    for rec in (first, second):
        flight = rec["flight"]
        profile = dict(measured=np.c_[rec["states"], flight[:, :16], flight[:, 21]],
                       reference_xyz_yaw_grip=flight[:, 16:21], reconstructed_velocity=rec["velocity"],
                       thrust=flight[:, 22:26], bias=flight[:, 26:], wrench=rec["allocation"])
        if "inputs" in first and "inputs" in second:
            profile["controller_inputs"] = rec["inputs"]
        profiles.append(profile)
    errors = {k: _difference(a[:START], profiles[1][k][:START]) for k, a in profiles[0].items()}
    if all(group["exact"] for group in errors.values()):
        tag = "exact_logged"
    elif all(group["max_abs"] <= ATOL for group in errors.values()):
        tag = "within_tolerance_only"
    else:
        tag = "different"
    # State at 19.0 s precedes that tick's newly changed velocity command.
    boundary = [p["measured"][START:START+1] for p in profiles]
    return dict(status=tag, samples=START, groups=errors, state_at_start=_difference(*boundary),
                controller_inputs_recorded=["inputs" in r for r in (first, second)])


def _motion(first, second):
    """Validate the intervention against the *first run's* reference as well."""
    f, g = first["flight"], second["flight"]
    plan = (np.arange(TICKS)/HZ, f[:, 1], f[:, 16:19], first["velocity"], f[:, 19], f[:, 20])
    variant = carry_variant.apply(plan)
    expected = np.column_stack((variant[2], variant[4], variant[5]))
    command_error = _difference(expected, g[:, 16:21])
    command_error["velocity_max_abs_m_s"] = float(np.max(abs(variant[3]-second["velocity"])))
    idx = np.flatnonzero(f[:, 1] == 1)
    direction = f[idx[-1], 16:18] - f[idx[0], 16:18]
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)

    def lateral(x, y):
        # Positive means left of the baseline trajectory. Remove the measured
        # separation at the last state before the intervention command.
        projection = (y[:, :2] - x[:, :2]) @ normal * 1000.
        net = projection - projection[START]
        return dict(at_start_mm=float(projection[START]), midpoint_change_mm=float(net[MID]),
                    peak_change_mm=float(net[idx].max()), end_change_mm=float(net[idx[-1]]))

    return dict(command_error=command_error, left_normal_xy=normal.tolist(),
                reference=lateral(f[:, 16:19], g[:, 16:19]),
                tcp=lateral(first["states"][:, 8:11], second["states"][:, 8:11]),
                object=lateral(first["object"], second["object"]))


def _drift(row):
    if "transport_handoff" not in row["events"]:
        return None
    start = row["events"]["transport_handoff"]["tick"]
    end = row["segments"]["transport"]["command_stop_exclusive"]
    tool = row["states"][start:end, 8:15]
    relative = Rotation.from_quat(tool[:, 3:]).inv().apply(row["object"][start:end]-tool[:, :3])
    distance = 1000*np.linalg.norm(relative-relative[0], axis=1)
    return dict(max_mm=float(distance.max()), at_end_mm=float(distance[-1]),
                transport_passed=row["verified"]["stages"]["transport"])


def _outcome(row):
    info = row["verified"]
    return dict(path=row["path"], sha256=row["sha256"], outcome=info["outcome"],
                stages=info["stages"], success=info["success"], evidence=row["evidence"],
                dropped=row["dropped"],
                carry_offset_m=info["carry_offset_m"], relative_change=_drift(row))


def _pair(first, second):
    comparison = stage_trace.compare(first, second)
    if (first["verified"]["carry_offset_m"], second["verified"]["carry_offset_m"]) != (0., .08):
        raise ValueError("Expected nominal and +80 mm cases in this order")
    if (first["settings"] != second["settings"] or first["mass_kg"] != second["mass_kg"]
            or first["verified"]["surface_profile"] != second["verified"]["surface_profile"]):
        raise ValueError("Mismatched solver, controller, observation version, profile or mass")
    info = first["verified"]
    camera = _compare_frames(first["frames"], second["frames"])
    row = dict(job=info["job"], seed=info["seed"], surface_profile=info["surface_profile"],
               scene_sha256=first["scene_sha256"], camera=camera, mass_kg=first["mass_kg"],
               baseline=_outcome(first), variant=_outcome(second),
               handoffs={k: v for k, v in comparison["events"].items() if k.endswith("_handoff")},
               missing_from_baseline=comparison["only_second"], missing_from_variant=comparison["only_first"],
               prefix=dict(status="unavailable"), motion=None, matched_transport_start=False)
    if all("states" in record for record in (first, second)):
        row["prefix"] = _prefix(first, second)
        row["motion"] = _motion(first, second)
        err = row["motion"]["command_error"]
        row["matched_transport_start"] = (
            row["prefix"]["status"] == "exact_logged" and camera["policy_inputs_exact"]
            and row["prefix"]["state_at_start"]["exact"]
            and "transport_handoff" in row["handoffs"] and err["max_abs"] <= ATOL
            and err["velocity_max_abs_m_s"] <= ATOL)
    return row


def _range(values):
    if not values:
        return None
    return dict(n=len(values), minimum=min(values), median=float(np.median(values)), maximum=max(values))


def _scores(rows):
    return dict(n=len(rows), baseline=sum(r["baseline"]["success"] for r in rows),
                variant=sum(r["variant"]["success"] for r in rows),
                baseline_only=sum(r["baseline"]["success"] and not r["variant"]["success"] for r in rows),
                variant_only=sum(r["variant"]["success"] and not r["baseline"]["success"] for r in rows))


def _evidence_counts(rows, side):
    records = [r[side]["evidence"] for r in rows]
    return dict(conflicted=sum(bool(r["conflicts"]) for r in records),
                unconflicted_delivery=sum(r["unconflicted_delivery"] for r in records),
                videos_verified=sum(r["video"] == "verified" for r in records),
                videos_not_recorded=sum(r["video"] == "not_recorded" for r in records),
                successful_delivery_videos=[
                    dict(job=r["job"], seed=r["seed"], path=str(Path(r[side]["path"])/"overview.mp4"))
                    for r in rows if r[side]["evidence"]["successful_delivery_video"]])


def summarize(rows):
    matched = [r for r in rows if r["matched_transport_start"]]
    common = [r for r in rows if "transport_handoff" in r["handoffs"] and r["motion"]]
    return dict(all_orders=_scores(rows), prefix_counts=dict(Counter(r["prefix"]["status"] for r in rows)),
                evidence={side: _evidence_counts(rows, side) for side in ("baseline", "variant")},
                policy_inputs_exact=sum(r["camera"]["policy_inputs_exact"] for r in rows),
                rgb_exact=sum(r["camera"]["exact"]["rgb"] for r in rows),
                both_entered_transport=_scores(common),
                all_paired_transport_midpoint_change_mm={
                    k: _range([r["motion"][k]["midpoint_change_mm"] for r in common])
                    for k in ("reference", "tcp", "object")},
                all_paired_transport_max_relative_change_mm={
                    k: _range([r[k]["relative_change"]["max_mm"] for r in common])
                    for k in ("baseline", "variant")},
                matched_orders=_scores(matched),
                handoff_differences={
                    phase: {k: _range([r["handoffs"][phase][k] for r in rows if phase in r["handoffs"]])
                            for k in ("arm_max_abs_rad", "tcp_mm", "object_mm", "object_in_tcp_mm")}
                    for phase in ("transport_handoff", "place_handoff", "retreat_handoff")},
                matched_midpoint_change_mm={k: _range([r["motion"][k]["midpoint_change_mm"] for r in matched])
                                             for k in ("reference", "tcp", "object")},
                matched_max_relative_change_mm={k: _range([r[k]["relative_change"]["max_mm"] for r in matched])
                                                for k in ("baseline", "variant")})


def compare(root, *, peer, seeds=None, gpu=None, peer_gpu=None):
    paths = stage_trace._paths(root, seeds)
    others = stage_trace._paths(peer, seeds)
    if not paths or paths.keys() != others.keys():
        raise ValueError("Expected the same jobs and seeds in both batches")
    rows, settings, intrinsic = [], None, None
    for key, path in paths.items():
        original = _load(path, 0.)
        other = _load(others[key], carry_variant.OFFSET_M)
        if not rows:
            settings = original["settings"]
            intrinsic = original["frames"][0]["K"]
        if original["settings"] != settings or not np.array_equal(original["frames"][0]["K"], intrinsic):
            raise ValueError("Mixed configurations within batch")
        rows.append(_pair(original, other))
    return dict(mode="paired_recorded_transport", settings=settings, intrinsic=intrinsic.tolist(),
                renderer_gpu_labels=dict(source="operator", baseline=gpu, variant=peer_gpu),
                numerical_atol=ATOL, prefix_stop_exclusive_s=carry_variant.START_S,
                midpoint_s=MID/HZ, summary=summarize(rows), pairs=rows,
                interpretation="Descriptive paired measurements only. Exact refers to recorded columns, "
                "not simulator internal state. Velocity is reconstructed unless controller inputs exist. "
                "Scores retain the original verdicts. Video checks cover decoding, timestamps and logged ticks. "
                "Renderer, software build and unlogged state may differ. No causal claim.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--peer", type=Path, required=True)
    parser.add_argument("--seed", type=int, nargs="+", dest="seeds")
    parser.add_argument("--gpu")
    parser.add_argument("--peer-gpu")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
