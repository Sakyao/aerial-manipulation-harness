"""Offline replay of a level-one directory or a batch containing JOB-<seed> directories.

Run python -m ambench_harness.x650.check_l1 ROOT [--seed 101 102 ...] [--video].
Use --legacy-flat-k1 only for archives made before the K1 lid search.
Exit status describes reproducibility, independently of the task and audit verdicts.
"""
import argparse
from functools import partial
import json
from pathlib import Path
import re
import subprocess
from zipfile import BadZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from . import cloud_execution, cloud_grasp, delivery, l1, observation_v4, rgbd, workcell
from .delivery import ARM, BOUNDS, FPS, HZ, PHASES, TICKS, VIEW_TICK
from .model import X650Model
from .observation import POLICY, alignment_error, evaluate, view_allowed


def _match(label, recorded, expected):
    """Compare replayed fields, preserving the distinction between false, zero and null."""
    if isinstance(expected, (np.ndarray, np.generic)):
        expected = expected.tolist()
    if isinstance(expected, dict) and isinstance(recorded, dict):
        for key, value in expected.items():
            if key not in recorded:
                raise ValueError(f"{label}.{key} missing")
            _match(f"{label}.{key}", recorded[key], value)
        return
    if isinstance(expected, (tuple, list)) and isinstance(recorded, list) and len(recorded) == len(expected):
        for index, value in enumerate(expected):
            _match(f"{label}[{index}]", recorded[index], value)
        return
    if isinstance(expected, float) and type(recorded) in (float, int):
        if np.isclose(recorded, expected, rtol=1e-7, atol=1e-6):
            return
    elif type(recorded) is type(expected) and recorded == expected:
        return
    raise ValueError(f"{label}: recorded {recorded!r}, replayed {expected!r}")


def _csv(path, header, rows=TICKS):
    with path.open() as stream:
        if stream.readline().lstrip("# ").strip() != header:
            raise ValueError(f"{path.name}: unexpected columns")
        try:
            a = np.loadtxt(stream, delimiter=",", ndmin=2)
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error
    shape = rows, len(header.split(","))
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{path.name}: expected finite {shape} samples, got {a.shape}")
    return a


def _timeline(name, actual, expected, tolerance=1e-6):
    if actual.shape != expected.shape:
        raise ValueError(f"{name}: expected {expected.shape}, got {actual.shape}")
    bad = np.argwhere(~np.isclose(actual, expected, atol=tolerance, rtol=0.))
    if len(bad):
        index = tuple(map(int, bad[0]))
        raise ValueError(f"{name} at {index}: recorded {actual[index]}, expected {expected[index]}")


def _nmpc(out, controller, result, ticks):
    """One successful solve per physics step, including the one-second settling interval."""
    path = out / "nmpc.csv"
    if controller != "arc_nmpc":
        if path.exists() or "nmpc" in result:
            raise ValueError("Unexpected NMPC data for a linear controller")
        return {}
    _match("result.json.ticks", result.get("ticks", 0), ticks)
    n = HZ + ticks
    tick, status, duration = _csv(path, "tick,status,solve_ns", n).T
    _timeline("nmpc.csv tick", tick, np.arange(n), 0.)
    _timeline("nmpc.csv status", status, np.zeros(n), 0.)
    if np.any((duration <= 0) | (duration != np.floor(duration))):
        raise ValueError("nmpc.csv: solve_ns must contain positive integer nanoseconds")
    ms = duration * 1.e-6
    stats = dict(solves=n, failures=0, mean_ms=float(ms.mean()),
                 p95_ms=float(np.percentile(ms, 95)), p99_ms=float(np.percentile(ms, 99)))
    _match("result.json.nmpc", result["nmpc"], stats)
    return dict(nmpc=stats)


def _ros(out, result, t, targets, velocities, yaw, grip):
    """Check both sides of the optional ROS reference stream without loading ROS."""
    header = "t,ref_x,ref_y,ref_z,ref_vx,ref_vy,ref_vz,ref_yaw,ref_j1,ref_j2,ref_j3,ref_finger"
    plan, received = out / "ros_plan.csv", out / "ros_received.csv"
    if "ros_reference_ticks" not in result:
        if plan.exists() or received.exists():
            raise ValueError("ROS files present without ros_reference_ticks")
        return {}
    _match("result.json.ros_reference_ticks", result["ros_reference_ticks"], TICKS)
    expected = np.column_stack((t, targets, velocities, yaw, np.tile(ARM, (TICKS, 1)), grip))
    sent = _csv(plan, header)
    got = _csv(received, header + ",seq,stamp")
    # Match the runtime exchange tolerance. Both files use full precision.
    _timeline(plan.name, sent, expected, 1e-9)
    _timeline(received.name, got[:, :12], expected, 1e-9)
    seq = got[:, 12]
    invalid = np.flatnonzero((seq < 0) | (seq != np.floor(seq)) | np.r_[False, np.diff(seq) <= 0])
    if len(invalid):
        raise ValueError(f"{received.name}: invalid or non-increasing seq at tick {invalid[0]}")
    _timeline("ros_received.csv stamp", got[:, 13], got[:, 0], 1e-8)
    _timeline("ros_received.csv stamp", got[:, 13], t, 1e-8)
    return dict(ros_reference_ticks=len(got))


def _video(out, count=TICKS):
    """Decode without resampling. Compare each original presentation timestamp to its tick."""
    from imageio_ffmpeg import get_ffmpeg_exe

    ticks = np.arange(0, count, HZ // FPS)
    saved = _csv(out / "video_ticks.csv", "physics_tick", len(ticks))
    _timeline("video_ticks.csv", saved, ticks[:, None], 0.)
    cmd = [get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-nostats", "-xerror", "-copyts",
           "-i", str(out / "overview.mp4"), "-map", "0:v:0", "-vf", "showinfo", "-f", "null", "-"]
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=180)
    base = re.search(r"config in time_base:\s*(\d+)/(\d+)", p.stderr)
    if p.returncode or not base:
        raise ValueError(f"overview.mp4: decoding failed: {p.stderr[-300:]}")
    frames = re.findall(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\b", p.stderr)
    _timeline("overview.mp4 frame numbers and PTS", np.asarray(frames, float).reshape(-1, 2),
              np.column_stack((np.arange(len(ticks)), ticks * int(base[2]) / (HZ * int(base[1])))))


def _profile(job, result, legacy_flat_k1):
    """Choose the algorithm by work order, never by the reported outcome."""
    if legacy_flat_k1 and job != "K1":
        raise ValueError("--legacy-flat-k1 is only valid for old K1 recordings")
    expected = "flat" if legacy_flat_k1 else {"I1": "flat", "A1": "curved", "K1": "lid"}[job]
    # Before surface_profile was recorded, I1 already used flat and A1 curved.
    if job == "K1" and not legacy_flat_k1 and result.get("surface_profile", "flat") == "flat":
        raise ValueError("K1 requires surface_profile=lid. Verify old records separately with --legacy-flat-k1")
    _match("result.json.surface_profile", result.get("surface_profile", expected), expected)
    return expected


def _settle(out, case, report, result):
    """Repeat the live preflight checks, respecting nonzero rigid-body anchors."""
    path = out / "settle.json"
    job, target = case["job"], case["target"]
    if job == "I1" and "surface_profile" not in result and not path.exists():
        return None  # Original I1 recordings predate the settling log.
    record = json.loads(path.read_text())
    expected = Rotation.from_quat(np.roll(report["rotations"][target], -1))
    for key in ("initial", "settled"):
        pose = np.asarray(record[key], dtype=float)
        center = workcell.measured_center(report, target, pose)
        shift = np.linalg.norm(center - report["objects"][target])
        turn = (Rotation.from_quat(pose[3:]).inv() * expected).magnitude()
        if (key == "initial" or job == "I1") and (shift > .010 or turn > .04):
            raise ValueError(f"settle.json: invalid {key} {job} pose")
    _match("settle.json", record, dict(displacement_m=shift, turn_rad=turn))
    return pose


def _check_tcp(model, states, flight):
    """Derive every TCP pose from the measured base and arm, independently of the references."""
    _timeline("flight.csv base quaternion norm", np.linalg.norm(flight[:, 5:9], axis=1),
              np.ones(len(flight)), 1e-4)
    base = Rotation.from_quat(flight[:, 5:9])
    # The TCP is fixed to the wrist. Finger and rotor tilt joints are on separate branches.
    local = np.stack([model.fk(arm=arm)["gripper_tcp_link"] for arm in flight[:, 9:12]])
    _timeline("states.csv TCP position", states[:, 8:11], flight[:, 2:5] + base.apply(local[:, :3, 3]))
    _timeline("states.csv TCP rotation", Rotation.from_quat(states[:, 11:15]).as_matrix(),
              base.as_matrix() @ local[:, :3, :3])


def _wrist(path):
    with np.load(path, allow_pickle=False) as saved:
        frame = {key: saved[key] for key in ("depth", "mask", "K", "camera_to_world", "frame")}
    mask, depth = frame["mask"], frame["depth"]
    if mask.shape != depth.shape or mask.dtype != bool or depth.ndim != 2:
        raise ValueError(f"{path.name}: malformed mask or depth")
    frame["frame"] = frame["frame"].item()
    if type(frame["frame"]) is not int or frame["frame"] < 1:
        raise ValueError(f"{path.name}: invalid camera frame")
    return frame


def _check_wrist_pose(name, model, frame, measured):
    state = measured[:3], Rotation.from_quat(measured[3:7]).as_matrix(), None, None, measured[7:10], None, None
    _timeline(f"{name} optical pose", frame["camera_to_world"], rgbd.wrist_pose(model, state), 1e-4)


def _viewpoint(out, model, home, result, wrist, failure, mode, profile, evaluate_frame):
    """Rebuild the view solely from the first rejection, including an unavailable view."""
    path, first = out / "viewpoint.json", out / "wrist_initial.npz"
    if path.exists() != first.exists():
        raise ValueError("Expected both viewpoint.json and wrist_initial.npz")
    if mode == "single":
        if path.exists() or "viewpoint_error" in result:
            raise ValueError("Unexpected viewpoint artifacts for a single observation")
        return None
    from .viewpoint import plan_view

    if not path.exists():
        if view_allowed(failure):
            try:
                plan_view(model, wrist, home, ARM, failure, profile=profile)
            except ValueError as error:
                if not str(error).startswith("geometry_search_viewpoint_"):
                    raise
                _match("result.json", result, dict(viewpoint_error=str(error)))
            else:
                raise ValueError("Missing viewpoint.json after a feasible change of view")
        elif "viewpoint_error" in result:
            raise ValueError("Unexpected viewpoint_error after a feasible first grasp")
        return None

    initial = _wrist(first)
    if initial["frame"] >= wrist["frame"] or initial["depth"].shape != wrist["depth"].shape:
        raise ValueError("Expected consecutive wrist observations in frame order")
    _timeline("wrist_initial.npz intrinsics", initial["K"], wrist["K"])
    first_profile, _, reason = evaluate_frame(model, initial)
    if not view_allowed(reason) or "viewpoint_error" in result:
        raise ValueError("Unexpected viewpoint.json without a first rejection and valid plan")
    plan = plan_view(model, initial, home, ARM, reason, profile=first_profile)
    record = json.loads(path.read_text())
    _match("viewpoint.json first rejection", record, dict(failure=reason))
    _match(path.name, record, dict(plan=plan, tick=VIEW_TICK))
    samples = []
    for key, size in (("base_xyz", 3), ("quat_xyzw", 4), ("arm", 3)):
        sample = np.asarray(record[key], float)
        if sample.shape != (size,) or not np.isfinite(sample).all():
            raise ValueError(f"viewpoint.json: invalid {key}")
        samples.append(sample)
    if abs(np.linalg.norm(samples[1]) - 1.) > 1.e-4:
        raise ValueError("viewpoint.json: expected unit quat_xyzw")
    measured = np.concatenate(samples)
    # A second rejection ends before the next command, leaving no CSV row at VIEW_TICK.
    _check_wrist_pose("wrist.npz", model, wrist, measured)
    return initial, plan, measured


def check_episode(out, *, video=False, legacy_flat_k1=False, point_region=False):
    """Return verified measurements or raise with the first inconsistent artifact."""
    out = Path(out)
    if (out / "failure.txt").exists():
        raise ValueError("failure.txt present, simulation did not finish cleanly")
    case = json.loads((out / "case.json").read_text())
    result = json.loads((out / "result.json").read_text())
    seed, job = case["seed"], case["job"]
    if type(seed) is not int or seed < 0 or (re.fullmatch(r"[IKA]1-\d+", out.name) and out.name != f"{job}-{seed}"):
        raise ValueError(f"case.json: invalid or mismatched seed {seed}")
    model = X650Model("tilt")
    native = workcell.make_case(seed, job)
    report = json.loads((out / (native["scene"] + ".json")).read_text())
    home = l1.start_position(model, native, report)
    native.update(platform="x650_tilt", arm_init_deg=np.rad2deg(ARM), reset_link="gripper_tcp_link",
                  base_init_m=home, finger_init_m=l1.OPEN)
    _match("case.json", case, native)
    _match("scene", report, dict(seed=seed, receiver=case["receiver"], destination=case["destination"]))
    policy = result.get("observation_policy", "legacy")
    measured = {v: k for k, v in cloud_grasp.POLICIES.items()}.get(policy)
    current = (POLICY, observation_v4.POLICY, *cloud_grasp.POLICIES.values())
    if policy not in ("legacy", "depth_evidence_v2", *current) or (legacy_flat_k1 and policy != "legacy"):
        raise ValueError("Unknown or incompatible observation policy")
    legacy = _profile(job, result, legacy_flat_k1) if policy == "legacy" else None
    evaluate_frame = (observation_v4.evaluate if policy == observation_v4.POLICY
                      else partial(evaluate, legacy_profile=legacy))
    profile = result.get("surface_profile", legacy)
    settled = _settle(out, case, report, result)
    slew = result.get("finger_slew_from", "measurement")
    limit = result.get("compensation_limit_n", 2.)
    controller = result.get("controller", "linear")
    mode = result.get("viewpoint_mode", "single")
    if measured:
        if mode != "single":
            raise ValueError("Unexpected second exposure for measured policy")
        evaluate_frame = cloud_execution.TopPolicy(home, measured).evaluate
    if mode not in ("single", "on_rejection") or (legacy and mode == "on_rejection" and (job != "K1" or profile != "lid")):
        raise ValueError("Unsupported observation mode")
    if (controller not in ("linear", "arc_nmpc") or slew not in ("reference", "measurement")
            or type(limit) not in (int, float) or not np.isfinite(limit) or limit <= 0):
        raise ValueError("Invalid controller profile")
    interface = result.get("nmpc", {}).get("interface", "python") if controller == "arc_nmpc" else "linear"
    if interface not in (("native", "python") if controller == "arc_nmpc" else ("linear",)):
        raise ValueError("Unsupported solver interface")
    fast = result.get("fast_control", False)
    if type(fast) is not bool or (fast and interface != "native"):
        raise ValueError("fast_control must be Boolean and requires the native ARC solver when enabled")
    offset = result.get("carry_offset_m", 0.)
    if (type(offset) not in (int, float) or offset not in (0., .08)
            or offset and (policy not in current or "ros_reference_ticks" in result)):
        raise ValueError("Invalid transport intervention")
    info = dict(seed=seed, job=job, surface_profile=profile, settle_checked=settled is not None, carry_offset_m=offset,
                solver_interface=interface, observation_policy=policy, fast_control=fast,
                finger_slew_from=slew, compensation_limit_n=limit, controller=controller, viewpoint_mode=mode)
    wrist = _wrist(out / "wrist.npz")
    if point_region:
        # The caller verifies model receipts, seed pixels and every generated mask.
        if legacy_flat_k1 or policy != observation_v4.POLICY or result.get("edition") != "x650-point-l1-v1":
            raise ValueError("Expected an independent RGB-point evaluation")
        method, perception = "point_region_geometry", "wrist_rgb_point_and_axial_depth"
    elif measured:
        method, perception = measured, cloud_execution.PERCEPTION
    else:
        method, perception = "geometry", "wrist_axial_depth_and_instance_mask"
    _match("result.json", result, dict(platform="x650_tilt", engine="isaac_lab_physx", job=job,
           method=method, perception=perception, retries=0, hz=HZ,
           seed=seed, frame=wrist["frame"], mask_pixels=int(wrist["mask"].sum()),
           wrist_intrinsic=wrist["K"], wrist_to_world=wrist["camera_to_world"]))
    first = out / "wrist_initial.npz"
    previous = _wrist(first) if first.exists() and not legacy else None
    computed, grasp, failure = evaluate_frame(model, wrist, previous=previous)
    _match("result.json.surface_profile", profile, computed)
    view = _viewpoint(out, model, home, result, wrist, failure, mode, profile, evaluate_frame)
    if not legacy:
        _match("result.json", result, dict(observation_count=2 if view else 1))
        if view and grasp is not None:
            failure = alignment_error(model, view[1], grasp)
            if failure is not None:
                grasp = None
    info["viewpoint_tick"] = VIEW_TICK if view else None
    count = TICKS if grasp is not None else (VIEW_TICK if view else 0)
    info.update(_nmpc(out, controller, result, count))
    if grasp is None:
        replay = dict(success=False, outcome="no_grasp", detail=failure,
                      stages=dict(grasp=False, transport=None, release=None, place=None, retreat=None))
        _match("result.json", result, replay)
        files = ("grasp.json", "ros_plan.csv", "ros_received.csv")
        if not view:
            files += ("states.csv", "flight.csv", "overview.mp4", "video_ticks.csv")
        if "ros_reference_ticks" in result or any((out / name).exists() for name in files):
            raise ValueError("no_grasp with unexpected execution artifacts")
        if not view:
            return dict(**info, outcome="no_grasp", success=False, stages=result["stages"],
                        audit_passed=None, video="not_recorded")
    else:
        if policy == "depth_evidence_v2" and view:
            # v2 did not serialize the extent discrepancy. The current fit and
            # extent gate have already been recomputed from both raw frames.
            grasp["diagnostics"]["evidence"].pop("extent_error_m", None)
        _match("grasp.json", json.loads((out / "grasp.json").read_text()), grasp)

    a = _csv(out / "states.csv", "t,x,y,z,qx,qy,qz,qw,tcp_x,tcp_y,tcp_z,tcp_qx,tcp_qy,tcp_qz,tcp_qw,left,right", count)
    b = _csv(out / "flight.csv", "t,phase,base_x,base_y,base_z,qx,qy,qz,qw,j1,j2,j3,tilt0,tilt1,tilt2,tilt3,"
             "ref_x,ref_y,ref_z,ref_yaw,ref_grip,skid_z,thrust0,thrust1,thrust2,thrust3,fz,mx,my", count)
    trajectory = delivery.trajectory(model, home, ARM, grasp, case["destination"],
                                     view=view[1] if view else None, carry_offset_m=offset)
    t, phase, targets, velocities, yaw, grip = (column[:count] for column in trajectory)
    trace_path = out / "control_inputs.npz"
    if trace_path.exists() or (not legacy and "timing" in result):
        from .control_replay import validate_trace
        with np.load(trace_path, allow_pickle=False) as recorded:
            trace = recorded["data"]
        validate_trace(out, trace, count)
        _timeline("control_inputs reference velocity", trace[HZ:, 35:38], velocities)
        _timeline("control_inputs settling reference", trace[:HZ, 27:],
                  np.tile(np.r_[home, 0., ARM, l1.OPEN, np.zeros(3)], (HZ, 1)))
    _timeline("states.csv time", a[:, 0], t)
    _timeline("flight.csv time", b[:, 0], t)
    _timeline("flight.csv phase", b[:, 1], phase, 0.)
    _timeline("flight.csv references", b[:, 16:21], np.column_stack((targets, yaw, grip)))
    if np.any(np.abs(b[:, -3:]) > np.array([limit, limit/2, limit/2]) + 1.e-8):
        raise ValueError("flight.csv exceeds the reported compensation limits")
    ros = _ros(out, result, t, targets, velocities, yaw, grip)
    if view:
        initial, _, measured = view
        _check_wrist_pose("wrist_initial.npz", model, initial, b[0, 2:12])
        if grasp is not None:
            boundary = b[VIEW_TICK, 2:12]
            _timeline("viewpoint.json base_xyz", measured[:3], boundary[:3])
            _timeline("viewpoint.json arm", measured[7:], boundary[7:])
            _timeline("viewpoint.json quat_xyzw", Rotation.from_quat(measured[3:7]).as_matrix(),
                      Rotation.from_quat(boundary[3:7]).as_matrix())
    else:
        _check_wrist_pose("wrist.npz", model, wrist, b[0, 2:12])
    if settled is not None:
        _timeline("settle.json settled position vs states.csv", settled[:3], a[0, 1:4])
        _timeline("settle.json settled rotation vs states.csv", Rotation.from_quat(settled[3:]).as_matrix(),
                  Rotation.from_quat(a[0, 4:8]).as_matrix())
    _check_tcp(model, a, b)
    # Recover the exact physics clock after checking both CSV time columns.
    a[:, 0] = t
    phases = [PHASES[i] for i in phase]
    if grasp is None:
        workcell._observations(case, report, a, phases)
        starts = {"pick": 0.}
    else:
        starts = dict(zip(PHASES, (0., *BOUNDS)))
        replay = workcell.score(case, report, a, phases, expected_ticks=TICKS)
        if job == "I1":
            replay["audit"] = workcell.audit(case, report, a, phases)
        else:
            from .l1_diagnostics import metrics
            replay["diagnostics"] = metrics(case, report, a, phases)
    recorded = result["video_frames"] != 0
    if not isinstance(result["phase_start_s"], dict) or result["phase_start_s"].keys() != starts.keys():
        raise ValueError("result.json: unexpected phase_start_s")
    replay.update(seconds=count/HZ, ticks=count, phase_start_s=starts,
                  video_frames=len(range(0, count, HZ // FPS)) if recorded else 0, video_fps=FPS if recorded else None,
                  min_skid_z_m=float(b[:, 21].min()),
                  max_stock_step_m=float(np.linalg.norm(np.diff(a[:, 1:4], axis=0), axis=1).max()))
    _match("result.json", result, replay)
    if recorded and video:
        _video(out, count)
    elif video and any((out / name).exists() for name in ("overview.mp4", "video_ticks.csv")):
        raise ValueError("unexpected video files for unrecorded episode")
    video_status = ("verified" if video else "unchecked") if recorded else "not_recorded"
    return dict(**info, outcome=replay["outcome"], success=replay["success"], stages=replay["stages"],
                audit_passed=replay.get("audit", {}).get("audit_passed"), video=video_status, **ros)


def check(root, *, seeds=None, video=False, legacy_flat_k1=False):
    """Check every discovered seed. Supply seeds to detect unstarted or extra episodes."""
    root = Path(root)
    episodes, errors = [], []
    paths = sorted(p for p in root.glob("[IKA]1-*") if p.is_dir()) or [root]
    if paths != [root] and (root / "failure.txt").exists():
        errors.append("Batch failure.txt present")
    for path in paths:
        try:
            episodes.append(check_episode(path, video=video, legacy_flat_k1=legacy_flat_k1))
        except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError, BadZipFile,
                EOFError, subprocess.TimeoutExpired) as error:
            errors.append(f"{path.name}: {error}")
    actual = sorted(row["seed"] for row in episodes)
    if len({row["job"] for row in episodes}) > 1:
        errors.append("Expected a single L1 job per batch")
    if len({(e["controller"], e["solver_interface"], e["fast_control"], e["finger_slew_from"],
             e["compensation_limit_n"]) for e in episodes}) > 1:
        errors.append("Controller settings differ between episodes")
    if len({e.get("carry_offset_m", 0.) for e in episodes}) > 1:
        errors.append("Transport intervention differs between episodes")
    if len({(e["viewpoint_mode"], e["observation_policy"]) for e in episodes}) > 1:
        errors.append("Viewpoint settings differ between episodes")
    if seeds is not None and sorted(seeds) != actual:
        errors.append(f"Expected seeds {sorted(seeds)}, verified {actual}")
    return dict(verified=not errors, episodes=episodes, errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, nargs="+", help="Expected complete set of seeds")
    parser.add_argument("--video", action="store_true", help="Decode and verify all recorded videos")
    parser.add_argument("--legacy-flat-k1", action="store_true", help="Only verify old K1 flat-search records")
    args = parser.parse_args()
    report = check(args.root, seeds=args.seed, video=args.video, legacy_flat_k1=args.legacy_flat_k1)
    print(json.dumps(report, indent=2))
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
