"""Audit side trials without running Isaac. Report task failure separately from invalid evidence."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..unified import missions
from . import check_l1, side_plan as plan, side_policy, side_score, side_trial, workcell
from .delivery import FPS, HZ
from .model import X650Model

_match = check_l1._match
_timeline = check_l1._timeline


def _raw(path):
    return json.loads(path.read_text())


def _check_scene(case, report, out):
    base = side_trial.make_case(case["job"], case["seed"])
    if "arm_init_deg" in base:
        del base["arm_init_deg"]
    _match("case.json", case, base)
    if case["job"].startswith("I"):
        _match("scene.json", report, base)
    else:
        _match("scene.json", report, dict(seed=case["seed"], receiver=case["receiver"],
                                          destination=case["destination"]))
        for key, xyz in case["layout"].items():
            path = "/World/"+key
            init = np.array(xyz[:3], float)
            if case["job"].startswith("K"):
                init[2] += report["sizes"][path][2]/2 + .002
            _timeline("authored centre", np.array(report["objects"][path]), init)
    settled = _raw(out/"settle.json")
    for path, initial in report["objects"].items():
        key = side_score.path_key(path)
        pose = np.asarray(settled["initial"][key])
        p = pose[:3] if case["job"].startswith("I") else workcell.measured_center(report, path, pose)
        _timeline("initial "+key, p, np.asarray(initial), .005)
    return settled


def _command_values(recorded, choice, replayed):
    """Pin floating-point roundoff before ceil(duration * Hz), never change a tick.

    Re-estimate the choice from the exposure first. An x86/ARM difference of
    one ulp can make ceil(258.00000000000006) add a step to a 140 mm pull.
    A nonlinear contour fit also varies slightly across math libraries.
    Require agreement to 10 nm / 10 nrad and then use the sent coordinates.
    Never use a saved trajectory as the reference or adjust the tick count.
    """
    _match("observations.json", recorded, {choice: replayed})
    result = dict(replayed)
    for name in ("tcp" if choice == "reframe" else "center", "yaw"):
        sent = np.asarray(recorded[choice][name], dtype=float)
        predicted = np.asarray(replayed[name], dtype=float)
        if (sent.shape != predicted.shape or not np.isfinite(sent).all()
                or not np.allclose(sent, predicted, atol=1e-8, rtol=0.)):
            raise ValueError(f"Unreproducible {choice}.{name}")
        result[name] = float(sent) if sent.ndim == 0 else sent
    return result


def _verify_route(model, case, report, data, out, selector, current):
    """Rebuild from public tools or the explicit nominal expert, depending on the recorded arm."""
    observations = _raw(out/"observations.json")
    expected, exposure, decisions = [], [], []
    previous = plan.start(case, report)
    refusal = None
    tick = 0
    ids = data["cycle"]

    def move(route):
        nonlocal tick
        expected.append(route)
        tick += len(route)

    def observe(index, name, second):
        nonlocal tick
        seq = len(exposure)
        if seq >= len(observations):
            raise ValueError("Missing observation")
        record = observations[seq]
        if not current:
            tick = record["tick"]
        if not 0 <= tick < len(ids) or ids[tick] != index:
            raise ValueError("Camera timestamp outside cycle")
        file = out / (f"wrist_{index+1}" + ("_second" if second else "") + ".npz")
        frame = check_l1._wrist(file)
        check_l1._check_wrist_pose(file.name, model, frame, np.r_[data["base"][tick], data["arm"][tick]])
        extra = dict(tick=int(tick), target=name, mask_pixels=int(frame["mask"].sum()))
        _match("observations.json", record, extra)
        exposure.append(extra)
        decisions.append(dict(extra))
        return frame, decisions[-1]

    def command(choice, replayed):
        return _command_values(observations[len(exposure)-1], choice, replayed)

    for index, name in enumerate(plan.targets(case)[:int(ids[-1])+1]):
        if not current:
            if index < len(observations):
                observe(index, name, False)
                refusal = observations[index].get("refusal")
            continue
        pre = plan.access(case, report, index, previous)
        if pre is not None:
            move(pre)
            if side_score.access_failed(case, data, tick-1):
                break
        previous, refusal = side_policy.cycle(model, case, report, index, selector, move, observe,
                                              replay_command=command)
        if refusal:
            break
    if current:
        for k, (recorded, rebuilt) in enumerate(zip(observations, decisions)):
            if set(recorded) != set(rebuilt):
                raise ValueError("Unexpected observation fields")
            _match("observations.json", recorded, rebuilt)
            if "decision" in rebuilt and selector not in side_policy.cloud_grasp.POLICIES:
                index = int(ids[rebuilt["tick"]])
                estimate = np.asarray(rebuilt["decision"]["center"])
                exposure[k]["selection_error_mm"] = float(1000*np.linalg.norm(
                    estimate-plan.nominal_pick(case, report, index)))
    if len(observations) != len(exposure) or len(list(out.glob("wrist_*.npz"))) != len(exposure):
        raise ValueError("Unexpected wrist exposure")
    if current:
        for field, key in (("phase", "phases"), ("segment", "segments")):
            if not np.array_equal(data[field], np.concatenate([getattr(p, key) for p in expected])):
                raise ValueError(f"Unexpected {field} sequence")
        _timeline("TCP references", data["reference"],
                  np.vstack([np.column_stack((p.tcp, p.grip)) for p in expected]), 2.e-6)
        _timeline("Velocity references", data["velocity"], np.vstack([p.velocity for p in expected]), 2.e-6)
        if "heading" in data:
            offset, _ = plan.posture(model)
            _timeline("yaw references", data["heading"], np.concatenate([p.heading for p in expected]))
            _timeline("base velocity references", data["base_velocity"],
                      np.vstack([p.base(offset)[1] for p in expected]))
        elif selector == "adaptive" or selector in side_policy.cloud_grasp.POLICIES:
            raise ValueError("Missing adaptive heading")
    return exposure, refusal


def _continuous(data, model):
    count = len(data["t"])
    for k, width in (("reference", 4), ("velocity", 3), ("tilt", 4),
                     ("thrust", 4), ("arm", 3), ("compensation", 3)):
        if data[k].shape != (count, width) or not np.isfinite(data[k]).all():
            raise ValueError(f"Malformed {k}")
    # FK is independent of the controller's recorded goals.
    states, flight = np.zeros((count, 17)), np.zeros((count, 16))
    states[:, 8:15] = data["tcp"]
    flight[:, 2:9], flight[:, 9:12] = data["base"], data["arm"]
    check_l1._check_tcp(model, states, flight)

    def peak_step(key):
        return float(np.max(np.linalg.norm(np.diff(data[key][:, :3], axis=0), axis=1)))
    tcp, base = peak_step("tcp"), peak_step("base")
    if max(tcp, base) > .020:
        raise ValueError("Robot step larger than 20 mm at 120 Hz")
    drift = np.linalg.norm(data["reference"][:, :3]-data["tcp"][:, :3], axis=1)
    rot = Rotation.from_quat(data["tcp"][:, 3:])
    if "heading" in data:
        rot = Rotation.from_euler("z", data["heading"][:, None]).inv() * rot
    angle = rot.magnitude()
    if np.max(np.linalg.norm(data["velocity"], axis=1)) > .15001:
        raise ValueError("Unexpectedly fast translational reference")
    return dict(max_tcp_step_mm=tcp*1000, max_base_step_mm=base*1000,
                max_reference_step_mm=1000*peak_step("reference"),
                rms_tcp_error_mm=float(1000*np.sqrt(np.mean(drift**2))),
                peak_tcp_error_mm=float(drift.max()*1000),
                peak_tool_angle_deg=float(np.rad2deg(angle.max())))


def check(out, *, video=False, historical=False):
    out = Path(out)
    if (out/"failure.txt").exists():
        raise ValueError("Simulator setup or runtime error")
    case, report, result = [_raw(out/(name+".json")) for name in ("case", "scene", "result")]
    model = X650Model("tilt")
    offset, arm = plan.posture(model)
    settled = _check_scene(case, report, out)
    _match("case.json", case, dict(arm_init_deg=np.rad2deg(arm), finger_init_m=plan.OPEN,
          platform="x650_tilt", base_init_m=plan.start(case, report)-offset, reset_link="gripper_tcp_link"))
    selector = result["method"].removesuffix("_side_expert")
    if selector not in side_policy.SELECTORS:
        raise ValueError("Unknown selector")
    fast = result.get("fast_control", False)
    jitter = result.get("station_jitter", False)
    if type(fast) is not bool or (fast and result["nmpc"]["interface"] != "native"):
        raise ValueError("Invalid control mode")
    if (type(jitter) is not bool or jitter != case.get("station_jitter", False)
            or jitter and not case["job"].startswith("I")):
        raise ValueError("Unexpected camera station mode")
    current = result.get("route_version") == plan.VERSION
    if not current and not historical:
        raise ValueError("Use --historical for score-only replay of an older development route")
    with np.load(out/"states.npz", allow_pickle=False) as raw:
        data = dict(raw)
    count = len(data["t"])
    side_score._validate(case, report, data)
    evidence = _continuous(data, model)
    for key, pose in settled["settled"].items():
        _timeline("first "+key, data[key][0], np.asarray(pose))
    observed, refusal = _verify_route(model, case, report, data, out, selector, current)
    score = side_score.score(case, report, data, refusal=refusal)
    _match("result.json", result, dict(score, job=case["job"], seed=case["seed"], hz=HZ,
            platform="x650_tilt", engine="isaac_lab_physx", controller="arc_nmpc", retries=0, ticks=count,
            seconds=count/HZ, method=selector+"_side_expert", task_version=case.get("version", missions.PROTOCOL),
            perception=side_policy.perception(selector)))
    check_l1._nmpc(out, result["controller"], result, count)
    recorded = (out/"overview.mp4").is_file()
    if not recorded and (video or (out/"video_ticks.csv").is_file()):
        raise ValueError("Missing continuous video")
    _match("result.json", result, dict(video_frames=len(range(0, count, HZ//FPS)) if recorded else 0,
                                     video_fps=FPS if recorded else None))
    if recorded:
        check_l1._video(out, count)
    return dict(job=case["job"], seed=case["seed"], selector=selector, fast_control=fast, station_jitter=jitter,
        seconds=count/HZ, task_version=result["task_version"], route_version=result.get("route_version"),
        planned_targets=len(plan.targets(case)), replayed_reference=current, observations=observed,
        video="verified" if recorded else "not_recorded", video_frames=result["video_frames"],
        nmpc=result["nmpc"], **evidence, score=score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--video", action="store_true", help="Require video for every episode")
    parser.add_argument("--historical", action="store_true", help="Allow score-only audit of previous routes")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows, errors = [], []
    for folder in args.folders:
        try:
            rows.append(dict(directory=folder.name, **check(folder, video=args.video, historical=args.historical)))
        except (OSError, KeyError, ValueError, IndexError, TypeError) as exc:
            errors.append(dict(directory=folder.name, detail=str(exc)))
    summary = json.dumps(dict(episodes=rows, errors=errors), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(summary+"\n")
    else:
        print(summary)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
