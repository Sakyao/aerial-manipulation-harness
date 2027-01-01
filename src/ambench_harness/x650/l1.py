"""Run native level-one visual work orders in Isaac Lab with a floating X650."""
import argparse
import json
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

from .physics_device import DEFAULT as DEFAULT_PHYSICS_DEVICE
from . import cloud_execution, cloud_grasp, rgbd, workcell
from .delivery import ARM, VIEW_TICK, execute, no_grasp
from .flight import DT, HZ, DEFAULT_FORCE_LIMIT_N, DEFAULT_SLEW_REFERENCE, make_control
from .model import X650Model
from .mpc import LoadCompensation
from .targets import base_for_pad_center


OPEN = .031


def start_position(model, case, report):
    """Apply the benchmark sampled offset to the X650 pad midpoint for reset only."""
    tcp = report["objects"][case["target"]] + np.asarray(case["tool_offset_m"])
    return base_for_pad_center(model, tcp, yaw=0., arm=ARM)


def save_json(path, result):
    def encode(value):
        if isinstance(value, (np.generic, np.ndarray)):
            return value.tolist()
        raise TypeError(type(value).__name__)

    path.write_text(json.dumps(result, indent=2, allow_nan=False, default=encode) + "\n")


def control_options(job, slew_reference=None, force_limit=None, active_view=None):
    """One default for every job. Explicit overrides are separate ablations."""
    if job not in workcell.JOBS:
        raise ValueError("Unsupported L1 job")
    return (DEFAULT_SLEW_REFERENCE if slew_reference is None else slew_reference,
            DEFAULT_FORCE_LIMIT_N if force_limit is None else force_limit,
            True if active_view is None else active_view)


def run(plant, model, case, home, out, video, *, ros=False, slew_reference=None, force_limit=None,
        timing=False, active_view=None, arc_solver=None, carry_offset_m=0., observation_policy="stable",
        fast_control=False):
    if carry_offset_m not in (0., .08) or (carry_offset_m and ros):
        raise ValueError("Use the direct L1 runner for the 80 mm carry intervention")
    if ros and active_view:
        raise ValueError("The ROS transport probe requires a fixed single-view plan")
    if observation_policy in cloud_grasp.POLICIES and active_view:
        raise ValueError("Measured policies require one exposure")
    if ros or observation_policy in cloud_grasp.POLICIES:
        active_view = False
    slew_reference, force_limit, active_view = control_options(case["job"], slew_reference, force_limit, active_view)
    control = make_control(plant, model, LoadCompensation(DT, force_limit=force_limit),
                           slew_reference=slew_reference, arc_solver=arc_solver, fast_control=fast_control)
    if timing:
        control.trace_inputs = []
    try:
        result = _episode(plant, model, case, home, out, video, control, ros, timing, active_view,
                          carry_offset_m, observation_policy)
    finally:
        if control.nonlinear:
            info = control.controller.save(out)
    if timing:
        np.savez_compressed(out / "control_inputs.npz", data=np.asarray(control.trace_inputs))
    if control.nonlinear:
        result["nmpc"] = info
    result["fast_control"] = fast_control
    return result


def _episode(plant, model, case, home, out, video, control, ros, timing, active_view, carry_offset_m=0.,
             observation_policy="stable"):
    from PIL import Image
    measured = observation_policy in cloud_grasp.POLICIES
    if measured:
        if active_view:
            raise ValueError("Measured policies require one exposure")
        policy = cloud_execution.TopPolicy(home, observation_policy)
    elif observation_policy == "surface":
        from . import observation as policy
    elif observation_policy == "feedback":
        from . import feedback_observation as policy
    else:
        raise ValueError("Unknown observation policy")

    if video:
        rgbd.aim_overview(plant.scene)
    target, job = case["target"], case["job"]
    initial = plant.stock_pose()
    xyz = workcell.measured_center(plant.report, target, initial)
    expected = Rotation.from_quat(np.roll(plant.report["rotations"][target], -1))
    if (np.linalg.norm(xyz - plant.report["objects"][target]) > .010 or
            (Rotation.from_quat(initial[3:]).inv() * expected).magnitude() > .04):
        raise RuntimeError(f"Invalid initial {job} pose: {initial}")
    # A curved free body can roll while settling. Do not correct it or move the camera to follow it.
    for _ in range(HZ):
        control.step(plant.state(), home, 0., ARM, OPEN)
    pose = plant.stock_pose()
    xyz = workcell.measured_center(plant.report, target, pose)
    shift = np.linalg.norm(xyz - plant.report["objects"][target])
    turn = (Rotation.from_quat(pose[3:]).inv() * expected).magnitude()
    save_json(out / "settle.json", dict(initial=initial, settled=pose, displacement_m=shift, turn_rad=turn))
    if job == "I1" and (shift > .010 or turn > .04):
        raise RuntimeError(f"Invalid settled I1 stock pose: {pose}")
    if video:
        Image.fromarray(rgbd.overview_frame(plant.sim, plant.scene)).save(out / "overview.png")
    meta = dict(platform="x650_tilt", engine="isaac_lab_physx", seed=case["seed"], job=job,
                observation_policy=policy.POLICY,
                finger_slew_from="reference" if control.slew_reference else "measurement",
                compensation_limit_n=control.compensation.limits[0],
                method=observation_policy if measured else "geometry",
                perception=cloud_execution.PERCEPTION if measured else "wrist_axial_depth_and_instance_mask",
                retries=0, hz=HZ,
                viewpoint_mode="on_rejection" if active_view else "single", carry_offset_m=carry_offset_m,
                controller="arc_nmpc" if control.nonlinear else "linear")

    def observe(state, previous=None):
        frame = rgbd.snapshot(plant.sim, plant.scene, model, state, target=case["target"])
        np.savez_compressed(out / "wrist.npz", **frame)
        Image.fromarray(frame["rgb"]).save(out / "wrist.png")
        Image.fromarray(frame["mask"].astype("uint8") * 255).save(out / "mask.png")
        meta.update(mask_pixels=int(frame["mask"].sum()), frame=frame["frame"],
                    wrist_intrinsic=frame["K"], wrist_to_world=frame["camera_to_world"])
        print("X650", job, "observation", meta["mask_pixels"], flush=True)
        profile, grasp, error = policy.evaluate(model, frame, previous=previous)
        meta.update(surface_profile=profile, observation_count=1 if previous is None else 2)
        if error is None and previous is not None:
            error = policy.alignment_error(model, view, grasp)
        if error is not None:
            return frame, None, error
        save_json(out / "grasp.json", grasp)
        print("Geometry Search", grasp["center"], grasp["yaw"], grasp["width"], flush=True)
        return frame, grasp, None

    frame, grasp, failure = observe(plant.state())
    view = None
    if failure is not None:
        if not active_view or not policy.view_allowed(failure):
            return {**meta, **no_grasp(failure)}
        from .viewpoint import plan_view
        try:
            view = plan_view(model, frame, home, ARM, failure, profile=meta["surface_profile"])
        except ValueError as exc:
            if not str(exc).startswith("geometry_search_viewpoint_"):
                raise
            return {**meta, **no_grasp(failure), "viewpoint_error": str(exc)}
        for filename in ("wrist.npz", "wrist.png", "mask.png"):
            file = out / filename
            file.rename(out / (file.stem + "_initial" + file.suffix))

    def reobserve(state):
        save_json(out / "viewpoint.json", dict(failure=failure, plan=view, tick=VIEW_TICK,
                  base_xyz=state[0], quat_xyzw=Rotation.from_matrix(state[1]).as_quat(), arm=state[4]))
        return observe(state, previous=frame)[1:]

    result = execute(plant, control, case, home, grasp, out, video, ros=ros, timing=timing,
                     view=view, reobserve=reobserve, carry_offset_m=carry_offset_m)
    return {**meta, **result}


def orchard_batch(root, args):
    """Start a fresh seeded orchard for every fruit, reusing just the Kit cache."""
    import subprocess

    cache = (args.kit_root or root / "kit").resolve()
    for index, seed in enumerate(args.seed):
        out = root / f"A1-{seed}"
        cmd = [sys.executable, "-m", "ambench_harness.x650.l1", "--job", "A1",
               "--device", args.device, "--output", str(out), "--seed", str(seed), "--kit-root", str(cache),
               "--observation-policy", getattr(args, "observation_policy", "cloud"),
               "--compensation-limit-n", str(args.compensation_limit_n)]
        if args.video or (args.video_first and not index):
            cmd.append("--video")
        if getattr(args, "arc_solver", None):
            cmd.extend(["--arc-solver", str(args.arc_solver.resolve())])
        cmd.append("--slew-reference" if args.slew_reference else "--no-slew-reference")
        cmd.append("--active-view" if getattr(args, "active_view", False) else "--no-active-view")
        if getattr(args, "arc_native", False):
            cmd.append("--arc-native")
        if getattr(args, "fast_control", False):
            cmd.append("--fast-control")
        if getattr(args, "timing", False):
            cmd.append("--timing")
        if getattr(args, "carry_offset_m", 0.):
            cmd.extend(["--carry-offset-m", str(args.carry_offset_m)])
        subprocess.run(cmd, check=True)
        if (out / "failure.txt").exists() or not (out / "result.json").is_file():
            raise RuntimeError(f"A1-{seed} ended without a valid result")


def main(argv=None, *, trial=None, station=None, sensor_setup=None, case_factory=None, scene_adder=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", choices=workcell.JOBS, default="I1")
    parser.add_argument("--seed", type=int, nargs="+", default=[101])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default=DEFAULT_PHYSICS_DEVICE)
    parser.add_argument("--ros", action="store_true", help="Require matched ROS 2 commands at every delivery tick")
    parser.add_argument("--arc-solver", type=Path, help="Use the precompiled X650 acados solver at this path")
    parser.add_argument("--arc-native", action="store_true", help="Use native acados data transfer and warm start")
    parser.add_argument("--fast-control", action="store_true", help="Batch X650 control math with --arc-native")
    parser.add_argument("--active-view", action=argparse.BooleanOptionalAction,
                        help="All direct L1 jobs: allow one physical move and a new wrist observation before grasping")
    parser.add_argument("--observation-policy", choices=(*cloud_grasp.POLICIES, "surface", "feedback"), default="stable",
                        help="Use measured geometry. Surface fitting and feedback are controller diagnostics only.")
    parser.add_argument("--timing", action="store_true", help="Record per-tick controller, plant and ROS wall times")
    parser.add_argument("--carry-offset-m", type=float, choices=(0., .08), default=0.,
                        help="Optional matched transport experiment. Standard path is 0.")
    parser.add_argument("--slew-reference", action=argparse.BooleanOptionalAction,
                        help="Rate-limit finger targets from the previous command (default for all L1)")
    parser.add_argument("--compensation-limit-n", type=float, default=DEFAULT_FORCE_LIMIT_N,
                        help="Vertical disturbance observer limit in N (default 6). Motor limits are unchanged")
    record = parser.add_mutually_exclusive_group()
    record.add_argument("--video", action="store_true", help="Record all episodes")
    record.add_argument("--video-first", action="store_true", help="Record just the first seed")
    parser.add_argument("--kit-root", type=Path, help="Reuse a dedicated Kit cache between serial runs")
    args = parser.parse_args(argv)
    if (trial is not None or station is not None) and len(args.seed) != 1:
        parser.error("A staged trial needs a fresh single-seed process")
    if len(set(args.seed)) != len(args.seed) or min(args.seed) < 0:
        parser.error("Expected unique non-negative seeds")
    if args.fast_control and not args.arc_native:
        parser.error("--fast-control requires --arc-native")
    if args.arc_native and not args.arc_solver:
        parser.error("--arc-native requires --arc-solver DIR")
    if args.ros and args.carry_offset_m:
        parser.error("Carry intervention requires direct simulation")
    if args.observation_policy in cloud_grasp.POLICIES:
        if args.active_view:
            parser.error("Measured policies require one exposure")
        args.active_view = False
    if args.ros and args.active_view:
        parser.error("The ROS transport probe uses a fixed plan. Omit --active-view")
    if args.ros:
        args.active_view = False
    args.slew_reference, args.compensation_limit_n, args.active_view = control_options(
        args.job, args.slew_reference, args.compensation_limit_n, args.active_view)
    if args.ros and (args.job != "I1" or len(args.seed) != 1):
        parser.error("Start a fresh ROS probe and bridge for each I1 work order")
    model = X650Model("tilt")
    root = out = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)

    app = plant = None
    try:
        if args.job == "A1" and len(args.seed) > 1:
            return orchard_batch(root, args)
        solver = None
        if args.arc_solver:
            from .arc_nmpc import open_solver
            solver = open_solver(args.arc_solver, native=args.arc_native)
        from .kit_runtime import prepare
        cache = args.kit_root.resolve() if args.kit_root else root / "kit"
        prepare(cache)
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True, enable_cameras=True, physics="physx", device=args.device,
                          visualizer=["none"], visualizer_explicit=True, multi_gpu=False).app
        from .isaac_import import convert
        from .isaac_plant import IsaacPlant
        usd = convert(model, root / "usd")
        for index, seed in enumerate(args.seed):
            if len(args.seed) > 1:
                out = root / f"{args.job}-{seed}"
                out.mkdir()
            case = (case_factory or workcell.make_case)(seed, args.job)
            prepared = workcell.compose(case, out)
            home = (station or start_position)(model, case, prepared[1])
            case.update(platform="x650_tilt", arm_init_deg=np.rad2deg(ARM).tolist(),
                        reset_link="gripper_tcp_link", base_init_m=home.tolist(), finger_init_m=OPEN)
            save_json(out / "case.json", case)
            video = args.video or (args.video_first and index == 0)
            if plant is None:
                def setup(cfg, sim_utils):
                    report = (scene_adder or workcell.add_scene)(cfg, sim_utils, case, out, prepared=prepared)
                    (sensor_setup or rgbd.configure)(cfg, overview=video)
                    return report

                plant = IsaacPlant(model, usd, DT, args.device, setup_scene=setup, start_pos=home,
                                   start_arm=ARM, start_grip=OPEN)
            else:
                plant.reset_table(home, prepared[1], case["target"])
            result = (trial or run)(plant, model, case, home, out, video, ros=args.ros, slew_reference=args.slew_reference,
                         force_limit=args.compensation_limit_n, timing=args.timing,
                         active_view=args.active_view, arc_solver=solver, carry_offset_m=args.carry_offset_m,
                         observation_policy=args.observation_policy, fast_control=args.fast_control)
            save_json(out / "result.json", dict(result, device=args.device, physx=plant.physx,
                                                object_mass_kg=plant.stock_mass()))
            print(args.job, "score", seed, result["outcome"], result.get("audit", {}).get("audit_passed"), flush=True)
    except Exception:
        (out / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        if plant is not None:
            plant.close()
        if app is not None:
            app.close(exit_code=1 if sys.exc_info()[0] is not None else 0)


if __name__ == "__main__":
    main()
