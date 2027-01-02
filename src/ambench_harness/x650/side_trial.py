"""One X650 side-entry flight per Kit process, with physical contacts and ARC.

The measured wrist policy never resets the world or retries a grasp.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

from .physics_device import DEFAULT as DEFAULT_PHYSICS_DEVICE
from ..unified import missions
from . import high_lamp, high_layout, rgbd, side_plan as plan, side_policy, side_score, workcell
from .delivery import FPS, skid_height, tcp_pose
from .flight import HZ, DT, DEFAULT_FORCE_LIMIT_N, DEFAULT_SLEW_REFERENCE, make_control
from .l1 import save_json
from .model import X650Model
from .mpc import LoadCompensation


def make_case(job, seed, *, industrial_layout="fixed"):
    if job not in plan.JOBS or type(seed) is not int or seed < 0:
        raise ValueError("Invalid side-entry job or seed")
    if job.startswith("I"):
        return high_lamp.make_case(job=job, seed=seed, layout=industrial_layout)
    if industrial_layout != "fixed":
        raise ValueError("Industrial layout requested outside its environment")
    case, = missions.suite(dict(mission="work_order", jobs=[job], seeds=[seed]))
    return case


def _add(cfg, sim_utils, case, out, prepared):
    if case["job"].startswith("I"):
        return high_lamp.add_scene(cfg, sim_utils, prepared[1], out, prepared=prepared)
    from isaaclab.assets import RigidObjectCfg
    from pxr import UsdGeom
    path, report = prepared
    stage = sim_utils.get_current_stage()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    if not world.GetReferences().AddReference(str(path), "/World"):
        raise RuntimeError(f"Cannot add {path}")
    def attach(target, position, orientation):
        if not stage.GetPrimAtPath(target):
            raise RuntimeError(f"Missing actor {target}")
        setattr(cfg, side_score.path_key(target), RigidObjectCfg(prim_path=target, spawn=None,
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(position), rot=tuple(orientation))))
    for name in report["objects"]:
        attach(name, workcell.root_position(report, name).tolist(), np.roll(report["rotations"][name], -1).tolist())
    if case["job"] == "K3":
        attach(missions.DOOR, missions.door_origin(case["initial_open_m"]), (0., 0., 0., 1.))
    return report


def _actor(plant, key):
    from .isaac_plant import _read
    data = plant.scene[key].data
    return np.r_[_read(data.root_link_pos_w), _read(data.root_link_quat_w)]


def _overview(plant, report):
    view = report["overview"]
    if report.get("receiver") == "shelf_tray":
        view = dict(eye=[-.12, -2.45, 1.93], focus=[1.8, -1.15, 1.38])
    plant.scene["overview"].set_world_poses_from_view(np.asarray([view["eye"]]), np.asarray([view["focus"]]))


class Recorder:
    def __init__(self, out, plant, control, case, offset, arm, video):
        self.out, self.plant, self.control, self.case = out, plant, control, case
        self.offset, self.arm = offset, arm
        self.keys = [side_score.path_key(name) for name in plant.report["objects"]]
        if case["job"] == "K3":
            self.keys.append("SlidingDoor")
        self.rows = defaultdict(list)
        self.video, self.writer, self.frames = video, None, []
        self.selected = []

    def capture(self, index, name, second=False):
        from PIL import Image
        state = self.plant.state()
        frame = rgbd.snapshot(self.plant.sim, self.plant.scene, self.control.model, state, target=name)
        path = self.out / (f"wrist_{index+1}" + ("_second" if second else ""))
        np.savez_compressed(path.with_suffix(".npz"), **frame)
        Image.fromarray(frame["rgb"]).save(path.with_suffix(".png"))
        record = dict(tick=len(self.rows["t"]), target=name, mask_pixels=int(frame["mask"].sum()))
        self.selected.append(record)
        print("Observation", record, flush=True)
        return frame, record

    def step(self, index, route, *, arm_samples=None, offsets=None):
        previous = ""
        velocities = route.velocity
        if (arm_samples is None)!=(offsets is None):
            raise ValueError("Provide arm commands with their calibrated offsets")
        if arm_samples is not None and (arm_samples.shape!=(len(route),3) or not np.isfinite(arm_samples).all()):
            raise ValueError("Invalid joint trajectory")
        positions, base_velocity = route.base(self.offset if offsets is None else offsets)
        for i, (tcp, grip, phase, label) in enumerate(zip(route.tcp, route.grip, route.phases, route.segments)):
            tick = len(self.rows["t"])
            if previous != label:
                print("X650", tick, index+1, phase, label, flush=True)
                previous = label
            state = self.plant.state()
            ref = positions[i]
            row = dict(t=tick/HZ, cycle=index, phase=phase, segment=label,
                       tcp=tcp_pose(self.control.model, state), fingers=state[5],
                       base=np.r_[state[0], Rotation.from_matrix(state[1]).as_quat()],
                       arm=state[4], tilt=state[6], skid=skid_height(state),
                       reference=np.r_[tcp, grip], velocity=velocities[i], heading=route.heading[i],
                       base_velocity=base_velocity[i])
            row.update({key:_actor(self.plant, key) for key in self.keys})
            if self.video and tick % (HZ // FPS) == 0:
                self.write_frame(tick)
            arm=self.arm
            if arm_samples is not None:
                arm=arm_samples[i]
                row["arm_reference"]=arm
            cmd = self.control.step(state, ref, route.heading[i], arm, grip, base_velocity[i])
            row.update(thrust=cmd.thrust, compensation=self.control.compensation.bias.copy())
            for key, value in row.items():
                self.rows[key].append(value)

    def write_frame(self, tick):
        image = rgbd.overview_frame(self.plant.sim, self.plant.scene)
        if self.writer is None:
            from imageio_ffmpeg import write_frames
            self.writer = write_frames(str(self.out / "overview.mp4"), size=image.shape[1::-1],
                fps=FPS, codec="libx264", macro_block_size=2, ffmpeg_log_level="error",
                output_params=["-threads", "1"])
            self.writer.send(None)
        self.writer.send(np.ascontiguousarray(image))
        self.frames.append(tick)

    def close(self):
        if self.writer is not None:
            self.writer.close()
            np.savetxt(self.out / "video_ticks.csv", self.frames, fmt="%d", header="physics_tick", comments="")
        save_json(self.out / "observations.json", self.selected)
        np.savez_compressed(self.out / "states.npz", **self.arrays())

    def arrays(self):
        return {k:np.asarray(v) for k,v in self.rows.items()}


def run(plant, model, case, solver, out, video, selector="stable", fast_control=False, *, dispatch=None):
    from PIL import Image
    offset, arm = plan.posture(model)
    report = plant.report
    last = plan.start(case, report)
    home = last - offset
    control = make_control(plant, model, LoadCompensation(DT, force_limit=DEFAULT_FORCE_LIMIT_N),
                           slew_reference=DEFAULT_SLEW_REFERENCE, arc_solver=solver, fast_control=fast_control)
    rec = Recorder(out, plant, control, case, offset, arm, video)
    if video:
        _overview(plant, report)
    initial = {key:_actor(plant, key) for key in rec.keys}
    for _ in range(HZ):
        control.step(plant.state(), home, 0., arm, plan.OPEN)
    settled = {key:_actor(plant, key) for key in rec.keys}
    save_json(out / "settle.json", dict(initial=initial, settled=settled))
    if video:
        Image.fromarray(rgbd.overview_frame(plant.sim, plant.scene)).save(out / "overview.png")
    refusal = None
    decisions = []
    try:
        for i, name in enumerate(plan.targets(case)):
            access = plan.access(case, report, i, last)
            if access is not None:
                rec.step(i, access)
                if side_score.access_failed(case, rec.rows, -1):
                    break
            last, refusal = side_policy.cycle(model, case, report, i, selector,
                                              lambda route: rec.step(i, route), rec.capture)
            if refusal:
                break
            if i+1 < len(plan.targets(case)):
                if dispatch is not None:
                    action = dispatch(rec.rows["cycle"], rec.rows["phase"], rec.rows["fingers"],
                                      i, len(plan.targets(case))-i-1)
                    decisions.append(action)
                    if action["skill"] == "stop":
                        break
                    if action["skill"] != "next":
                        raise ValueError("Expected a decision for the next independent order")
                    continue
                partial = side_score.score(case, report, rec.arrays(), at_boundary=True)
                save_json(out / f"boundary_{i+1}.json", partial)
                if not side_score.boundary_passed(case, partial):
                    break
    finally:
        rec.close()
        info = control.controller.save(out)
    data = rec.arrays()
    score = side_score.score(case, report, data, refusal=refusal, independent_orders=dispatch is not None)
    if dispatch is not None:
        save_json(out / "dispatch.json", decisions)
    return dict(score, job=case["job"], seed=case["seed"], platform="x650_tilt", engine="isaac_lab_physx",
                task_version=case.get("version", missions.PROTOCOL), controller="arc_nmpc",
                method=selector+"_side_expert", route_version=plan.VERSION, retries=0,
                station_jitter=case.get("station_jitter", False), fast_control=fast_control,
                perception=side_policy.perception(selector),
                hz=HZ, ticks=len(data["t"]), seconds=len(data["t"])/HZ, video_frames=len(rec.frames),
                video_fps=FPS if video else None, nmpc=info)


def main(argv=None, *, trial=None, station=None, sensor_setup=None, case_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", choices=plan.JOBS, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--industrial-layout", choices=high_layout.PROFILES, default="fixed")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--selector", choices=side_policy.SELECTORS, default="stable")
    parser.add_argument("--kit-root", type=Path)
    parser.add_argument("--device", default=DEFAULT_PHYSICS_DEVICE, help="PhysX device, e.g. cpu or cuda:0")
    parser.add_argument("--arc-solver", type=Path, required=True)
    parser.add_argument("--arc-native", action="store_true")
    parser.add_argument("--fast-control", action="store_true", help="Enable batched FK with a native solver")
    parser.add_argument("--station-jitter", action="store_true",
                        help="Lamp tasks only. Vary the observation station, leaving the model and socket fixed.")
    args = parser.parse_args(argv)
    if args.fast_control and not args.arc_native:
        parser.error("--fast-control requires --arc-native")
    if args.station_jitter and not args.job.startswith("I"):
        parser.error("--station-jitter is for lamp trials")
    case = (case_factory or make_case)(args.job, args.seed, industrial_layout=args.industrial_layout)
    if args.station_jitter:
        case["station_jitter"] = True
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model = X650Model("tilt")
    app = plant = None
    try:
        from .arc_nmpc import open_solver
        solver = open_solver(args.arc_solver, native=args.arc_native)
        from .kit_runtime import prepare
        cache = args.kit_root.resolve() if args.kit_root else out / "kit"
        prepare(cache)
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True, enable_cameras=True, physics="physx", device=args.device,
                          visualizer=["none"], visualizer_explicit=True, multi_gpu=False).app
        from .isaac_import import convert
        from .isaac_plant import IsaacPlant
        usd = convert(model, out / "usd")
        prepared = (high_lamp.compose(case, out) if args.job.startswith("I") else workcell.compose_native(case, out))
        offset, arm = plan.posture(model)
        # Independent trials can supply a validated reset *before* the plant
        # exists. Continuous runs keep their original start and all transit.
        home = (plan.start(case, prepared[1]) - offset if station is None
                else station(model, case, prepared[1]))
        case = dict(case, platform="x650_tilt", arm_init_deg=np.rad2deg(arm).tolist(),
                    reset_link="gripper_tcp_link", base_init_m=home.tolist(), finger_init_m=plan.OPEN)
        save_json(out / "case.json", case)
        save_json(out / "scene.json", prepared[1])

        def setup(cfg, sim_utils):
            report = _add(cfg, sim_utils, case, out, prepared)
            (sensor_setup or rgbd.configure)(cfg, overview=args.video)
            return report

        plant = IsaacPlant(model, usd, DT, args.device, setup_scene=setup, start_pos=home,
                           start_arm=arm, start_grip=plan.OPEN)
        result = (trial or run)(plant, model, case, solver, out, args.video, args.selector, args.fast_control)
        save_json(out / "result.json", dict(result, device=args.device, physx=plant.physx))
        print("Finished", args.job, args.seed, result["outcome"], flush=True)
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
