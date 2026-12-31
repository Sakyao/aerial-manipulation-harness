"""H2. Independent physical L1 flights for two upstream policies and two carries."""
import argparse
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from . import delivery, l1, feedback_observation, rgbd, workcell
from .delivery import ARM, HZ
from ..unified.stages import digest

PROTOCOL = "x650-l1-cross-v1"
UPSTREAM = ("feedback", "center")
CARRY = {"standard": 0., "bend": .08}
HANDOFF = round(delivery.BOUNDS[0]*HZ)
CENTER_POLICY = "privileged_settled_center_v1"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def center_grasp(case, scene, settled):
    """Only the initial settled pose and known object design are available here.

    All L1 layouts author the long horizontal axis at layout yaw, including
    the can whose imported mesh has a different rigid-body basis.
    """
    name = case["target"]
    pose = np.asarray(settled, float)
    center = workcell.measured_center(scene, name, pose)
    angle = np.deg2rad(case["layout"][case["task"]][3])
    original = Rotation.from_quat(np.roll(scene["rotations"][name], -1))
    delta = Rotation.from_quat(pose[3:]) * original.inv()
    axis = delta.apply([np.cos(angle), np.sin(angle), 0.])
    if np.linalg.norm(axis[:2]) < 1.e-6:
        raise ValueError("Degenerate settled long axis")
    yaw = (np.arctan2(axis[1], axis[0])+np.pi/2) % np.pi - np.pi/2
    # No width prediction: delivery closes both arms with the same servo reference.
    return dict(center=center.tolist(), yaw=float(yaw), width=None, source=CENTER_POLICY)


def _center_episode(plant, model, case, home, out, video, control, ros, timing, active_view,
                    carry_offset_m, observation_policy):
    """Substitute the single upstream selector only inside its dedicated child."""
    from PIL import Image
    if ros or active_view or not timing or observation_policy != "feedback":
        raise ValueError("Unexpected H2 expert settings")
    target, scene = case["target"], plant.report
    if video:
        rgbd.aim_overview(plant.scene)
    initial = plant.stock_pose()
    reference = Rotation.from_quat(np.roll(scene["rotations"][target], -1))
    def errors(pose):
        xyz = workcell.measured_center(scene, target, pose)
        return np.linalg.norm(xyz-scene["objects"][target]), (Rotation.from_quat(pose[3:]).inv()*reference).magnitude()
    displacement, turn = errors(initial)
    if displacement > .010 or turn > .04:
        raise RuntimeError("Invalid reset")
    for _ in range(HZ):
        control.step(plant.state(), home, 0., ARM, l1.OPEN)
    settled = plant.stock_pose()
    displacement, turn = errors(settled)
    if case["job"] == "I1" and (displacement > .010 or turn > .04):
        raise RuntimeError("Invalid settled stock")
    l1.save_json(out/"settle.json", dict(initial=initial, settled=settled, displacement_m=displacement, turn_rad=turn))
    if video:
        Image.fromarray(rgbd.overview_frame(plant.sim, plant.scene)).save(out/"overview.png")
    frame = rgbd.snapshot(plant.sim, plant.scene, model, plant.state(), target=target)
    np.savez_compressed(out/"wrist.npz", **frame)
    grasp = center_grasp(case, scene, settled)
    l1.save_json(out/"grasp.json", grasp)
    result = delivery.execute(plant, control, case, home, grasp, out, video,
                              timing=timing, carry_offset_m=carry_offset_m)
    return dict(result, method="center_expert", observation_policy=CENTER_POLICY,
                perception="privileged_settled_pose_and_authored_axis", observation_count=1,
                surface_profile="known_geometry", viewpoint_mode="single", carry_offset_m=carry_offset_m,
                platform="x650_tilt", engine="isaac_lab_physx", job=case["job"], seed=case["seed"],
                controller="arc_nmpc", finger_slew_from="reference" if control.slew_reference else "measurement",
                compensation_limit_n=control.compensation.limits[0], hz=HZ, retries=0)


def _instrument(control, folder, stock_pose):
    """Collect the judge's pose separately from the flight controller's inputs."""
    step = control.step
    def watched(state, *args, **kwargs):
        if len(control.controller.samples) == HZ+HANDOFF:
            solver = control.controller.solver
            if not solver._warm:
                raise RuntimeError("No active native RTI trajectory at handoff")
            vz, omega, force_z, moment = control.compensation.previous
            np.savez_compressed(folder/"handoff.npz", tick=HANDOFF, primal=solver._primal.copy(),
                                bias=control.compensation.bias.copy(), observer=np.r_[vz,omega,force_z,moment],
                                finger=control.last_finger_target, stock=stock_pose(),
                                tcp=delivery.tcp_pose(control.model, state))
        return step(state, *args, **kwargs)
    control.step = watched
    return control


def _build_hashes(build):
    from .arc_native import _LIB
    files = ("x650_arc.json", _LIB, "c_generated_code/libacados_ocp_solver_x650_arc"+Path(_LIB).suffix)
    return {name:digest(build/name) for name in files}


def _sources():
    paths = ("cross_study.py", "l1.py", "delivery.py", "feedback_observation.py", "observation.py",
             "search.py", "carry_variant.py", "flight.py", "fast_control.py", "workcell.py", "arc_native.py")
    return {name:digest(Path(__file__).with_name(name)) for name in paths}


def schedule(jobs, seeds):
    if (not jobs or not seeds or set(jobs)-set(workcell.JOBS) or len(set(jobs)) != len(jobs)
            or len(set(seeds)) != len(seeds) or any(type(k) is not int or k < 0 for k in seeds)):
        raise ValueError("Expected unique L1 jobs and distinct nonnegative seeds")
    # Keep each quartet together, so intermediate reports already have full pairs.
    randomizer = random.Random(427)
    items = []
    for s in seeds:
        for j in randomizer.sample(jobs, len(jobs)):
            group = [dict(job=j, seed=s, upstream=u, carry=c, directory=f"{u}-{c}/{j}-{s}")
                     for u, c in itertools.product(UPSTREAM, CARRY)]
            randomizer.shuffle(group)
            items.extend(group)
    return items


def _child(args):
    root = args.output.resolve()
    plan = load(root/"schedule.json")
    item = plan["items"][args.index]
    folder = root/item["directory"]
    if (plan["protocol"] != PROTOCOL or plan["items"] != schedule(plan["jobs"], plan["seeds"])
            or folder.exists() or _build_hashes(args.arc_solver) != plan["solver_files"]
            or _sources() != plan["sources"]):
        raise RuntimeError("Unexpected schedule, build or output path")
    # Only the single-episode child installs these hooks. The parent never imports Kit.
    factory, original, argv = l1.make_control, l1._episode, sys.argv
    expert = item["upstream"] == "center"
    try:
        l1.make_control = lambda plant, *a, **kw: _instrument(
            factory(plant, *a, **kw), folder, plant.stock_pose)
        if expert:
            l1._episode = _center_episode
        sys.argv = [argv[0], "--job", item["job"], "--seed", str(item["seed"]),
                    "--output", str(folder), "--device", "cpu", "--arc-native", "--fast-control",
                    "--arc-solver", str(args.arc_solver), "--kit-root", str(args.kit_root),
                    "--observation-policy", "feedback", "--slew-reference", "--timing",
                    "--no-active-view" if expert else "--active-view",
                    "--carry-offset-m", str(CARRY[item["carry"]])] + (["--video"] if plan["video"] else [])
        l1.main()
    finally:
        l1.make_control, l1._episode, sys.argv = factory, original, argv


def run(args):
    root, build = args.output.resolve(), args.arc_solver.resolve()
    cache = args.kit_root.resolve() if args.kit_root else root/"kit"
    items = schedule(args.jobs, args.seeds)
    plan = dict(protocol=PROTOCOL, jobs=args.jobs, seeds=args.seeds, items=items,
                solver_files=_build_hashes(build), sources=_sources(), video=args.video,
                observation_policy=feedback_observation.POLICY, hz=HZ, handoff_tick=HANDOFF)
    if args.resume:
        if load(root/"schedule.json") != plan:
            raise ValueError("Resume requires exactly the original schedule and build")
        from .cross_evidence import verify
        verify(root, partial=True)
    else:
        root.mkdir(parents=True, exist_ok=False)
        l1.save_json(root/"schedule.json", plan)
    cache.mkdir(parents=True, exist_ok=True)
    for i, item in enumerate(items):
        folder = root/item["directory"]
        if args.resume and (folder/"cross.json").is_file():
            continue
        if folder.exists():
            raise FileExistsError(f"Unsealed original episode at {folder}. Refusing to overwrite it")
        print("H2", i+1, "/", len(items), item["directory"], flush=True)
        cmd = [sys.executable, "-u", "-m", "ambench_harness.x650.cross_study", "_child",
               "--index", str(i), "--output", str(root), "--kit-root", str(cache), "--arc-solver", str(build)]
        with subprocess.Popen(cmd) as child:
            if child.wait() or not (folder/"result.json").is_file() or (folder/"failure.txt").exists():
                raise RuntimeError(f"Invalid physical episode {folder.name}. Original evidence retained")
            hashes = {f.name:digest(f) for f in folder.iterdir() if f.is_file()
                      and f.suffix in (".json", ".csv", ".npz", ".mp4")}
            l1.save_json(folder/"cross.json", dict(index=i, item=item, parent_pid=os.getpid(), pid=child.pid,
                         schedule_sha256=digest(root/"schedule.json"), files=hashes))
    from .cross_evidence import verify
    report = verify(root)
    l1.save_json(root/"cross_summary.json", report)
    print(json.dumps(report["summary"], indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    for name in ("run", "_child"):
        sub = commands.add_parser(name)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--arc-solver", type=Path, required=True)
        sub.add_argument("--kit-root", type=Path, required=name == "_child")
        if name == "run":
            sub.add_argument("--jobs", nargs="+", default=list(workcell.JOBS), choices=workcell.JOBS)
            sub.add_argument("--seeds", nargs="+", type=int, required=True)
            sub.add_argument("--video", action="store_true")
            sub.add_argument("--resume", action="store_true", help="Continue only at a clean episode boundary")
        else:
            sub.add_argument("--index", type=int, required=True)
    check = commands.add_parser("verify")
    check.add_argument("root", type=Path)
    check.add_argument("--partial", action="store_true", help="Report unstarted cells, never count as failures")
    args = parser.parse_args(argv)
    if args.command == "verify":
        from .cross_evidence import verify
        print(json.dumps(verify(args.root, partial=args.partial), indent=2, allow_nan=False))
    elif args.command == "run":
        run(args)
    else:
        _child(args)


if __name__ == "__main__":
    main()
