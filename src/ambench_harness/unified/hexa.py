"""Single-instance Isaac Lab workcell. Import only after starting Kit."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ambench.lab3_io import asset_data
from ambench.tasks.base.base_env import BaseEnv
from ambench.tasks.base.base_env_cfg import BaseEnvCfg
from ambench.tasks.base.robot_profiles import FA_HEXA_ABS_MPC

from ..adapters.airvla_policy import _quat
from ..airvla_grasp import SEGMENTATION
from ..ambench_runtime import prepare_scene_config
from ..lab3_observation import read_robot, read_views, to_numpy
from ..tools.contact_guard import forces, install
from ..tools.gripper import ambench_gripper
from ..video import EpisodeVideo
from .missions import duration
from . import HZ, POS_MAX, POS_MIN, robot_model


class Workcell(BaseEnv):
    def __init__(self, cfg, scene_file):
        self.scene_file = scene_file
        super().__init__(cfg)

    def _setup_scene(self):
        from pxr import UsdGeom
        world = UsdGeom.Xform.Define(sim_utils.get_current_stage(), "/World").GetPrim()
        if not world.GetReferences().AddReference(str(self.scene_file), "/World"):
            raise RuntimeError(f"Failed to load {self.scene_file}")
        super()._setup_scene()
        # Some rooms have their own daylight. Keep the shared dome as fill.
        stage = world.GetStage()
        if stage.GetPrimAtPath("/World/Daylight"):
            stage.GetPrimAtPath("/World/Light").GetAttribute("inputs:intensity").Set(480.)

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _get_observations(self):
        links = asset_data(self.robot, "body_link_state_w")[0]
        joints = asset_data(self.robot, "joint_pos")[0]
        fingers = joints[self.gripper_joint_ids]
        ee, base = links[self.ee_link_idx], links[self.base_link_idx]
        return {"policy": [dict(ee_pos=ee[:3], ee_quat=ee[3:7], base_pos=base[:3], base_quat=base[3:7],
                                arm_joint_pos=joints[self.arm_joint_ids], fingers=fingers,
                                gripper_width=fingers.sum().reshape(1))]}


def make_environment(trial, scene_file, start):
    options = trial.request["config"]
    recording = trial.request["video"] and trial.method != "capture"
    profile = FA_HEXA_ABS_MPC.copy()
    spec = profile.robot
    if Path(spec.asset.spawn.usd_path).resolve() != robot_model().asset.resolve():
        raise ValueError("Simulation and kinematics must use the same FA-Hexa asset")
    arm = trial.case.get("survey_arm_deg", trial.case["arm_init_deg"])
    local, _ = robot_model().fk(np.deg2rad(arm))
    base = np.asarray(start) - local[:3, 3]
    if np.any(base < POS_MIN) or np.any(base > POS_MAX):
        raise ValueError(f"Initial base outside workspace: {base}")
    initial = spec.asset.init_state
    initial.pos = tuple(base.tolist())
    initial.joint_pos.update(zip(spec.arm_joint_names, np.deg2rad(arm).tolist()))
    initial.joint_pos.update(dict.fromkeys(spec.gripper.joint_names, .045))
    # All work orders use the same FA-Hexa workspace.
    ctrl = profile.control.controller
    ctrl.params["mpc_params"].update(pos_min=POS_MIN, pos_max=POS_MAX, default_arm_angle=arm)
    cfg = BaseEnvCfg(robot_profile=profile, spawn_ground_plane=False,
                     episode_length_s=duration(trial.case, trial.request["duration"]) + 10.)
    cfg.sim.device = options["device"]
    cfg.seed = trial.case["seed"]
    if cfg.decimation != 1 or cfg.sim.dt != 1 / HZ:
        raise ValueError("FA-Hexa requires 120 Hz physics and control")
    config = dict(options, asset_cache=None, video_cameras=["base_camera", "ee_camera"] if recording else [])
    prepare_scene_config(cfg, {"config": config, "output_dir": str(trial.output)})
    if trial.method == "capture" or trial.case["job"] in ("K3", "A3", "I2", "I3") or trial.grasp_retries:
        camera = cfg.robot_profile.ee_camera
        cfg.robot_profile.ee_camera = camera.replace(
            data_types=[*camera.data_types, SEGMENTATION], colorize_instance_id_segmentation=False)
    if recording:
        cfg.scene_camera_cfg = CameraCfg(
            prim_path="/World/envs/env_0/Overview", width=960, height=720, data_types=["rgb"],
            update_period=0., spawn=sim_utils.PinholeCameraCfg(focal_length=20., horizontal_aperture=20.955))
    if trial.guard:
        install(cfg.scene, cfg.robot_profile.robot.asset, "fa_hexa", 1)
    if trial.method == "gpd_amg":
        from ..tools.backends.gpd.reference import configure_hexa
        configure_hexa(cfg)
    os.chdir(trial.output)
    env = Workcell(cfg, scene_file)
    env.controller.control_only = True
    return env, np.r_[start, _quat(Rotation.from_matrix(local[:3, :3])), 1.]


def evaluate(trial, app, env, command, scene_report):
    overview = scene_report["overview"]
    # Reuse the generic live PhysX pose reader for objects with nested rigid bodies.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks/air_vla/scripts"))
    from amg_airvla.scoring_io import PoseView

    raw, _ = env.reset(seed=trial.case["seed"])
    arm = np.deg2rad(trial.case.get("survey_arm_deg", trial.case["arm_init_deg"]))
    env.controller.u_prev[0, 6:] = arm
    from .transfer import initialize_hover
    initialize_hover(env.controller.planners[0].mpc, to_numpy(raw["policy"][0]["base_pos"]), arm)
    limits = to_numpy(env.robot_io.compute_gripper_targets(torch.tensor([-1., 1.], device=env.device)))
    hand = ambench_gripper(env.cfg.robot_profile.robot, limits)
    trial.adapter = SimpleNamespace(gripper=hand, policy_to_native=Rotation.identity())
    objects = {path: PoseView(sim_utils.get_current_stage(), env.sim, path) for path in trial.object_paths}

    def pose(path):
        p, q = objects[path].get_world_poses()
        return p[0].copy(), q[0].copy()

    def advance(action):
        if not app.is_running() or app.is_exiting():
            raise RuntimeError("Isaac Sim stopped during grasp trial")
        state, _, terminated, truncated, _ = env.step(
            torch.as_tensor(action, device=env.device, dtype=torch.float32).reshape(1, 8))
        if terminated[0].item() or truncated[0].item():
            raise RuntimeError("Unexpected workcell reset")
        return state

    if env.scene_camera is not None:
        env.scene_camera.set_world_poses_from_view(
            np.asarray([overview["eye"]]), np.asarray([overview["focus"]]))
    # Let contacts settle for one simulation second before starting the task clock.
    for _ in range(HZ):
        raw = advance(command)
    if "survey_arm_deg" in trial.case:
        # Only the reset view is oblique. Use the same nominal MPC arm reference
        # for all industrial picks, including command replay. No joint state is reset.
        env.controller.planners[0].mpc.default_arm_angle = np.deg2rad(trial.case["arm_init_deg"])
    video = None
    if env.scene_camera is not None:
        cameras = dict(overview=env.scene_camera, front=env.base_camera, wrist=env.ee_camera)
        video = EpisodeVideo(trial.output / "videos", cameras, HZ, async_encode=True)
    trial.next_policy_time = 0.
    from .sequence import WorkSequence
    sequence = WorkSequence(trial, scene_report)
    budget = round(HZ * duration(trial.case, trial.request["duration"]))
    try:
        for tick in range(budget + 1):
            t = tick / HZ - sequence.start
            if video:
                video.capture(tick)
            measured = read_robot(env, raw, command[-1])
            state = raw["policy"][0]
            robot = dict(gripper_finger_m=measured.jaw_width / 2)
            observation = dict(robot=robot, time_s=t)
            if trial.needs_observation(t):
                robot.update(base_pos=to_numpy(state["base_pos"]), base_quat_wxyz=to_numpy(state["base_quat"]),
                             arm_joint_pos=to_numpy(state["arm_joint_pos"]))
                view = read_views(env, cameras=("wrist",))["wrist"]
                observation["cameras"] = {"wrist": dict(
                    rgb=view.rgb, depth_m=view.depth, intrinsics=view.intrinsic, position_m=view.origin,
                    optical_quat_wxyz=_quat(Rotation.from_matrix(view.optical_to_local)))}
            trial.finger_positions = to_numpy(state["fingers"]).copy()
            if trial.guard:
                trial.force_samples = forces(env.scene)
            command = trial.update(observation, {"wrist": env.ee_camera}, pose, command,
                                   measured.pose[:3], measured.pose[3:7])
            if trial.method != "capture":
                trial.log_tick(t, measured, to_numpy(state["base_pos"]), command,
                               to_numpy(state["arm_joint_pos"]), to_numpy(state["base_quat"]))
                if tick % HZ == 0 or trial.done or abs(trial.events[-1]["time_s"]-t) < 1e-9:
                    phase = trial.events[-1]["phase"]
                    print(f"[transfer] t={tick/HZ:.4f} phase={phase} target={trial.target} "
                          f"outcome={trial.outcome}", flush=True)
            if trial.done or tick == budget:
                sequence.check_protected(trial, pose)
                next_trial = sequence.advance(trial, pose, tick / HZ, expired=tick == budget)
                if next_trial is None or tick == budget:
                    break
                trial = next_trial
            if trial.handoff_s is not None and t - trial.handoff_s >= trial.request["duration"]:
                break
            env.controller.posture = getattr(trial, "posture", None)
            raw = advance(command)
        videos = video.finish() if video else {}
    finally:
        if video:
            video.close()
    return dict(grasp_trial=sequence.report(tick / HZ), simulation_seconds=tick / HZ, success_protocol=trial.protocol,
                overview=overview, video=videos.get("overview"), videos=videos, platform="fa_hexa",
                physics_hz=HZ, grasp_mpc_hz=HZ, settling_s=1.)
