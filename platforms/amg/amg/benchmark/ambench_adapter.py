"""Reuse AM-Bench tasks with the AMG articulation and its whole-body controller."""

from functools import partial
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import CameraCfg, SensorBaseCfg

import ambench.tasks  # Registers the official Gym IDs.
from ambench import math_wxyz as math_utils
from ambench.controllers.control_pipeline import ActionMode, ControlPipeline, ControlPipelineCfg
from ambench.controllers.controller_cfg import BaseController, ControllerCfg
from ambench.lab3_io import as_tensor, asset_data, xyzw_to_wxyz
from ambench.robots.robot_cfg import (
    AerodynamicCfg,
    EndEffectorFrameCfg,
    GripperSpecCfg,
    MultirotorSpecCfg,
    RotorActuatorCfg,
    RotorLayout,
)
from ambench.robots.robot_io import RobotIO
from amg.benchmark.ambench_body_guard import AmgBodyGuard
from amg.benchmark.ambench_contract import (
    ARM_JOINT_NAMES,
    ARM_RESET_SIGNS,
    BASE_LINK,
    COMMAND_TO_LINK_WXYZ,
    END_EFFECTOR_LINK,
    FINGER_JOINT_NAMES,
    TASK_INSTRUCTIONS,
    RotorCalibration,
    amg_id,
    as_numpy,
    finger_position_for_width,
    reset_joint_positions,
    select_proprioception,
    upstream_id,
)
from amg.benchmark.ambench_overview import (
    OVERVIEW_APERTURE,
    OVERVIEW_FOCAL_LENGTH,
    OVERVIEW_HEIGHT,
    OVERVIEW_PRIM_PATH,
    OVERVIEW_WIDTH,
)
from amg.config.subconfigs import CameraParams, ControlParams
from amg.core.control.l1 import L1Adaptive, L1Config
from amg.core.control.loop import EeTrackingController, MpcSolveError
from amg.core.control.mpc.ee_mpc import EeCentricMpc, MpcConfig
from amg.core.model.gripper import GripperConfig
from amg.core.model.kinematics import UamKinematics
from amg.core.planning.references import HoverReference
from amg.isaac.asset_cfg import UamAssetCfg
from amg.isaac.uam import Uam


ROBOT_USD = Path(__file__).resolve().parents[2] / "assets/converted_kit/ambench/amg_hexa_physx.usda"
AMG_EXPERTS = {
    "CabinetPickPlace": "amg.benchmark.ambench_experts:AmgCabinetPickPlaceExpert",
    "FrameAssembly": "amg.benchmark.ambench_experts:AmgFrameAssemblyExpert",
    "RotateValve": "amg.benchmark.ambench_experts:AmgRotateValveExpert",
    "TossBall": "amg.benchmark.ambench_experts:AmgTossBallExpert",
}


def resolve_entry(spec: str):
    module, member = spec.split(":", 1)
    return getattr(import_module(module), member)


class AmgRobotIO(RobotIO):
    """Use a local-axis rotation for the AMG wrist frame rather than a world-axis rotation."""

    def command_to_link_quat(self, quat_cmd_w):
        offset = self._command_to_link_quat_wxyz.to(dtype=quat_cmd_w.dtype)
        return math_utils.quat_mul(quat_cmd_w, offset.expand_as(quat_cmd_w))

    def link_to_command_quat(self, quat_link_w):
        offset = self._link_to_command_quat_wxyz.to(dtype=quat_link_w.dtype)
        return math_utils.quat_mul(quat_link_w, offset.expand_as(quat_link_w))


class AmgEpisode:
    """Let the rollout runner retain the terminal scene until its next explicit reset."""

    manual_episode_reset = False

    def _reset_envs_from_buffer(self):
        if self.manual_episode_reset:
            return self.all_env_ids[:0]
        return super()._reset_envs_from_buffer()


class AmgStateAndCommands(Uam):
    """Read the PhysX articulation and buffer the AMG controller outputs."""

    def getBasePose(self, envIdx=0):
        position = asset_data(self.robot, "root_link_pos_w")[envIdx]
        quaternion = asset_data(self.robot, "root_link_quat_w")[envIdx]
        return as_numpy(position), as_numpy(quaternion)

    def getBaseVelocity(self, envIdx=0):
        fields = ("root_lin_vel_w", "root_lin_vel_b", "root_ang_vel_b")
        return tuple(as_numpy(asset_data(self.robot, field)[envIdx]) for field in fields)

    def getJointPositions(self, envIdx=0):
        return as_numpy(asset_data(self.robot, "joint_pos")[envIdx])

    def getJointVelocities(self, envIdx=0):
        return as_numpy(asset_data(self.robot, "joint_vel")[envIdx])

    def applyBaseWrench(self, forceWorld, torqueBody, envIdx=0):
        self.force_world = np.asarray(forceWorld).copy()
        self.torque_body = np.asarray(torqueBody).copy()

    def setArmJointTargets(self, positions, envIdx=0):
        self.arm_targets = np.asarray(positions).copy()

    def setGripperTargets(self, openValue, envIdx=0):
        """AM-Bench's RobotIO applies the gripper action at each environment step."""


class AmgBenchmarkTracking(EeTrackingController):
    """Allow the cabinet expert to favor arm extension near the cabinet face."""

    arm_extension_start_x: float | None = None
    extraction_arm_deg: float | None = None
    body_guard: AmgBodyGuard | None = None
    # Bounded base follow: while the wrist carries the valve handle around its arc, the handle
    # travels away from the arm's comfortable reach. Letting the base slide with it keeps the
    # required extension constant. The shift is a gain on the measured handle displacement,
    # clamped, and restricted to the plane the handle turns in.
    base_follow_anchor: np.ndarray | None = None
    base_follow_gain: float = 0.0
    base_follow_limit: float = 0.15
    base_follow_axes: tuple[int, ...] = (1, 2)

    def _extension_progress(self, ee_pos_refs):
        progress = np.clip((ee_pos_refs[:, 0] - self.arm_extension_start_x) / 0.46, 0.0, 1.0)
        return progress**2 * (3.0 - 2.0 * progress)

    def _extraction_joints(self):
        return np.deg2rad([self.extraction_arm_deg, self.extraction_arm_deg, 0.0, 0.0])

    def terminalBaseReferences(self, eePosRefs, eeQuatRefs):
        refs = super().terminalBaseReferences(eePosRefs, eeQuatRefs)
        if self.arm_extension_start_x is not None:
            if self.extraction_arm_deg is None:
                progress = np.clip((eePosRefs[:, 0] - self.arm_extension_start_x) / 0.43, 0.0, 1.0)
                refs[:, 0] -= 0.18 * (progress**2 * (3.0 - 2.0 * progress))
            else:
                offset, _, _ = self.kin.forwardKinematics(
                    np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), self._extraction_joints(),
                )
                refs -= self._extension_progress(eePosRefs)[:, None] * (offset - self.mpc.defaultEeOffset)
        if self.base_follow_anchor is not None and self.base_follow_gain:
            axes = list(self.base_follow_axes)
            delta = np.asarray(eePosRefs, dtype=float) - self.base_follow_anchor
            comp = np.stack([delta[:, a] for a in axes], axis=1)
            norm = np.linalg.norm(comp, axis=1, keepdims=True)
            scale = np.minimum(1.0, self.base_follow_limit / np.maximum(norm, 1e-9))
            shift = self.base_follow_gain * comp * scale
            for slot, axis in enumerate(axes):
                refs[:, axis] += shift[:, slot]
        return refs

    def buildAvoidanceArgs(self, eePosRefs, basePosRefs):
        args = super().buildAvoidanceArgs(eePosRefs, basePosRefs)
        if self.body_guard is not None:
            args.update(self.body_guard.mpc_terms(basePosRefs, *self.guard_state))
        if self.arm_extension_start_x is not None and self.extraction_arm_deg is not None:
            progress = self._extension_progress(eePosRefs)
            default = np.deg2rad(self.mpc.cfg.default_arm_angle_deg)
            args["armPosRefs"] = default + progress[:, None] * (self._extraction_joints() - default)
        return args


class AmgWholeBodyController(BaseController):
    """Run AMG MPC and L1, then use AM-Bench's optional rotor and disturbance pipeline."""

    def __init__(
        self, build_dir=None, recover_with_hold: bool = False, body_guard_margin: float | None = None, **kwargs,
    ):
        super().__init__(**kwargs)
        if self.num_envs != 1:
            raise ValueError("AMG acados uses a separate solver instance for each process. Use num_envs=1.")
        self.platform = AmgStateAndCommands(self.robot)
        self.stride = max(1, round(ControlParams.controlDt / self.dt))
        controller_dt = self.dt * self.stride
        inertia = np.diag(self.platform.dynamics.baseInertia)
        mass = self.platform.dynamics.totalMass
        if not np.isfinite([mass, *inertia]).all() or mass <= 0 or (inertia <= 0).any():
            raise ValueError("The loaded robot must have positive mass and base inertia.")
        mpc_cfg = MpcConfig()
        mpc_cfg.T = mpc_cfg.N * controller_dt
        self.body_guard = None
        if body_guard_margin is not None:
            self.body_guard = AmgBodyGuard(body_guard_margin, self.robot.cfg.prim_path)
            mpc_cfg.avoidEnabled = True
            mpc_cfg.avoidHardConstraint = True
            mpc_cfg.avoidHingeBeta = 25.0
            mpc_cfg.avoidWeight = 200.0
        self.build_directory = TemporaryDirectory(prefix="amg-ambench-", dir=build_dir)
        mpc = EeCentricMpc(mass, inertia, config=mpc_cfg, compileDir=self.build_directory.name)
        l1_cfg = L1Config()
        l1_cfg.enableArm = False  # Matches the 2026-11-20 shelf configuration.
        l1 = L1Adaptive(mass, inertia, controller_dt, numJoints=4, cfg=l1_cfg)
        self.tracker = AmgBenchmarkTracking(
            self.platform, mpc, l1, HoverReference(np.zeros(3)), controlDt=controller_dt,
        )
        self.tracker.body_guard = self.body_guard
        self.step_index = 0
        self.arm_targets = None
        self.mpc_retries = 0
        self.mpc_recoveries = 0
        self.last_mpc_retry_status = None
        self.recover_with_hold = recover_with_hold
        self.mpc_hold_recoveries = 0
        self.consecutive_hold_recoveries = 0

    def set_reference(self, position_w, quat_wxyz, gripper_opening):
        self.tracker.reference = HoverReference(as_numpy(position_w), as_numpy(quat_wxyz))
        self.tracker.reference.openGripper = float(gripper_opening)

    def compute_desired_wrench(self, obs):
        if self.step_index % self.stride == 0:
            time_s = self.step_index * self.dt
            if self.body_guard is not None:
                body = as_numpy(obs[0, :10])
                self.tracker.guard_state = (body[:3], body[7:10])
                self.body_guard.refresh(time_s, body[:3], self.platform.kin.quaternionToMatrix(body[3:7]))
            self._step_tracking(time_s)
            self.arm_targets = torch.as_tensor(self.platform.arm_targets, device=self.device,
                                               dtype=obs.dtype).reshape(1, 4)
        self.step_index += 1
        force_w = torch.as_tensor(self.platform.force_world, device=self.device, dtype=obs.dtype).reshape(1, 3)
        torque_b = torch.as_tensor(self.platform.torque_body, device=self.device, dtype=obs.dtype).reshape(1, 3)
        force_b = math_utils.quat_apply_inverse(obs[:, 3:7], force_w)
        return torch.cat((force_b, torque_b), dim=-1)

    def _step_tracking(self, time_s: float) -> None:
        tracker = self.tracker
        mpc = tracker.mpc
        previous_command = mpc.uCmdLast
        try:
            tracker.step(time_s, requireValidSolution=True)
        except MpcSolveError as error:
            self.mpc_retries += 1
            self.last_mpc_retry_status = error.solver_status
            mpc.reset()
            mpc.uCmdLast = previous_command
            try:
                tracker.step(time_s, requireValidSolution=True)
            except MpcSolveError:
                mpc.uCmdLast = previous_command
                if not self.recover_with_hold or previous_command is None or self.consecutive_hold_recoveries >= 3:
                    raise
                # Try a feasible hold from the current robot state. Never apply the
                # QP's failed output and keep the requested target for the next tick.
                reference = tracker.reference
                pos, quat, _ = self.platform.getEEPose()
                tracker.reference = HoverReference(pos, quat)
                tracker.reference.openGripper = reference.openGripper
                try:
                    mpc.reset()
                    mpc.uCmdLast = previous_command
                    state, _ = tracker.buildState()
                    for stage in range(mpc.cfg.N):
                        mpc.ocpSolver.set(stage, "x", state)
                        mpc.ocpSolver.set(stage, "u", tracker.uPrev)
                    mpc.ocpSolver.set(mpc.cfg.N, "x", state)
                    tracker.step(time_s, requireValidSolution=True)
                except MpcSolveError:
                    mpc.uCmdLast = previous_command
                    raise
                finally:
                    tracker.reference = reference
                self.mpc_hold_recoveries += 1
                self.consecutive_hold_recoveries += 1
                return
            self.mpc_recoveries += 1
        self.consecutive_hold_recoveries = 0

    def reset(self, default_root_state, env_ids):
        self.tracker.reset()
        self.tracker.arm_extension_start_x = None
        self.tracker.extraction_arm_deg = None
        self.tracker.base_follow_anchor = None
        self.tracker.base_follow_gain = 0.0
        if self.body_guard is not None:
            self.body_guard.reset()
        self.step_index = 0
        self.arm_targets = None
        self.last_output = None
        self.consecutive_hold_recoveries = 0
        self.last_mpc_retry_status = None


class AmgMpcPipeline(ControlPipeline):
    """Interpret AM-Bench wrist-pivot commands at the AMG fingertip control point."""

    def process(self, actions):
        self._update_ee_target(actions)
        io = self.env.robot_io
        quat_link = io.command_to_link_quat(self.ee_cmd_quat_w)
        offset_link = torch.zeros_like(self.ee_cmd_pos_w)
        offset_link[:, 0] = UamKinematics.toolOffset
        tool_pos = self.ee_cmd_pos_w + math_utils.quat_apply(quat_link, offset_link)
        jaw = io.compute_gripper_targets(actions[:, -1])
        self.controller.set_reference(tool_pos[0], quat_link[0], jaw[0, 0].item())
        output = self.controller.compute(self._body_state_observation(io.base_link_idx))
        return self._command(output, jaw, self.controller.arm_targets)

    def reset(self, default_root_state, env_ids):
        super().reset(default_root_state, env_ids)
        self.last_output = None
        self.last_command = None


def _rotor_spec(calibration: RotorCalibration) -> MultirotorSpecCfg:
    def layout_provider(device="cpu"):
        tensors = [torch.as_tensor(x, device=device, dtype=torch.float32)
                   for x in (calibration.positions_b, calibration.thrust_axes_b, calibration.spin_directions)]
        return RotorLayout(*tensors)

    return MultirotorSpecCfg(
        layout_provider=layout_provider,
        actuator=RotorActuatorCfg(
            thrust_limits=calibration.thrust_limits,
            reaction_torque_ratio=calibration.reaction_torque_ratio,
            propeller_radius=calibration.propeller_radius,
            response_time_constant_s=calibration.response_time_constant_s,
            normalized_acceleration_limit_per_s=calibration.normalized_acceleration_limit_per_s,
        ),
        fully_actuated=calibration.fully_actuated,
        aerodynamics=AerodynamicCfg(**calibration.aerodynamics) if calibration.aerodynamics is not None else None,
    )


def _camera(prefix: str, *, parent: str, prim_path: str) -> CameraCfg:
    values = CameraParams()
    return CameraCfg(
        prim_path=f"{prim_path}/Geometry/{parent}/Camera",
        update_period=1.0 / values.fps,
        width=getattr(values, prefix + "RgbWidth"),
        height=getattr(values, prefix + "RgbHeight"),
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=getattr(values, prefix + "FocalLength"),
            horizontal_aperture=values.aperture,
        ),
        offset=CameraCfg.OffsetCfg(pos=tuple(getattr(values, prefix + "Offset")),
                                  rot=tuple(getattr(values, prefix + "Rot")),
                                  convention="world"),
        update_latest_camera_pose=True,
    )


def _concretize_task_paths(cfg) -> None:
    """Bind single-env assets to env_0 without resolving lazy Kit class names."""
    for value in vars(cfg).values():
        entries = value if isinstance(value, (list, tuple)) else (value,)
        for entry in entries:
            if isinstance(entry, (AssetBaseCfg, SensorBaseCfg)):
                entry.prim_path = entry.prim_path.replace("/World/envs/env_.*/", "/World/envs/env_0/")


def environment_config(
    task: str, *, calibration=None, build_dir=None, device=None, ndt_scene_usd=None, overview_camera=False,
    body_guard_margin: float | None = None, recover_with_hold: bool = False,
):
    """Derive an AMG profile after the official task config has applied its post-init."""
    native = gym.spec(upstream_id(task))
    cfg = resolve_entry(native.kwargs["env_cfg_entry_point"])()
    if task == "NDT" and ndt_scene_usd is not None:
        cfg.scene_usd_cfg = cfg.scene_usd_cfg.replace(usd_path=str(ndt_scene_usd))
    profile = cfg.robot_profile
    template = profile.robot.asset
    settings = UamAssetCfg()
    if not ROBOT_USD.is_file():
        raise FileNotFoundError(f"Missing converted AMG asset {ROBOT_USD}; run prepare_ambench_robot.py.")
    positions = reset_joint_positions(template.init_state.joint_pos)
    velocities = dict(template.init_state.joint_vel)
    for name, sign in zip(ARM_JOINT_NAMES, ARM_RESET_SIGNS, strict=True):
        if name in velocities:
            velocities[name] *= sign
    asset = template.replace(
        spawn=sim_utils.UsdFileCfg(usd_path=str(ROBOT_USD)),
        # Lab 3 can expand the env regex to descendant prims when spawning assets.
        prim_path="/World/envs/env_0/Robot",
        # Keep the spawn at Robot and bind the physics view to the authored root.
        articulation_root_prim_path=f"/Geometry/{BASE_LINK}",
        init_state=template.init_state.replace(joint_pos=positions, joint_vel=velocities),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=list(ARM_JOINT_NAMES), stiffness=settings.armStiffness,
                damping=settings.armDamping, armature=settings.armature,
                joint_effort_limit=settings.effortLimit,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=list(FINGER_JOINT_NAMES), stiffness=settings.gripperStiffness,
                damping=settings.gripperDamping, armature=settings.armature,
                joint_effort_limit=settings.gripperEffortLimit,
            ),
        },
    )
    robot = profile.robot.replace(
        robot_id="amg_hexa",
        asset=asset,
        base_body_name=BASE_LINK,
        control_body_name=BASE_LINK,
        ee_body_name=END_EFFECTOR_LINK,
        arm_joint_names=ARM_JOINT_NAMES,
        end_effector=EndEffectorFrameCfg(
            tool_tip_offset_local=(UamKinematics.toolOffset, 0.0, 0.0),
            command_to_link_quat_wxyz=COMMAND_TO_LINK_WXYZ,
        ),
        gripper=GripperSpecCfg(
            joint_names=FINGER_JOINT_NAMES,
            open_joint_positions=(GripperConfig.openValue,) * 2,
            closed_joint_positions=(GripperConfig.closeValue,) * 2,
            joint_position_from_object_width=finger_position_for_width,
        ),
        multirotor=_rotor_spec(calibration) if calibration is not None else None,
    )
    cfg.robot_profile = profile.replace(
        robot=robot,
        base_camera=_camera("front", parent=BASE_LINK, prim_path=asset.prim_path),
        ee_camera=_camera("wrist", parent="ee_tool", prim_path=asset.prim_path),
        control=ControlPipelineCfg(
            class_type=AmgMpcPipeline,
            action_mode=ActionMode.ABSOLUTE_EE_POSE,
            controller=ControllerCfg(
                class_type=AmgWholeBodyController,
                params={
                    "build_dir": build_dir, "recover_with_hold": recover_with_hold or task == "CabinetPickPlace",
                    "body_guard_margin": body_guard_margin,
                },
            ),
        ),
    )
    cfg.scene.num_envs = 1
    if device is not None:
        cfg.sim.device = device
    if body_guard_margin is not None:
        cfg.sim.enable_scene_query_support = True
    cfg.num_rerenders_on_reset = 1
    cfg.enable_saturation = calibration is not None
    cfg.enable_aerodynamic_effects = calibration is not None and calibration.aerodynamics is not None
    cfg.enable_wind_effect = cfg.enable_aerodynamic_effects and any(
        calibration.aerodynamics.get("wind_force_w", (0.0, 0.0, 0.0))
    )
    if overview_camera:
        cfg.scene_camera_cfg = CameraCfg(
            prim_path=OVERVIEW_PRIM_PATH,
            width=OVERVIEW_WIDTH,
            height=OVERVIEW_HEIGHT,
            data_types=["rgb"],
            update_period=0.0,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=OVERVIEW_FOCAL_LENGTH,
                horizontal_aperture=OVERVIEW_APERTURE,
                clipping_range=(0.08, 40.0),
            ),
        )
    _concretize_task_paths(cfg)
    return cfg


def register_suite():
    """Register the twelve AMG variants alongside the untouched upstream variants."""
    for task in TASK_INSTRUCTIONS:
        target_id = amg_id(task)
        if target_id in gym.registry:
            continue
        native = gym.spec(upstream_id(task))
        original_type = resolve_entry(native.entry_point)
        overrides = {"robot_io_type": AmgRobotIO}
        if task == "FrameAssembly":
            overrides["use_composed_fixture_paths"] = True
        migrated_type = type(f"Amg{original_type.__name__}", (AmgEpisode, original_type), overrides)
        metadata = dict(native.kwargs)
        metadata["env_cfg_entry_point"] = partial(environment_config, task)
        if task in AMG_EXPERTS:
            metadata["scripted_policy_entry_point"] = AMG_EXPERTS[task]
        gym.register(id=target_id, entry_point=migrated_type, disable_env_checker=True, kwargs=metadata)


def sensor_observation(env, raw_observation, instruction):
    """Construct policy inputs without exposing upstream task, reward or scoring tensors."""
    robot = select_proprioception(raw_observation)
    state = raw_observation["policy"][0]["ee_quat"]
    robot["ee_quat"] = as_numpy(env.robot_io.link_to_command_quat(state.unsqueeze(0))[0])
    cameras = {}
    for label, camera in (("front", env.base_camera), ("wrist", env.ee_camera)):
        data = camera.data
        outputs = data.output
        axial_depth = outputs.get("distance_to_image_plane", outputs.get("depth"))
        if axial_depth is None:
            raise RuntimeError(f"{label} camera needs optical-axis depth (distance_to_image_plane).")
        depth = as_tensor(axial_depth)[0]
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        cameras[label] = {
            "rgb": as_numpy(as_tensor(outputs["rgb"])[0, ..., :3]),
            "depth_m": as_numpy(depth),
            "intrinsics": as_numpy(as_tensor(data.intrinsic_matrices)[0]),
            "position_m": as_numpy(as_tensor(data.pos_w)[0] - env.scene.env_origins[0]),
            "optical_quat_wxyz": as_numpy(xyzw_to_wxyz(as_tensor(data.quat_w_ros)[0])),
        }
        frame = getattr(camera, "frame", None)
        if frame is not None:
            cameras[label]["frame_id"] = int(as_tensor(frame)[0].item())
    return {"instruction": instruction, "robot": robot, "cameras": cameras}
