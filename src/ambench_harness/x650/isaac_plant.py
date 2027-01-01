"""Single floating X650 in Isaac Lab 3.0 / PhysX, with local rotor forces."""
import numpy as np
from scipy.spatial.transform import Rotation

from .physics_device import DEFAULT as DEFAULT_PHYSICS_DEVICE
from .allocation import KM, MAX_THRUST
from .model import ARM_JOINTS, GRIPPER_JOINTS, ROTOR_JOINTS, TILT_JOINTS, WORK_ARM


def _read(value):
    """Copy the single environment out of an Isaac Lab tensor or proxy."""
    tensor = getattr(value, "torch", value)
    if not hasattr(tensor, "detach"):
        import warp as wp
        tensor = wp.to_torch(tensor)
    return tensor[0].detach().cpu().numpy().astype(float, copy=True)


def _add_stock(cfg, sim_utils):
    """Unconstrained workpiece on a stand. No joint, pose updates or attachment."""
    from isaaclab.assets import RigidObjectCfg
    from .lift import CENTER, SIZE, MASS

    x, y, z = map(float, CENTER)
    cfg.stand = RigidObjectCfg(
        prim_path="/World/envs/env_0/Stand",
        spawn=sim_utils.CuboidCfg(size=(.28, .28, .10),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg()),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, z - SIZE[2]/2 - .05)))
    cfg.stock = RigidObjectCfg(
        prim_path="/World/envs/env_0/Stock",
        spawn=sim_utils.CuboidCfg(size=SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassCfg(mass=MASS),
            collision_props=sim_utils.UsdPhysicsCollisionCfg()),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, z + .002)))


class IsaacPlant:
    """The caller owns the running Kit application and the converted USD."""

    def __init__(self, model, usd_path, dt, device=DEFAULT_PHYSICS_DEVICE, stock_lift=False, *,
                 setup_scene=None, start_pos=(0., 0., 1.2), start_arm=WORK_ARM, start_grip=.0156):
        import carb.settings
        from .kit_runtime import confirm_reporting_off
        confirm_reporting_off(carb.settings.get_settings())
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab_physx.physics import PhysxCfg

        self.dt = dt
        self.tilting = model.variant == "tilt"
        self.spin = model.spin_signs
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=dt, device=device, physics=PhysxCfg(), gravity=(0., 0., -9.81),
            enable_scene_query_support=True, use_fabric=True))
        names = ARM_JOINTS + GRIPPER_JOINTS + (TILT_JOINTS if self.tilting else ())
        limits = [model.limits[name] for name in names]
        self.lower = np.array([lim.lower for lim in limits])
        self.upper = np.array([lim.upper for lim in limits])
        # Trial implicit servo gains. The effort and rate bounds come from the URDF.
        gains = [(450., 9.), (250., 4.), (70., .55), (2000., 7.), (2000., 7.)]
        if self.tilting:
            gains += [(12., .12)] * 4
        actuators = {
            name: ImplicitActuatorCfg(joint_names_expr=[name], stiffness=kp, damping=kd,
                                      effort_limit_sim=lim.effort, velocity_limit_sim=lim.velocity)
            for name, lim, (kp, kd) in zip(names, limits, gains)
        }
        actuators["rotors"] = ImplicitActuatorCfg(
            joint_names_expr=list(ROTOR_JOINTS), stiffness=0., damping=0.)
        initial = [*start_arm, start_grip, start_grip] + ([0.] * 4 if self.tilting else [])
        start_pos = tuple(map(float, start_pos))
        cfg = InteractiveSceneCfg(num_envs=1, env_spacing=5.)
        if setup_scene is not None:
            if stock_lift:
                raise ValueError("Choose either the lift fixture or a workcell")
            self.report = setup_scene(cfg, sim_utils)
        if stock_lift:
            from .lift import ARM
            initial[:5] = [*ARM.tolist(), .031, .031]
            _add_stock(cfg, sim_utils)
        cfg.robot = ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(usd_path=str(usd_path)),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=start_pos, rot=(0., 0., 0., 1.), joint_pos=dict(zip(names, initial)), joint_vel={}),
            actuators=actuators)
        self.scene = InteractiveScene(cfg)
        self.sim.reset()
        self.scene.reset()
        self.robot = robot = self.scene["robot"]
        self.joint_ids = [robot.joint_names.index(n) for n in names]
        mounts = [f"tilt_{i}_link" for i in range(4)] if self.tilting else ["base_link"]
        bodies = [f"rotor_{i}" for i in range(4)] + mounts
        self.body_ids = [robot.body_names.index(n) for n in bodies]
        self.forces = torch.zeros((1, len(bodies), 3), device=robot.device, dtype=torch.float32)
        from .physics_device import inspect_scene
        self.physx = inspect_scene(self.sim, self.forces, device)
        self.torques = torch.zeros_like(self.forces)
        self.targets = self.forces.new_zeros((1, len(robot.joint_names)))
        self.targets[0, self.joint_ids] = self.targets.new_tensor(initial)
        self.initial = self.targets.clone()
        self._initialize_robot(start_pos)

    def _initialize_robot(self, start_pos):
        robot = self.robot
        pose = self.targets.new_tensor([[*start_pos, 0., 0., 0., 1.]])  # xyzw
        robot.write_root_pose_to_sim_index(root_pose=pose)
        robot.write_root_velocity_to_sim_index(root_velocity=pose.new_zeros((1, 6)))
        robot.write_joint_state_to_sim_index(position=self.targets, velocity=self.targets.new_zeros(self.targets.shape))
        robot.actuators.target_command.set_position_index(value=self.targets, env_ids=[0])
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(self.dt)

    def reset_table(self, home, report, target):
        """New episode only. I1 and K1 randomize one free body on a fixed set."""
        from .workcell import root_position
        if target not in {"/World/stock", "/World/meat_can"}:
            raise ValueError("This scene needs a fresh stage")
        self.scene.reset()
        self.report = report
        self.forces.zero_()
        self.torques.zero_()
        self.targets.copy_(self.initial)
        stock = self.scene["stock"]
        xyz = root_position(report, target)
        w, x, y, z = report["rotations"][target]
        pose = self.targets.new_tensor([[*xyz, x, y, z, w]])
        stock.write_root_pose_to_sim_index(root_pose=pose)
        stock.write_root_velocity_to_sim_index(root_velocity=pose.new_zeros((1, 6)))
        self._initialize_robot(home)

    def state(self):
        data = self.robot.data
        rotation = Rotation.from_quat(_read(data.root_link_quat_w)).as_matrix()
        joints = _read(data.joint_pos)[self.joint_ids]
        return (_read(data.root_link_pos_w), rotation, rotation @ _read(data.root_link_lin_vel_b),
                _read(data.root_link_ang_vel_b), joints[:3], joints[3:5],
                joints[5:] if self.tilting else None)

    def stock_position(self):
        return _read(self.scene["stock"].data.root_link_pos_w)

    def stock_pose(self):
        return np.r_[self.stock_position(), _read(self.scene["stock"].data.root_link_quat_w)]

    def stock_mass(self):
        """Log the imported PhysX mass after evaluation, including auto-computed values."""
        data = self.scene["stock"].data
        value = getattr(data, "default_mass", None)
        return None if value is None else float(_read(value).item())

    def step(self, command, arm_target, grip_target):
        if (command.tilt is not None) != self.tilting:
            raise ValueError("Rotor command and X650 variant disagree")
        desired = np.r_[arm_target, grip_target, grip_target]
        if self.tilting:
            desired = np.r_[desired, command.tilt]
        desired = np.clip(desired, self.lower, self.upper)
        self.targets[0, self.joint_ids] = self.targets.new_tensor(desired)
        self.robot.actuators.target_command.set_position_index(value=self.targets, env_ids=[0])

        # All thrust axes are local +Z. Motor drag acts on the non-spinning
        # mounts so that the passive rotor joints cannot absorb the yaw moment.
        thrust = np.clip(command.thrust, 0., MAX_THRUST)
        drag = -KM * self.spin * thrust
        self.forces[0, :4, 2] = self.forces.new_tensor(thrust)
        self.torques[0, 4:, 2] = self.torques.new_tensor(drag if self.tilting else [drag.sum()])
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self.forces, torques=self.torques, body_ids=self.body_ids)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.dt)

    def close(self):
        self.sim.stop()
        self.sim.clear_instance()
