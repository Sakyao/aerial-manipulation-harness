"""Lab 3 proxy-array I/O; AMG MPC, L1 and local allocator remain unchanged."""
import numpy as np
import torch
from amg.isaac.uam import Uam
from amg.isaac.dynamics import UamDynamics


def tensor(value):
    return value if isinstance(value, torch.Tensor) else value.torch


def array(value):
    return tensor(value).detach().cpu().numpy().copy()


class AmgRobotIO(Uam):
    def __init__(self, robot, mount='below'):
        # Uam constructs dynamics from old tensor fields. Resolve ProxyArrays here instead.
        from .mount import MountedKinematics
        from .contract import ARM_JOINTS, FINGERS
        self.robot, self.device, self.kin = robot, robot.device, MountedKinematics(mount)
        self.baseBodyIdx = robot.body_names.index('base_link')
        self.armJointIndices = [robot.joint_names.index(n) for n in ARM_JOINTS]
        self.gripperJointIndices = [robot.joint_names.index(n) for n in FINGERS]
        self.dynamics = UamDynamics()
        self.dynamics.totalMass = float(array(robot.data.default_mass)[0].sum())
        inertia = array(robot.data.default_inertia)[0, self.baseBodyIdx]
        self.dynamics.baseInertia = inertia.reshape(3, 3) if inertia.size == 9 else np.diag(inertia)

    def getBasePose(self, envIdx=0):
        pos = array(self.robot.data.root_link_pos_w)[envIdx]
        xyzw = array(self.robot.data.root_link_quat_w)[envIdx]
        return pos, xyzw[[3, 0, 1, 2]]

    def getBaseVelocity(self, envIdx=0):
        return tuple(array(getattr(self.robot.data, name))[envIdx]
                     for name in ('root_lin_vel_w', 'root_lin_vel_b', 'root_ang_vel_b'))

    def getJointPositions(self, envIdx=0):
        return array(self.robot.data.joint_pos)[envIdx]

    def getJointVelocities(self, envIdx=0):
        return array(self.robot.data.joint_vel)[envIdx]

    def measured_tool_pose(self):
        """Physical wrist link plus the 150 mm local tool offset, independent of FK."""
        index = self.robot.body_names.index('manipulation_link4_roll_link')
        state = array(self.robot.data.body_link_state_w)[0,index]
        quat = state[3:7][[3,0,1,2]]
        rotation = self.kin.quaternionToMatrix(quat)
        return state[:3] + rotation @ np.array([self.kin.toolOffset,0.,0.]), quat

    def read_control_state(self):
        """Take one independent sample for the current decision and its trace."""
        pos, quat = self.getBasePose()
        joints = self.getJointPositions()
        arm, fingers = joints[self.armJointIndices], joints[self.gripperJointIndices]
        ee, eq, _ = self.kin.forwardKinematics(pos, quat, arm, self.kin.toolOffset)
        robot = dict(base_pos=pos, base_quat_wxyz=quat, tool_pos=ee, tool_quat_wxyz=eq,
                     arm_joint_pos=arm, arm_joint_vel=self.getArmJointVelocities(),
                     gripper_finger_m=float(np.mean(fingers)))
        return robot, fingers

    def observation(self):
        return self.read_control_state()[0]
