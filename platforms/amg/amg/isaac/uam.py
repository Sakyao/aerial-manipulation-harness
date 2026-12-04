"""Runtime wrapper around the hexa_scorpion IsaacLab articulation.

This class owns the mapping between our high-level state (base pose/velocity, arm joint
angles, end-effector pose) and the IsaacLab articulation API. It intentionally does not
own the simulation context; the caller steps the simulation.

Conventions:
- base quaternion uses (w, x, y, z); IsaacLab data uses (x, y, z, w) internally
- base wrench is applied in the body frame by default
- arm joints are the four "arm_link*_pitch/roll_joint" DOFs
"""

import numpy as np
import torch

from amg.core.model.kinematics import UamKinematics
from amg.isaac.dynamics import UamDynamics

ARM_JOINT_NAMES = [
    "arm_link1_pitch_joint",
    "arm_link2_pitch_joint",
    "arm_link3_pitch_joint",
    "arm_link4_roll_joint",
]
GRIPPER_JOINT_NAMES = ["arm_lfinger_joint", "arm_rfinger_joint"]


class Uam:
    def __init__(self, robot, kin=None):
        self.robot = robot
        self.kin = kin if kin is not None else UamKinematics()
        self.device = robot.device
        self.baseBodyIdx = robot.body_names.index("base_link")
        self.armJointIndices = [robot.joint_names.index(n) for n in ARM_JOINT_NAMES]
        self.gripperJointIndices = [robot.joint_names.index(n) for n in GRIPPER_JOINT_NAMES]
        self.dynamics = UamDynamics.fromArticulation(robot)

    def getBasePose(self, envIdx=0):
        pos = self.robot.data.root_pos_w[envIdx].cpu().numpy()
        quatXyzw = self.robot.data.root_quat_w[envIdx].cpu().numpy()
        quat = np.array([quatXyzw[3], quatXyzw[0], quatXyzw[1], quatXyzw[2]])
        return pos, quat

    def getBaseVelocity(self, envIdx=0):
        linBody = self.robot.data.root_lin_vel_b[envIdx].cpu().numpy()
        angBody = self.robot.data.root_ang_vel_b[envIdx].cpu().numpy()
        linWorld = self.robot.data.root_lin_vel_w[envIdx].cpu().numpy()
        return linWorld, linBody, angBody

    def getJointPositions(self, envIdx=0):
        return self.robot.data.joint_pos[envIdx].cpu().numpy()

    def getJointVelocities(self, envIdx=0):
        return self.robot.data.joint_vel[envIdx].cpu().numpy()

    def getArmJointPositions(self, envIdx=0):
        return self.getJointPositions(envIdx)[self.armJointIndices]

    def getArmJointVelocities(self, envIdx=0):
        return self.getJointVelocities(envIdx)[self.armJointIndices]

    def getGripperPosition(self, envIdx=0):
        return float(np.mean(self.getJointPositions(envIdx)[self.gripperJointIndices]))

    def getEEPose(self, envIdx=0, toolOffset=None):
        pos, quat = self.getBasePose(envIdx)
        joints = self.getArmJointPositions(envIdx)
        eePos, eeQuat, eeRot = self.kin.forwardKinematics(pos, quat, joints, toolOffset)
        return eePos, eeQuat, eeRot

    def applyBaseWrench(self, forceWorld, torqueBody, envIdx=0):
        self.applyBaseWrenchMixed(forceWorld, torqueBody, envIdx=envIdx)

    def applyBaseWrenchMixed(self, forceWorld, torqueBody, envIdx=0):
        composer = self.robot.permanent_wrench_composer
        composer.reset()
        forces = torch.tensor(forceWorld, dtype=torch.float32, device=self.device).reshape(1, 1, 3)
        torques = torch.tensor(torqueBody, dtype=torch.float32, device=self.device).reshape(1, 1, 3)
        composer.add_forces_and_torques_index(
            forces, None, body_ids=[self.baseBodyIdx], env_ids=[envIdx], is_global=True
        )
        composer.add_forces_and_torques_index(
            None, torques, body_ids=[self.baseBodyIdx], env_ids=[envIdx], is_global=False
        )

    def setArmJointTargets(self, positions, envIdx=0):
        values = torch.tensor(positions, dtype=torch.float32, device=self.device).reshape(1, -1)
        self.robot.actuators.target_command.set_position_index(
            value=values, joint_ids=self.armJointIndices, env_ids=[envIdx]
        )

    def setGripperTargets(self, openValue, envIdx=0):
        values = torch.full((1, len(self.gripperJointIndices)), float(openValue), dtype=torch.float32, device=self.device)
        self.robot.actuators.target_command.set_position_index(
            value=values, joint_ids=self.gripperJointIndices, env_ids=[envIdx]
        )
