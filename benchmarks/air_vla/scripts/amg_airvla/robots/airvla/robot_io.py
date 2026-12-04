"""Seven-joint native robot I/O; no root state writes during a rollout."""
import numpy as np
from types import SimpleNamespace
from ...robot_io import AmgRobotIO, array
from .kinematics import PandaKinematics
from .profile import ARM_JOINTS, FINGERS

class NativeRobotIO(AmgRobotIO):

    def __init__(self, robot, asset):
        self.asset = asset
        self.robot = robot
        self.device = robot.device
        self.kin = PandaKinematics(asset)
        self.baseBodyIdx = robot.body_names.index('chassis')
        self.armJointIndices = [robot.joint_names.index(n) for n in ARM_JOINTS]
        self.gripperJointIndices = [robot.joint_names.index(n) for n in FINGERS]
        self.masses = array(robot.data.default_mass)[0]
        self.dynamics = SimpleNamespace(totalMass=float(self.masses.sum()))

    def measured_tool_pose(self):
        i = self.robot.body_names.index('panda_hand')
        state = array(self.robot.data.body_link_state_w)[0, i]
        r = self.kin.quaternionToMatrix(state[3:7][[3, 0, 1, 2]])
        return (state[:3] + r @ np.array([0, 0, self.kin.toolOffset]), self.kin.matrixToQuaternion(r @ self.kin.tool_rotation))

    def com_body(self):
        """Read the aggregate physical COM in the chassis frame."""
        pos, q = self.getBasePose()
        positions = array(self.robot.data.body_com_pos_w)[0]
        com = np.sum(positions * self.masses[:, None], axis=0) / self.masses.sum()
        return self.kin.quaternionToMatrix(q).T @ (com - pos)

