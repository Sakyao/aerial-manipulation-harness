"""Forward kinematics for the hexa_scorpion 4-DoF aerial manipulator.

The chain and joint axes mirror the MuJoCo model (and the converted USD asset). The same
direct transformation chain is used by the UMI-on-Air reference MPC, so keeping it
identical lets us reuse their tuned controller and compare results.

Frame conventions:
- base position/attitude are in the world frame (position in meters, quaternion as (w,x,y,z))
- joint angles are radians in the order [link1_pitch, link2_pitch, link3_pitch, link4_roll]
- the returned end-effector pose is in the world frame

The manipulator root frame is the ``base_link`` body frame. The end-effector is the
grasp point between the two fingertips, located at ``toolOffset`` along the link4
x-axis (0.15 m by default, matching the UMI-on-Air reference).
"""

import numpy as np
from scipy.spatial.transform import Rotation


class UamKinematics:
    armBase = np.array([0.088, 0.0, 0.0])
    link1Offset = np.array([0.0, 0.0, 0.06475])
    link2Offset = np.array([-0.3795, 0.0, 0.059])
    link3Offset = np.array([0.4475, 0.0, 0.0])
    link4Offset = np.array([0.071, 0.0, 0.0])
    toolOffset = 0.15

    def rotationX(self, angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    def rotationY(self, angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    def rotationZ(self, angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def quaternionToMatrix(self, quat):
        w, x, y, z = quat
        return Rotation.from_quat([x, y, z, w]).as_matrix()

    def matrixToQuaternion(self, matrix):
        xyzw = Rotation.from_matrix(matrix).as_quat()
        return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])

    def eulerZyxFromQuaternion(self, quat):
        rot = self.quaternionToMatrix(quat)
        pitch = np.arcsin(np.clip(-rot[2, 0], -1.0, 1.0))
        roll = np.arctan2(rot[2, 1], rot[2, 2])
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        return np.array([roll, pitch, yaw])

    def forwardKinematics(self, basePos, baseQuat, jointAngles, toolOffset=None):
        if toolOffset is None:
            toolOffset = self.toolOffset
        baseRot = self.quaternionToMatrix(baseQuat)
        q1, q2, q3, q4 = jointAngles

        rotJoint1 = self.rotationY(q1)

        posLink1 = self.armBase + self.link1Offset
        posLink2 = posLink1 + rotJoint1 @ self.link2Offset

        rotLink2 = rotJoint1 @ self.rotationX(np.pi / 2.0) @ self.rotationZ(q2)
        posLink3 = posLink2 + rotLink2 @ self.link3Offset

        rotLink3 = rotLink2 @ self.rotationZ(q3)
        posLink4 = posLink3 + rotLink3 @ self.link4Offset

        rotLink4 = rotLink3 @ self.rotationX(-q4)
        posTool = posLink4 + rotLink4 @ np.array([toolOffset, 0.0, 0.0])

        eePos = baseRot @ posTool + np.asarray(basePos)
        eeRot = baseRot @ rotLink4
        eeQuat = self.matrixToQuaternion(eeRot)
        return eePos, eeQuat, eeRot