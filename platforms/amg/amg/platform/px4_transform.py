"""Coordinate, unit and allocation-scale transforms between the control core and PX4.

The control core works in a world frame with z up (ENU-like) and a body frame with z pointing
up (FLU); it commands a physical wrench (force in Newtons in the world frame, torque in Nm in
the body frame). PX4's ``thrust_and_torque`` offboard interface expects a *normalised* wrench
in the body FRD frame.

Two conversions are needed:

1. Frame: world ENU <-> PX4 NED and body FLU <-> PX4 FRD.
2. Scale: the control allocator maps its dimensionless setpoint ``c`` to physical wrench via
   ``W_phys = thrustMax * (c ./ scale)``, where ``scale`` is derived from the rotor geometry
   exactly as ``ControlAllocationPseudoInverse`` does. Hence ``c = scale .* W_phys / thrustMax``.

Both ENU->NED and FLU->FRD are 180-degree rotations, so torque (an axial vector) transforms
like a regular vector under them.
"""

import numpy as np
from scipy.spatial.transform import Rotation


class FrameConvention:
    ENU_TO_NED = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    FLU_TO_FRD = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])

    @classmethod
    def quatToMatrix(cls, quatWxyz):
        w, x, y, z = quatWxyz
        return Rotation.from_quat([x, y, z, w]).as_matrix()

    @classmethod
    def matrixToQuat(cls, matrix):
        xyzw = Rotation.from_matrix(matrix).as_quat()
        return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])

    @classmethod
    def quatEnuFluToNedFrd(cls, quatEnuFluWxyz):
        rotEnuFlu = cls.quatToMatrix(quatEnuFluWxyz)
        rotNedFrd = cls.ENU_TO_NED @ rotEnuFlu @ cls.FLU_TO_FRD
        return cls.matrixToQuat(rotNedFrd)

    @classmethod
    def bodyRateFluToFrd(cls, rateFlu):
        return cls.FLU_TO_FRD @ np.asarray(rateFlu, dtype=np.float64)

    @classmethod
    def forceEnuToBodyFrd(cls, forceEnu, baseQuatWxyz):
        rotWorldBody = cls.quatToMatrix(baseQuatWxyz)
        forceFlu = rotWorldBody.T @ np.asarray(forceEnu, dtype=np.float64)
        return cls.FLU_TO_FRD @ forceFlu

    @classmethod
    def torqueFluToFrd(cls, torqueFlu):
        return cls.FLU_TO_FRD @ np.asarray(torqueFlu, dtype=np.float64)


class Px4Allocation:
    NORMALIZE_EPS = 1e-3
    THRUST_EPS = float(np.finfo(np.float32).eps)

    def __init__(self, rotorPositions, rotorAxes, rotorCt, rotorKm, thrustMax, normalizeRpy=True, reversible=False):
        self.rotorPositions = np.asarray(rotorPositions, dtype=np.float64)
        self.rotorAxes = np.asarray(rotorAxes, dtype=np.float64)
        self.rotorCt = np.asarray(rotorCt, dtype=np.float64)
        self.rotorKm = np.asarray(rotorKm, dtype=np.float64)
        self.thrustMax = float(thrustMax)
        self.normalizeRpy = bool(normalizeRpy)
        self.reversible = bool(reversible)
        self.effectiveness = self.buildEffectiveness()
        self.scales = self.computeScale()

    def buildEffectiveness(self):
        numRotors = self.rotorPositions.shape[0]
        effectiveness = np.zeros((6, numRotors))
        for i in range(numRotors):
            axis = self.rotorAxes[i]
            axis = axis / np.linalg.norm(axis)
            ct = self.rotorCt[i]
            km = self.rotorKm[i]
            thrust = ct * axis
            moment = ct * np.cross(self.rotorPositions[i], axis) - ct * km * axis
            effectiveness[0:3, i] = moment
            effectiveness[3:6, i] = thrust
        return effectiveness

    def computeScale(self):
        mix = np.linalg.pinv(self.effectiveness)
        scale = np.ones(6)
        if self.normalizeRpy:
            numNonZeroRoll = int(np.sum(np.abs(mix[:, 0]) > self.NORMALIZE_EPS))
            numNonZeroPitch = int(np.sum(np.abs(mix[:, 1]) > self.NORMALIZE_EPS))
            rollScale = 1.0
            if numNonZeroRoll > 0:
                rollScale = np.sqrt(np.sum(mix[:, 0] ** 2) / (numNonZeroRoll / 2.0))
            pitchScale = 1.0
            if numNonZeroPitch > 0:
                pitchScale = np.sqrt(np.sum(mix[:, 1] ** 2) / (numNonZeroPitch / 2.0))
            scale[0] = max(rollScale, pitchScale)
            scale[1] = scale[0]
            scale[2] = float(np.max(mix[:, 2]))
        scale[5] = 1.0
        for axisIdx in (2, 1, 0):
            column = mix[:, 3 + axisIdx]
            normSum = float(np.sum(np.abs(column)))
            numNonZero = int(np.sum(np.abs(column) > self.THRUST_EPS))
            if numNonZero > 0:
                scale[3 + axisIdx] = normSum / numNonZero
            else:
                scale[3 + axisIdx] = scale[5]
        return scale

    def wrenchFrdToSetpoint(self, wrenchFrd):
        return self.scales * np.asarray(wrenchFrd, dtype=np.float64) / self.thrustMax

    def motorCommands(self, wrenchFrd):
        mix = np.linalg.pinv(self.effectiveness)
        mixNorm = mix / self.scales
        setpoint = self.wrenchFrdToSetpoint(wrenchFrd)
        commands = mixNorm @ setpoint
        low = -1.0 if self.reversible else 0.0
        return np.clip(commands, low, 1.0)

    def wrenchFromMotors(self, commands):
        return self.thrustMax * (self.effectiveness @ np.asarray(commands, dtype=np.float64))