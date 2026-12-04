"""PX4-in-the-loop backend for the Isaac co-simulation.

The controller still commands a physical wrench (world force + body FLU torque). This backend
routes that wrench through PX4's control allocation: it computes the 6 motor commands with
:class:`Px4Allocation` (a bit-exact replica of PX4's ``ControlAllocationPseudoInverse``,
including motor saturation), reconstructs the realised wrench, and applies it to the
Isaac base. Optionally it also publishes the thrust/torque setpoint to a live PX4 over DDS.

State, arm and gripper are delegated to the wrapped :class:`Uam` (Isaac plant). This keeps the
controller unchanged while making PX4 the base actuation backend.

Two modes:
  * ``transport is None`` -- the motor commands are computed locally by :class:`Px4Allocation`
    (an offline, bit-exact replica of PX4's allocator).
  * ``transport is not None`` -- the setpoint is sent to a live PX4 (via the bridge) and the
    motor commands published back by PX4's own allocator are used; if none are available yet the
    local replica is used as a fallback (``lastMotorsSource`` records which was used).
"""

import numpy as np

from amg.platform.base import PlatformInterface
from amg.platform.px4_transform import FrameConvention


class Px4RotorBackend(PlatformInterface):
    def __init__(self, uam, allocation, transport=None, hil=None):
        self.uam = uam
        self.allocation = allocation
        self.transport = transport
        self.hil = hil
        self.robot = uam.robot
        self.kin = uam.kin
        self.dynamics = uam.dynamics
        self.device = uam.device
        self.lastMotors = None
        self.lastSetpoint = None
        self.lastWrenchFrd = None
        self.lastMotorsSource = "local"
        self.liveMotorCount = 0

    def getBasePose(self, envIdx=0):
        return self.uam.getBasePose(envIdx)

    def getBaseVelocity(self, envIdx=0):
        return self.uam.getBaseVelocity(envIdx)

    def getArmJointPositions(self, envIdx=0):
        return self.uam.getArmJointPositions(envIdx)

    def getArmJointVelocities(self, envIdx=0):
        return self.uam.getArmJointVelocities(envIdx)

    def getGripperPosition(self, envIdx=0):
        return self.uam.getGripperPosition(envIdx)

    def getEEPose(self, toolOffset=None, envIdx=0):
        return self.uam.getEEPose(envIdx=envIdx, toolOffset=toolOffset)

    def applyBaseWrench(self, forceWorld, torqueBodyFlu, envIdx=0):
        pos, quat = self.uam.getBasePose(envIdx)
        forceFrd = FrameConvention.forceEnuToBodyFrd(forceWorld, quat)
        torqueFrd = FrameConvention.torqueFluToFrd(torqueBodyFlu)
        wrenchFrd = np.concatenate([torqueFrd, forceFrd])
        self.lastWrenchFrd = wrenchFrd

        commands = self.allocation.motorCommands(wrenchFrd)
        self.lastMotors = commands
        setpoint = self.allocation.wrenchFrdToSetpoint(wrenchFrd)
        self.lastSetpoint = setpoint

        self.lastMotorsSource = "local"
        if self.transport is not None:
            self.transport.sendSetpoint(setpoint)
            liveMotors = self.transport.waitForMotors()
            if liveMotors is not None:
                candidate = np.asarray(liveMotors, dtype=np.float64)[0: len(self.allocation.rotorPositions)]
                if np.all(np.isfinite(candidate)):
                    commands = candidate
                    self.lastMotors = commands
                    self.lastMotorsSource = "px4"
                    self.liveMotorCount += 1

        realised = self.allocation.wrenchFromMotors(commands)
        torqueFrdRealised = realised[0:3]
        forceFrdRealised = realised[3:6]
        torqueFlu = FrameConvention.FLU_TO_FRD @ torqueFrdRealised
        forceFlu = FrameConvention.FLU_TO_FRD @ forceFrdRealised
        rotWorldBody = FrameConvention.quatToMatrix(quat)
        forceWorldRealised = rotWorldBody @ forceFlu
        self.uam.applyBaseWrenchMixed(forceWorldRealised, torqueFlu, envIdx=envIdx)

    def setArmJointTargets(self, positions, envIdx=0):
        self.uam.setArmJointTargets(positions, envIdx=envIdx)

    def setGripperTargets(self, openValue, envIdx=0):
        self.uam.setGripperTargets(openValue, envIdx=envIdx)

    def onPhysicsStep(self, dt):
        if self.hil is not None:
            self.hil.update(self.uam, dt)
