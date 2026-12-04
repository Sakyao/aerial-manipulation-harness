"""Base-only closed-loop controller for navigation/exploration.

The camera-carrying base tracks the planned path; the arm is not an MPC decision
variable. It is held at the configured stowed posture by a rate-limited position
target, and the gripper stays open. This is the control path for avoid/explore.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from amg.core.model.gripper import GripperConfig
from amg.core.model.kinematics import UamKinematics
from amg.platform import checkPlatformContract


class BaseTrackingController:
    armVelLimitDeg = [5.0, 5.0, 10.0, 10.0]

    def __init__(self, platform, mpc, l1, reference, controlDt=None, kin=None,
                 avoidance=None, armDeg=None):
        checkPlatformContract(platform)
        self.platform = platform
        self.kin = kin if kin is not None else UamKinematics()
        self.mpc = mpc
        self.l1 = l1
        self.reference = reference
        self.avoidance = avoidance
        self.controlDt = controlDt if controlDt is not None else mpc.cfg.T / mpc.cfg.N
        self.uPrev = np.zeros(mpc.nu)
        self.lastForce = np.zeros(3)
        self.lastTorque = np.zeros(3)
        self.lastArmCmd = None
        self.lastGripper = GripperConfig.openValue
        self.lastClearance = None
        if armDeg is None:
            armDeg = [30.0, 32.0, 0.0, 0.0]
        self.armRad = np.deg2rad(np.asarray(armDeg, dtype=np.float64))

    def reset(self):
        self.mpc.reset()
        self.l1.reset()
        self.uPrev = np.zeros(self.mpc.nu)
        self.lastForce = np.zeros(3)
        self.lastTorque = np.zeros(3)
        self.lastArmCmd = None
        self.lastGripper = GripperConfig.openValue
        self.lastClearance = None

    def buildState(self):
        basePos, baseQuat = self.platform.getBasePose()
        linWorld, _, angBody = self.platform.getBaseVelocity()
        baseEuler = self.kin.eulerZyxFromQuaternion(baseQuat)
        return np.concatenate([basePos, linWorld, baseEuler, angBody]), baseQuat

    def referenceYaw(self, t=None):
        if t is not None and hasattr(self.reference, "yawAt"):
            return float(self.reference.yawAt(float(t)))
        quat = np.asarray(self.reference.levelQuat, dtype=np.float64).reshape(4)
        return float(Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_euler("xyz")[2])

    def sampleReferences(self, t):
        times = t + self.controlDt * np.arange(self.mpc.cfg.N)
        baseRefs = []
        velRefs = []
        yawRefs = []
        for tk in times:
            basePos = np.asarray(self.reference.position(float(tk)), dtype=np.float64)
            baseRefs.append(basePos)
            try:
                vel = np.asarray(self.reference.velocity(float(tk)), dtype=np.float64)
            except Exception:
                h = 0.05
                vel = (np.asarray(self.reference.position(float(tk) + h), dtype=np.float64)
                       - np.asarray(self.reference.position(float(tk) - h), dtype=np.float64)) / (2.0 * h)
            velRefs.append(vel)
            yawRefs.append(self.referenceYaw(float(tk)))
        return np.asarray(baseRefs), np.asarray(velRefs), np.asarray(yawRefs)

    def armHoldCommand(self, armPos):
        limit = np.deg2rad(np.asarray(self.armVelLimitDeg, dtype=np.float64)) * self.controlDt
        return armPos + np.clip(self.armRad - armPos, -limit, limit)

    def buildAvoidanceArgs(self, baseRefs):
        cfg = getattr(self.mpc, "cfg", None)
        if cfg is None or not getattr(cfg, "avoidEnabled", False) or self.avoidance is None:
            return {}
        esdfBase, clearance = self.avoidance.sampleBaseEsdfHorizon(
            baseRefs, cfg.avoidClearance)
        self.lastClearance = self.avoidance.lastClearance
        return {"esdfBase": esdfBase, "clearance": clearance}

    def step(self, t):
        x0, _ = self.buildState()
        baseRefs, velRefs, yawRefs = self.sampleReferences(t)
        avoidArgs = self.buildAvoidanceArgs(baseRefs)
        result = self.mpc.optimize(x0, baseRefs, velRefs, yawRefs,
                                   self.uPrev, **avoidArgs)
        self.uPrev = result["uOpt"][0].copy()

        _, _, angBody = self.platform.getBaseVelocity()
        linWorld = x0[3:6]
        force, torque = self.l1.compensateDrone(
            result["force"], result["torque"], linWorld, angBody)
        armCmd = self.armHoldCommand(self.platform.getArmJointPositions())

        self.platform.applyBaseWrench(force, torque)
        self.platform.setArmJointTargets(armCmd)
        gripperTarget = self.reference.gripperAt(t) if hasattr(self.reference, "gripperAt") else GripperConfig.openValue
        self.platform.setGripperTargets(gripperTarget)
        self.lastForce = np.asarray(force, dtype=np.float64)
        self.lastTorque = np.asarray(torque, dtype=np.float64)
        self.lastArmCmd = np.asarray(armCmd, dtype=np.float64)
        self.lastGripper = float(gripperTarget)
        return result

    def holdCommand(self):
        self.platform.applyBaseWrench(self.lastForce, self.lastTorque)
        if self.lastArmCmd is not None:
            self.platform.setArmJointTargets(self.lastArmCmd)
        self.platform.setGripperTargets(self.lastGripper)