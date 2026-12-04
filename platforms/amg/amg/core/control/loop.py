"""Closed-loop control: whole-body MPC + L1 adaptive, driving the IsaacLab UAM.

The controller reads the articulation state, builds the MPC state vector, samples the
end-effector reference over the horizon, solves the OCP, applies the L1 compensation and
writes the wrench + joint + gripper targets. The simulation is stepped by the caller at
the physics rate; this controller is intended to be called at the (lower) control rate.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from amg.core.model.gripper import GripperConfig
from amg.core.model.kinematics import UamKinematics
from amg.platform import checkPlatformContract


class MpcSolveError(RuntimeError):
    def __init__(self, message, *, solver_status=None):
        super().__init__(message)
        self.solver_status = solver_status


class EeTrackingController:
    def __init__(self, platform, mpc, l1, reference, controlDt=None, horizon=None, kin=None, avoidance=None):
        checkPlatformContract(platform)
        self.platform = platform
        self.kin = kin if kin is not None else UamKinematics()
        self.mpc = mpc
        self.l1 = l1
        self.reference = reference
        self.avoidance = avoidance
        self.controlDt = controlDt if controlDt is not None else mpc.cfg.T / mpc.cfg.N
        self.horizon = horizon if horizon is not None else mpc.cfg.N
        self.uPrev = np.zeros(mpc.nu)
        self.lastForce = np.zeros(3)
        self.lastTorque = np.zeros(3)
        self.lastArmCmd = None
        self.lastGripper = GripperConfig.openValue
        self.lastClearance = None
        self.terminalArmHold = None

    def reset(self):
        self.mpc.reset()
        self.l1.reset()
        self.uPrev = np.zeros(self.mpc.nu)
        self.lastForce = np.zeros(3)
        self.lastTorque = np.zeros(3)
        self.lastArmCmd = None
        self.lastGripper = GripperConfig.openValue
        self.lastClearance = None
        self.terminalArmHold = None

    def gripperTarget(self, t):
        if hasattr(self.reference, "gripperAt"):
            return self.reference.gripperAt(t)
        return GripperConfig.openValue

    def buildState(self):
        basePos, baseQuat = self.platform.getBasePose()
        linWorld, _, angBody = self.platform.getBaseVelocity()
        armPos = self.platform.getArmJointPositions()
        baseEuler = self.kin.eulerZyxFromQuaternion(baseQuat)
        return np.concatenate([basePos, linWorld, baseEuler, angBody, armPos]), baseQuat

    def sampleReferences(self, t):
        times = t + self.controlDt * np.arange(self.horizon)
        eePosRefs = np.array([self.reference.position(float(tk)) for tk in times])
        if getattr(self.reference, "timeVaryingYaw", False) and self.avoidance is None:
            eeQuatRefs = np.array([self.reference.levelQuatAt(float(tk)) for tk in times])
            basePosRefs = np.array([self.reference.baseAt(float(tk)) for tk in times])
            return eePosRefs, eeQuatRefs, basePosRefs
        eeQuatRefs = np.tile(self.reference.levelQuat, (self.horizon, 1))
        basePosRefs = self.terminalBaseReferences(eePosRefs, eeQuatRefs)
        return eePosRefs, eeQuatRefs, basePosRefs

    def terminalActive(self):
        return self.avoidance is not None and bool(getattr(self.avoidance, "terminalPlan", False))

    def alignTransitYaw(self, t):
        # During transit the camera must face the local path tangent, not only the tangent
        # sampled when the plan was created. Scan/hold and terminal phases own their yaw.
        if self.avoidance is None or self.terminalActive():
            return
        if bool(getattr(self.avoidance, "holdMode", False)):
            return
        if bool(getattr(self.avoidance, "holdYaw", False)):
            return
        if not hasattr(self.reference, "position") or not hasattr(self.avoidance, "applyYaw"):
            return
        try:
            speed = float(np.linalg.norm(self.reference.velocity(t)))
        except Exception:
            speed = 0.0
        if speed < 0.15:
            return
        ahead = np.asarray(self.reference.position(float(t) + 0.6), dtype=np.float64) - \
            np.asarray(self.reference.position(float(t)), dtype=np.float64)
        if float(np.hypot(ahead[0], ahead[1])) < 0.08:
            return
        self.avoidance.applyYaw(float(np.arctan2(ahead[1], ahead[0])), t)

    def terminalBaseReferences(self, eePosRefs, eeQuatRefs):
        # The base-to-EE offset is expressed in the yawed body frame. Rotating only in the
        # terminal phase leaves the base reference pointing in the wrong world direction for
        # every non-zero yaw, forcing the arm to absorb the mismatch. That mismatch is largest
        # during hover scans, where the yaw reference sweeps while the EE position is held.
        eePosRefs = np.asarray(eePosRefs, dtype=np.float64)
        quat = np.asarray(eeQuatRefs[0], dtype=np.float64).reshape(4)
        yaw = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_euler("xyz")[2]
        offset = Rotation.from_euler("z", yaw).apply(self.mpc.defaultEeOffset)
        baseRefs = eePosRefs - offset[None, :]
        avoidance = self.avoidance
        if not self.terminalActive():
            return baseRefs
        goal = getattr(avoidance, "goal", None)
        if goal is None:
            return baseRefs
        goal = np.asarray(goal, dtype=np.float64).reshape(3)
        terminalBase = goal - offset
        distances = np.linalg.norm(eePosRefs - goal, axis=1)
        blend = np.clip((2.0 - distances) / 2.0, 0.0, 1.0)
        return baseRefs + blend[:, None] * (terminalBase[None, :] - baseRefs)

    def guardGoalHoldArm(self, armCmd):
        if not self.terminalActive():
            self.terminalArmHold = None
            return armCmd
        if self.terminalArmHold is not None:
            return self.terminalArmHold.copy()
        avoidance = self.avoidance
        goal = getattr(avoidance, "goal", None)
        if goal is None:
            return armCmd
        eePos, _, _ = self.platform.getEEPose(toolOffset=self.kin.toolOffset)
        tolerance = float(getattr(getattr(avoidance, "cfg", None), "goalTolerance", 0.15))
        if np.linalg.norm(np.asarray(eePos) - np.asarray(goal)) < 0.5 * tolerance:
            self.terminalArmHold = np.asarray(armCmd, dtype=np.float64).copy()
        return armCmd

    def step(self, t, requireValidSolution=False):
        x0, _ = self.buildState()
        self.alignTransitYaw(t)
        eePosRefs, eeQuatRefs, basePosRefs = self.sampleReferences(t)
        avoidArgs = self.buildAvoidanceArgs(eePosRefs, basePosRefs)
        if getattr(self.reference, "timeVaryingYaw", False) and self.avoidance is None:
            times = t + self.controlDt * np.arange(self.horizon)
            avoidArgs["armPosRefs"] = np.array([self.reference.armAt(float(tk)) for tk in times])
        terminalGate = 1.0 if self.terminalActive() else 0.0
        result = self.mpc.optimize(x0, eePosRefs, eeQuatRefs, self.uPrev,
                                   basePosRefs=basePosRefs, terminalGate=terminalGate,
                                   **avoidArgs)
        if requireValidSolution:
            status = int(result["status"])
            finite = all(np.isfinite(command).all() for command in (
                result["uOpt"][0], result["force"], result["torque"], result["armCmd"],
            ))
            if status != 0 or not finite:
                raise MpcSolveError(
                    f"rollout stopped at {t:.2f} s: MPC status={status}, finite={finite}", solver_status=status,
                )
        self.uPrev = result["uOpt"][0].copy()

        _, _, angBody = self.platform.getBaseVelocity()
        linWorld = x0[3:6]
        force, torque = self.l1.compensateDrone(result["force"], result["torque"], linWorld, angBody)
        armCmd = self.l1.compensateArm(result["armCmd"], self.platform.getArmJointPositions(), self.platform.getArmJointVelocities())
        armCmd = self.guardGoalHoldArm(armCmd)

        self.platform.applyBaseWrench(force, torque)
        self.platform.setArmJointTargets(armCmd)
        gripperTarget = self.gripperTarget(t)
        self.platform.setGripperTargets(gripperTarget)
        self.lastForce = np.asarray(force, dtype=np.float64)
        self.lastTorque = np.asarray(torque, dtype=np.float64)
        self.lastArmCmd = np.asarray(armCmd, dtype=np.float64)
        self.lastGripper = float(gripperTarget)
        return result

    def buildAvoidanceArgs(self, eePosRefs, basePosRefs):
        # Query the ESDF for the base and EE reference positions over the horizon when the MPC
        # has avoidance enabled. Without a manager (or with avoidance off) the params are inert.
        cfg = getattr(self.mpc, "cfg", None)
        if cfg is None or not getattr(cfg, "avoidEnabled", False) or self.avoidance is None:
            return {}
        esdfBase, esdfEe, clearance = self.avoidance.sampleEsdfHorizon(
            eePosRefs, np.asarray(basePosRefs), cfg.avoidClearance)
        self.lastClearance = self.avoidance.lastClearance
        return {"esdfBase": esdfBase, "esdfEe": esdfEe, "clearance": clearance}

    def holdCommand(self):
        self.platform.applyBaseWrench(self.lastForce, self.lastTorque)
        if self.lastArmCmd is not None:
            self.platform.setArmJointTargets(self.lastArmCmd)
        self.platform.setGripperTargets(self.lastGripper)
