"""AM-Bench-style EE action pipeline into the user's unchanged AMG control stack."""
import numpy as np
from amg.core.model.gripper import GripperConfig
from .contract import action8


class ToolReference:
    def __init__(self, action):
        self.update(action)

    def update(self, action):
        a = action8(action)
        self.center, self.levelQuat = a[:3], a[3:7]
        self.openGripper = GripperConfig.closeValue + (a[7] + 1) * .5 * (
            GripperConfig.openValue - GripperConfig.closeValue)

    def position(self, t):
        return self.center.copy()

    def gripperAt(self, t):
        return self.openGripper


class AmgControlPipeline:
    def __init__(self, robot_io, output, arm_preference=None):
        from amg.config.subconfigs import HardwareParams, PlatformParams, ControlParams
        from amg.platform.px4_rotor_backend import Px4RotorBackend
        from amg.core.control.mpc.ee_mpc import MpcConfig
        from .control_smoothing import continuous_mpc_type
        from amg.core.control.loop import EeTrackingController
        from amg.core.control.l1 import L1Adaptive, L1Config
        self.dt = ControlParams.controlDt
        self.platform = Px4RotorBackend(robot_io, HardwareParams().build().buildAllocation(
            reversible=PlatformParams.reversible))
        mpc_config = MpcConfig()
        # Active during normal motion; keep this soft term below EE tracking costs.
        mpc_config.armDeltaWeight = 5.
        if arm_preference is not None:
            mpc_config.default_arm_angle_deg = list(arm_preference)
        mpc = continuous_mpc_type()(robot_io.dynamics.totalMass, np.diag(robot_io.dynamics.baseInertia),
                           mpc_config, mount=robot_io.kin.mount, control_dt=self.dt, compileDir=str(output / ('acados_' + robot_io.kin.mount)))
        # Match the current AMG grasp control configuration, without importing old task code.
        l1 = L1Adaptive(robot_io.dynamics.totalMass, np.diag(robot_io.dynamics.baseInertia),
                        self.dt, numJoints=4, cfg=L1Config(enableArm=False))
        ee, quat, _ = robot_io.getEEPose(toolOffset=robot_io.kin.toolOffset)
        self.reference = ToolReference(np.r_[ee, quat, 1.])
        self.controller = EeTrackingController(self.platform, mpc, l1, self.reference, controlDt=self.dt, kin=robot_io.kin)
        self.controller.reset()
        # Start the same bounded controller during warm-up, not at the video boundary.
        initial_arm = np.asarray(robot_io.getArmJointPositions(), dtype=float)
        self.controller.mpc.enable_arm_continuity(initial_arm)
        self.controller.uPrev[6:10] = initial_arm
        self.controller.lastArmCmd = initial_arm.copy()

    def start_task(self):
        """Preserve observer, solver, limiter position and velocity across handover."""
        if not self.controller.mpc.arm_continuity:
            raise RuntimeError('Arm continuity must already be active during startup')

    def current_action(self):
        """Continue the existing reference; measured tracking error is not a new target."""
        jaw = 2 * (self.reference.openGripper - GripperConfig.closeValue) / (
            GripperConfig.openValue - GripperConfig.closeValue) - 1
        return action8(np.r_[self.reference.center, self.reference.levelQuat, jaw])

    def step(self, action, time_s):
        self.reference.update(action)
        return self.controller.step(time_s, requireValidSolution=True)

    def hold(self):
        self.controller.holdCommand()
