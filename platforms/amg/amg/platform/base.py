"""Platform contract that decouples the control core from any specific simulator or vehicle.

The control core (MPC + L1 + kinematic loop) only needs to read the base/joint state and to
write a base wrench plus joint/gripper targets. Concrete backends (IsaacLab, PX4) implement
this interface so the same controller runs unchanged on both.
"""


class PlatformInterface:
    def getBasePose(self, envIdx=0):
        raise NotImplementedError

    def getBaseVelocity(self, envIdx=0):
        raise NotImplementedError

    def getArmJointPositions(self, envIdx=0):
        raise NotImplementedError

    def getArmJointVelocities(self, envIdx=0):
        raise NotImplementedError

    def getEEPose(self, toolOffset=None, envIdx=0):
        raise NotImplementedError

    def applyBaseWrench(self, forceWorld, torqueBody, envIdx=0):
        raise NotImplementedError

    def setArmJointTargets(self, positions, envIdx=0):
        raise NotImplementedError

    def setGripperTargets(self, openValue, envIdx=0):
        raise NotImplementedError

    def onPhysicsStep(self, dt):
        pass


def checkPlatformContract(platform):
    required = [
        "getBasePose",
        "getBaseVelocity",
        "getArmJointPositions",
        "getArmJointVelocities",
        "getEEPose",
        "applyBaseWrench",
        "setArmJointTargets",
        "setGripperTargets",
    ]
    missing = [name for name in required if not callable(getattr(platform, name, None))]
    if missing:
        raise TypeError(f"platform {type(platform).__name__} missing methods: {missing}")
    return True