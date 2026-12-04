"""State-estimation boundary for the flight stack.

The simulation currently reads the Isaac articulation directly. A real vehicle would
provide the same pose/velocity through VINS-Fusion (ROS 1) bridged into the process; the
exploration engine only needs this small interface, so the controller and planner stay
unchanged when the source is swapped.
"""


class OdometrySource:
    def getBasePose(self):
        raise NotImplementedError

    def getBaseVelocity(self):
        raise NotImplementedError


class IsaacGroundTruthOdometry(OdometrySource):
    def __init__(self, uam):
        self.uam = uam

    def getBasePose(self):
        return self.uam.getBasePose()

    def getBaseVelocity(self):
        return self.uam.getBaseVelocity()


class ExternalOdometry(OdometrySource):
    # Placeholder for the real-vehicle bridge. A VINS adapter should push timestamped
    # measurements here and answer queries with the sample closest to the requested stamp,
    # never with the newest sample (image-time TF lookup is what keeps detection projection
    # accurate during flight).
    def __init__(self):
        self.position = None
        self.quaternion = None
        self.linearVelocity = None
        self.stamp = None

    def update(self, position, quaternion, linearVelocity, stamp):
        import numpy as np

        self.position = np.asarray(position, dtype=np.float64).reshape(3)
        self.quaternion = np.asarray(quaternion, dtype=np.float64).reshape(4)
        self.linearVelocity = np.asarray(linearVelocity, dtype=np.float64).reshape(3)
        self.stamp = float(stamp)

    def getBasePose(self):
        if self.position is None:
            raise RuntimeError("external odometry has no measurement yet")
        return self.position.copy(), self.quaternion.copy()

    def getBaseVelocity(self):
        if self.linearVelocity is None:
            raise RuntimeError("external odometry has no measurement yet")
        return self.linearVelocity.copy(), None, None