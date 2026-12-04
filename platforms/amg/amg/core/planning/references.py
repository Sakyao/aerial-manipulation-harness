"""End-effector reference trajectories for tracking experiments.

Mirrors Flying Hand experiment 1: the end-effector tracks a hover point, an ellipse, and
a figure-eight while keeping a level orientation. All poses are in the world frame; the
orientation quaternion is (w, x, y, z).
"""

import numpy as np


class EeReference:
    nominalQuat = np.array([np.sqrt(2.0) / 2.0, np.sqrt(2.0) / 2.0, 0.0, 0.0])
    openGripper = 0.06

    def __init__(self, center, levelQuat=None):
        self.center = np.asarray(center, dtype=np.float64)
        if levelQuat is None:
            levelQuat = self.nominalQuat
        self.levelQuat = np.asarray(levelQuat, dtype=np.float64)

    def position(self, t):
        raise NotImplementedError

    def gripperAt(self, t):
        return self.openGripper

    def yawAt(self, t):
        from scipy.spatial.transform import Rotation

        quat = np.asarray(self.levelQuat, dtype=np.float64).reshape(4)
        return float(Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_euler("xyz")[2])

    def levelQuatAt(self, t):
        return self.levelQuat.copy()

    def at(self, t):
        return self.position(t), self.levelQuatAt(t)


class HoverReference(EeReference):
    def position(self, t):
        return self.center.copy()


class EllipseReference(EeReference):
    def __init__(self, center, radiusX, radiusZ, period, phase=0.0):
        super().__init__(center)
        self.radiusX = radiusX
        self.radiusZ = radiusZ
        self.omega = 2.0 * np.pi / period
        self.phase = phase

    def position(self, t):
        angle = self.omega * t + self.phase
        return self.center + np.array([self.radiusX * np.cos(angle), 0.0, self.radiusZ * np.sin(angle)])


class Figure8Reference(EeReference):
    def __init__(self, center, radiusX, radiusZ, period, phase=0.0):
        super().__init__(center)
        self.radiusX = radiusX
        self.radiusZ = radiusZ
        self.omega = 2.0 * np.pi / period
        self.phase = phase

    def position(self, t):
        angle = self.omega * t + self.phase
        return self.center + np.array([self.radiusX * np.sin(angle), 0.0, self.radiusZ * np.sin(2.0 * angle)])


class PathReference(EeReference):
    # Time-parameterised interpolation over an A*-generated waypoint list (world frame).
    # Waypoints are assigned timestamps proportional to arc length at a nominal speed; the
    # position between waypoints is LINEAR in t (constant path speed). A smoothstep blend
    # (as in PickPlaceReference) is wrong here: its zero-slope ends stall the reference near
    # every anchor, and with replans re-anchoring the schedule at 10 Hz the reference never
    # leaves the flat zone -- the path then advances at ~1/4 of the nominal speed.
    def __init__(self, waypoints, speed=0.5, levelQuat=None, holdAtEnd=True, tStart=0.0):
        waypoints = [np.asarray(p, dtype=np.float64) for p in waypoints]
        if len(waypoints) == 0:
            raise ValueError("PathReference requires at least one waypoint")
        super().__init__(waypoints[0], levelQuat=levelQuat)
        self.waypoints = waypoints
        self.speed = float(speed)
        self.holdAtEnd = holdAtEnd
        self._buildSchedule(tStart)

    def updateWaypoints(self, waypoints, speed=None, tStart=None):
        # In-place replacement so the controller can keep the same reference object across
        # replans. tStart anchors the new schedule at the replan time, so position(tStart) equals
        # the new first waypoint and the reference keeps advancing instead of restarting at zero
        # on every replan (which would trap it at the drone's current position).
        waypoints = [np.asarray(p, dtype=np.float64) for p in waypoints]
        if len(waypoints) == 0:
            return
        self.waypoints = waypoints
        self.center = waypoints[0]
        if speed is not None:
            self.speed = float(speed)
        self._buildSchedule(tStart)

    def _buildSchedule(self, tStart=0.0):
        if tStart is None:
            tStart = 0.0
        cumulative = [0.0]
        for i in range(1, len(self.waypoints)):
            cumulative.append(cumulative[-1] + float(np.linalg.norm(self.waypoints[i] - self.waypoints[i - 1])))
        self.cumulative = np.asarray(cumulative, dtype=np.float64)
        self.tStart = float(tStart)
        self.times = self.tStart + self.cumulative / max(self.speed, 1e-6)
        self.duration = float(self.times[-1]) if len(self.times) > 0 else 0.0

    def position(self, t):
        if t <= self.times[0]:
            return self.waypoints[0].copy()
        if t >= self.duration:
            return self.waypoints[-1].copy()
        segment = int(np.searchsorted(self.times, t, side="right")) - 1
        segment = max(0, min(segment, len(self.waypoints) - 2))
        t0, t1 = self.times[segment], self.times[segment + 1]
        if t1 - t0 <= 1e-9:
            return self.waypoints[segment + 1].copy()
        s = (t - t0) / (t1 - t0)
        return self.waypoints[segment] + s * (self.waypoints[segment + 1] - self.waypoints[segment])

    def at(self, t):
        return self.position(t), self.levelQuatAt(t)

    def remaining(self, t):
        if self.duration <= 0.0:
            return 0.0
        return max(0.0, self.duration - t)


class TrajectoryReference(EeReference):
    # Time-parameterised B-spline reference produced by the kinodynamic planner. The
    # contract matches PathReference: the controller only reads position(t), and
    # updateTrajectory(tStart=replan time) anchors the new schedule so the reference stays
    # continuous across replans. speedScale < 1 is a time dilation (safety slow-down); the
    # sampling table is built once per replan so position() is an O(1) table lookup.
    def __init__(self, spline=None, tStart=0.0, levelQuat=None, speedScale=1.0, center=None):
        if spline is not None:
            centerValue = spline.positionAt(0.0)
        elif center is not None:
            centerValue = np.asarray(center, dtype=np.float64)
        else:
            centerValue = np.zeros(3)
        super().__init__(centerValue, levelQuat=levelQuat)
        self.spline = spline
        self.tStart = float(tStart)
        self.speedScale = float(speedScale)
        self.holdAtEnd = True
        self.tableTimes = None
        self.tablePositions = None
        self.yawTimes = None
        self.yawValues = None
        if spline is not None:
            self.buildTable(spline)

    def buildTable(self, spline):
        self.tableTimes, self.tablePositions = spline.sampleTable()

    def updateTrajectory(self, spline, tStart, speedScale=1.0):
        self.spline = spline
        self.tStart = float(tStart)
        self.speedScale = float(speedScale)
        self.center = spline.positionAt(0.0)
        self.yawTimes = None
        self.yawValues = None
        self.buildTable(spline)

    def updateLinear(self, start, end, speed=0.15, tStart=0.0):
        # Short independent escape reference used by the recovery layer. It deliberately
        # bypasses the local planner (which may reject an occupied start) but only accepts
        # a straight segment that the recovery layer has already checked against the ESDF.
        start = np.asarray(start, dtype=np.float64).reshape(3)
        end = np.asarray(end, dtype=np.float64).reshape(3)
        distance = float(np.linalg.norm(end - start))
        duration = max(distance / max(float(speed), 1e-6), 1e-3)
        self.spline = None
        self.tStart = float(tStart)
        self.speedScale = 1.0
        self.center = start.copy()
        self.tableTimes = np.array([0.0, duration], dtype=np.float64)
        self.tablePositions = np.vstack([start, end])
        self.yawTimes = None
        self.yawValues = None

    def position(self, t):
        # A linear recovery reference has no spline but still owns a two-point table.
        # Treating it as a hold reference makes recovery brake in place forever, which
        # turns a transient planner failure into a repeated recovery loop.
        if self.tableTimes is None or self.tablePositions is None:
            return self.center.copy()
        u = (float(t) - self.tStart) * self.speedScale
        times = self.tableTimes
        positions = self.tablePositions
        if u <= times[0]:
            return positions[0].copy()
        if u >= times[-1]:
            return positions[-1].copy()
        idx = int(np.searchsorted(times, u, side="right")) - 1
        idx = max(0, min(idx, len(times) - 2))
        span = times[idx + 1] - times[idx]
        if span <= 1e-9:
            return positions[idx + 1].copy()
        s = (u - times[idx]) / span
        return positions[idx] + s * (positions[idx + 1] - positions[idx])

    def velocity(self, t):
        if self.tableTimes is None or self.tablePositions is None:
            return np.zeros(3)
        u = (float(t) - self.tStart) * self.speedScale
        times = self.tableTimes
        duration = float(times[-1])
        if u <= 0.0 or u >= duration:
            return np.zeros(3)
        if self.spline is None:
            idx = int(np.searchsorted(times, u, side="right")) - 1
            idx = max(0, min(idx, len(times) - 2))
            span = float(times[idx + 1] - times[idx])
            if span <= 1e-9:
                return np.zeros(3)
            return (self.tablePositions[idx + 1] - self.tablePositions[idx]) / span
        if hasattr(self.spline, "derivativeAt"):
            return self.speedScale * np.asarray(self.spline.derivativeAt(u, order=1),
                                                dtype=np.float64)
        h = 0.5 * float(self.spline.cfg.sampleDt)
        return (self.position(t + h) - self.position(t - h)) / (2.0 * h)

    def acceleration(self, t):
        if self.tableTimes is None or self.tablePositions is None:
            return np.zeros(3)
        u = (float(t) - self.tStart) * self.speedScale
        if u <= 0.0 or u >= float(self.tableTimes[-1]):
            return np.zeros(3)
        if self.spline is None:
            return np.zeros(3)
        if hasattr(self.spline, "derivativeAt"):
            return (self.speedScale ** 2) * np.asarray(
                self.spline.derivativeAt(u, order=2), dtype=np.float64)
        h = 0.5 * float(self.spline.cfg.sampleDt)
        return (self.position(float(t) + h) - 2.0 * self.position(float(t))
                + self.position(float(t) - h)) / (h * h)

    def setYawTable(self, times, yaws):
        times = np.asarray(times, dtype=np.float64).reshape(-1)
        yaws = np.asarray(yaws, dtype=np.float64).reshape(-1)
        if times.size == 0 or times.size != yaws.size:
            self.yawTimes = None
            self.yawValues = None
            return
        order = np.argsort(times)
        self.yawTimes = times[order]
        self.yawValues = yaws[order]

    def yawAt(self, t):
        if self.yawTimes is None or self.yawValues is None:
            return super().yawAt(t)
        return float(np.interp(float(t), self.yawTimes, self.yawValues,
                               left=self.yawValues[0], right=self.yawValues[-1]))

    def levelQuatAt(self, t):
        if self.yawTimes is None or self.yawValues is None:
            return super().levelQuatAt(t)
        from scipy.spatial.transform import Rotation

        yaw = self.yawAt(t)
        nominal = self.nominalQuat
        rotation = Rotation.from_euler("z", yaw) * Rotation.from_quat(
            [nominal[1], nominal[2], nominal[3], nominal[0]])
        xyzw = rotation.as_quat()
        return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)

    def remaining(self, t):
        if self.spline is None:
            return 0.0
        scale = max(self.speedScale, 1e-6)
        return max(0.0, self.spline.duration / scale - (float(t) - self.tStart))