"""Sensor base class + shared state container for the PX4 HIL sensor synthesis.

The state comes from the Isaac plant via :class:`am.uam.Uam`:
  - ``positionEnu``      world position [m] in ENU (z up)
  - ``quatEnuFluWxyz``   world<-body rotation, quaternion (w, x, y, z), ENU/FLU
  - ``linVelWorldEnu``   world linear velocity [m/s] in ENU
  - ``angVelBodyFlu``    body angular velocity [rad/s] in FLU

Sensors rate-limit themselves to their configured update rate (PX4 HIL models typically run
at 250 Hz, matching the physics step).
"""

import numpy as np


class SensorState:
    def __init__(self, positionEnu, quatEnuFluWxyz, linVelWorldEnu, angVelBodyFlu):
        self.positionEnu = np.asarray(positionEnu, dtype=np.float64)
        self.quatEnuFluWxyz = np.asarray(quatEnuFluWxyz, dtype=np.float64)
        self.linVelWorldEnu = np.asarray(linVelWorldEnu, dtype=np.float64)
        self.angVelBodyFlu = np.asarray(angVelBodyFlu, dtype=np.float64)


class Sensor:
    def __init__(self, updateRate):
        self.updateRate = float(updateRate)
        self.updatePeriod = 1.0 / self.updateRate

        self.firstUpdate = True
        self.totalTime = 0.0

        self.originLat = 0.0
        self.originLon = 0.0
        self.originAlt = 0.0

    def initialize(self, originLat, originLon, originAlt):
        self.originLat = originLat
        self.originLon = originLon
        self.originAlt = originAlt

    def updateAtRate(fnc):
        def wrapper(self, state, dt):
            self.totalTime += dt
            if self.totalTime >= self.updatePeriod or self.firstUpdate:
                result = fnc(self, state, self.totalTime)
                self.firstUpdate = False
                self.totalTime = 0.0
                return result
            return None

        return wrapper

    def update(self, state, dt):
        raise NotImplementedError