"""Magnetometer synthesis.

The geomagnetic field is looked up in NED from the world position, rotated into the body FRD
frame, and corrupted with noise + bias random walk. This is what gives PX4's EKF a valid yaw.
"""

import numpy as np

from amg.platform.px4_transform import FrameConvention
from amg.platform.sensors.geo_mag_utils import GeoMagUtils
from amg.platform.sensors.sensor import Sensor


class Magnetometer(Sensor):
    def __init__(self, config={}):
        super().__init__(updateRate=config.get("update_rate", 250.0))

        self.bias = np.array([0.0, 0.0, 0.0])
        self.noiseDensity = config.get("noise_density", 0.4e-3)
        self.randomWalk = config.get("random_walk", 6.4e-6)
        self.biasCorrelationTime = config.get("bias_correlation_time", 6.0e2)

        self.currentState = {"magnetic_field": np.zeros((3,))}

    @Sensor.updateAtRate
    def update(self, state, dt):
        latitude, longitude = GeoMagUtils.reprojection(
            state.positionEnu, np.radians(self.originLat), np.radians(self.originLon)
        )

        declinationRad = np.radians(GeoMagUtils.getMagDeclination(np.degrees(latitude), np.degrees(longitude)))
        inclinationRad = np.radians(GeoMagUtils.getMagInclination(np.degrees(latitude), np.degrees(longitude)))
        strengthGa = 0.01 * GeoMagUtils.getMagStrength(np.degrees(latitude), np.degrees(longitude))

        h = strengthGa * np.cos(inclinationRad)
        z = np.tan(inclinationRad) * h
        x = h * np.cos(declinationRad)
        y = h * np.sin(declinationRad)
        magneticFieldNed = np.array([x, y, z])

        rotWorldBody = FrameConvention.quatToMatrix(state.quatEnuFluWxyz)
        magneticFieldEnu = FrameConvention.ENU_TO_NED.T @ magneticFieldNed
        magneticFieldBodyFlu = rotWorldBody.T @ magneticFieldEnu
        magneticFieldBody = FrameConvention.FLU_TO_FRD @ magneticFieldBodyFlu

        tau = self.biasCorrelationTime
        sigmaD = 1 / np.sqrt(dt) * self.noiseDensity
        sigmaB = self.randomWalk
        sigmaBd = np.sqrt(-sigmaB * sigmaB * tau / 2.0 * (np.exp(-2.0 * dt / tau) - 1.0))
        phiD = np.exp(-1.0 / tau * dt)

        magneticFieldNoisy = np.zeros((3,))
        for i in range(3):
            self.bias[i] = phiD * self.bias[i] + sigmaBd * np.random.randn()
            magneticFieldNoisy[i] = magneticFieldBody[i] + sigmaD * np.random.randn() + self.bias[i]

        self.currentState = {"magnetic_field": magneticFieldNoisy}
        return self.currentState