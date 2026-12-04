"""IMU sensor synthesis.

Accelerometer = specific force (a_world - g) rotated into the body FRD frame; gyroscope = body
angular velocity in FRD. Gaussian noise + bias random walks use realistic default levels.
"""

import numpy as np

from amg.platform.px4_transform import FrameConvention
from amg.platform.sensors.geo_mag_utils import GeoMagUtils
from amg.platform.sensors.sensor import Sensor


class IMU(Sensor):
    def __init__(self, config={}):
        super().__init__(updateRate=config.get("update_rate", 250.0))

        self.gyroscopeBias = np.zeros((3,))
        gyroscopeConfig = config.get("gyroscope", {})
        self.gyroscopeNoiseDensity = gyroscopeConfig.get("noise_density", 0.0003393695767766752)
        self.gyroscopeRandomWalk = gyroscopeConfig.get("random_walk", 3.878509448876288e-05)

        self.accelerometerBias = np.zeros((3,))
        accelerometerConfig = config.get("accelerometer", {})
        self.accelerometerNoiseDensity = accelerometerConfig.get("noise_density", 0.004)
        self.accelerometerRandomWalk = accelerometerConfig.get("random_walk", 0.006)
        self.accelerometerBiasCorrelationTime = accelerometerConfig.get("bias_correlation_time", 300.0)

        self.prevLinearVelocity = np.zeros((3,))

        self.currentState = {
            "orientation": np.array([1.0, 0.0, 0.0, 0.0]),
            "angular_velocity": np.zeros((3,)),
            "linear_acceleration": np.zeros((3,)),
        }

    @Sensor.updateAtRate
    def update(self, state, dt):
        tauG = self.accelerometerBiasCorrelationTime

        sigmaGd = 1 / np.sqrt(dt) * self.gyroscopeNoiseDensity
        sigmaBg = self.gyroscopeRandomWalk
        sigmaBgD = np.sqrt(-sigmaBg * sigmaBg * tauG / 2.0 * (np.exp(-2.0 * dt / tauG) - 1.0))
        phiGd = np.exp(-1.0 / tauG * dt)

        angularVelocity = np.zeros((3,))
        for i in range(3):
            self.gyroscopeBias[i] = phiGd * self.gyroscopeBias[i] + sigmaBgD * np.random.randn()
            angularVelocity[i] = state.angVelBodyFlu[i] + sigmaGd * np.random.randn() + self.gyroscopeBias[i]

        tauA = self.accelerometerBiasCorrelationTime
        sigmaAd = 1.0 / np.sqrt(dt) * self.accelerometerNoiseDensity
        sigmaBa = self.accelerometerRandomWalk
        sigmaBaD = np.sqrt(-sigmaBa * sigmaBa * tauA / 2.0 * (np.exp(-2.0 * dt / tauA) - 1.0))
        phiAd = np.exp(-1.0 / tauA * dt)

        linearAccelerationInertial = (state.linVelWorldEnu - self.prevLinearVelocity) / dt
        linearAccelerationInertial = linearAccelerationInertial - GeoMagUtils.GRAVITY_VECTOR
        self.prevLinearVelocity = state.linVelWorldEnu

        rotWorldBody = FrameConvention.quatToMatrix(state.quatEnuFluWxyz)
        linearAcceleration = rotWorldBody.T @ linearAccelerationInertial

        for i in range(3):
            self.accelerometerBias[i] = phiAd * self.accelerometerBias[i] + sigmaBaD * np.random.randn()
            linearAcceleration[i] = linearAcceleration[i] + sigmaAd * np.random.randn()

        attitudeNedFrd = FrameConvention.quatEnuFluToNedFrd(state.quatEnuFluWxyz)
        angularVelocityFrd = FrameConvention.bodyRateFluToFrd(angularVelocity)
        linearAccelerationFrd = FrameConvention.FLU_TO_FRD @ linearAcceleration

        self.currentState = {
            "orientation": attitudeNedFrd,
            "angular_velocity": angularVelocityFrd,
            "linear_acceleration": linearAccelerationFrd,
        }
        return self.currentState