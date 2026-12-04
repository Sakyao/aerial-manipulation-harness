"""Barometer synthesis: ISA pressure from altitude."""

import numpy as np

from amg.platform.sensors.geo_mag_utils import GeoMagUtils
from amg.platform.sensors.sensor import Sensor


class Barometer(Sensor):
    DEFAULT_HOME_ALT_AMSL = 488.0

    def __init__(self, config={}):
        super().__init__(updateRate=config.get("update_rate", 250.0))

        self.zStart = None
        self.originAlt = config.get("origin_alt", Barometer.DEFAULT_HOME_ALT_AMSL)

        self.temperatureMsl = config.get("temperature_msl", 288.15)
        self.pressureMsl = config.get("pressure_msl", 101325.0)
        self.lapseRate = config.get("lapse_rate", 0.0065)
        self.airDensityMsl = config.get("air_density_msl", 1.225)
        self.absoluteZeroC = config.get("absolute_zero", -273.15)

        self.baroDriftPaPerSec = config.get("drift_pa_per_sec", 0.0)

        self.baroRndUseLast = False
        self.baroRndY2 = 0.0
        self.baroDriftPa = 0.0

        self.currentState = {"absolute_pressure": 0.0, "pressure_altitude": 0.0, "temperature": 0.0}

    @Sensor.updateAtRate
    def update(self, state, dt):
        if self.zStart is None:
            self.zStart = state.positionEnu[2]

        altRel = state.positionEnu[2] - self.zStart
        altAmsl = self.originAlt + altRel
        temperatureLocal = self.temperatureMsl - self.lapseRate * altAmsl

        pressureRatio = np.power(self.temperatureMsl / temperatureLocal, 5.2561)
        absolutePressure = self.pressureMsl / pressureRatio

        if not self.baroRndUseLast:
            w = 1.0
            while w >= 1.0:
                x1 = 2.0 * np.random.randn() - 1.0
                x2 = 2.0 * np.random.randn() - 1.0
                w = (x1 * x1) + (x2 * x2)
            w = np.sqrt((-2.0 * np.log(w)) / w)
            y1 = x1 * w
            self.baroRndY2 = x2 * w
            self.baroRndUseLast = True
        else:
            y1 = self.baroRndY2
            self.baroRndUseLast = False

        absPressureNoise = y1
        self.baroDriftPa = self.baroDriftPa + (self.baroDriftPaPerSec * dt)
        absolutePressureNoisy = absolutePressure + absPressureNoise + self.baroDriftPa
        absolutePressureNoisyHpa = absolutePressureNoisy * 0.01

        densityRatio = np.power(self.temperatureMsl / temperatureLocal, 4.256)
        airDensity = self.airDensityMsl / densityRatio

        pressureAltitude = altAmsl - (absPressureNoise + self.baroDriftPa) / (
            np.linalg.norm(GeoMagUtils.GRAVITY_VECTOR) * airDensity
        )

        temperatureCelsius = temperatureLocal + self.absoluteZeroC

        self.currentState = {
            "absolute_pressure": absolutePressureNoisyHpa,
            "pressure_altitude": pressureAltitude,
            "temperature": temperatureCelsius,
        }
        return self.currentState