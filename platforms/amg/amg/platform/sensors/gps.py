"""GPS synthesis: ENU position/velocity -> lat/lon + NED velocity."""

import numpy as np

from amg.platform.sensors.geo_mag_utils import GeoMagUtils
from amg.platform.sensors.sensor import Sensor


class GPS(Sensor):
    def __init__(self, config={}):
        super().__init__(updateRate=config.get("update_rate", 250.0))

        self.fixType = config.get("fix_type", 3)
        self.eph = config.get("eph", 1.0)
        self.epv = config.get("epv", 1.0)
        self.sattelitesVisible = config.get("sattelites_visible", 10)

        self.randomWalkGps = np.array([0.0, 0.0, 0.0])
        self.gpsXyRandomWalk = config.get("gps_xy_random_walk", 2.0)
        self.gpsZRandomWalk = config.get("gps_z_random_walk", 4.0)

        self.noiseGpsPos = np.array([0.0, 0.0, 0.0])
        self.gpsXyNoiseDensity = config.get("gps_xy_noise_density", 2.0e-4)
        self.gpsZNoiseDensity = config.get("gps_z_noise_density", 4.0e-4)

        self.noiseGpsVel = np.array([0.0, 0.0, 0.0])
        self.gpsVxyNoiseDensity = config.get("gps_vxy_noise_density", 0.2)
        self.gpsVzNoiseDensity = config.get("gps_vz_noise_density", 0.4)

        self.gpsBias = np.array([0.0, 0.0, 0.0])
        self.gpsCorrelationTime = config.get("gps_correlation_time", 60)

        self.currentState = {
            "latitude": np.radians(self.originLat),
            "longitude": np.radians(self.originLon),
            "altitude": self.originAlt,
            "eph": 1.0,
            "epv": 1.0,
            "speed": 0.0,
            "velocity_north": 0.0,
            "velocity_east": 0.0,
            "velocity_down": 0.0,
            "fix_type": self.fixType,
            "cog": 0.0,
            "sattelites_visible": self.sattelitesVisible,
            "latitude_gt": np.radians(self.originLat),
            "longitude_gt": np.radians(self.originLon),
            "altitude_gt": self.originAlt,
        }

    @Sensor.updateAtRate
    def update(self, state, dt):
        self.randomWalkGps[0] = self.gpsXyRandomWalk * np.sqrt(dt) * np.random.randn()
        self.randomWalkGps[1] = self.gpsXyRandomWalk * np.sqrt(dt) * np.random.randn()
        self.randomWalkGps[2] = self.gpsZRandomWalk * np.sqrt(dt) * np.random.randn()

        self.noiseGpsPos[0] = self.gpsXyNoiseDensity * np.sqrt(dt) * np.random.randn()
        self.noiseGpsPos[1] = self.gpsXyNoiseDensity * np.sqrt(dt) * np.random.randn()
        self.noiseGpsPos[2] = self.gpsZNoiseDensity * np.sqrt(dt) * np.random.randn()

        self.noiseGpsVel[0] = self.gpsVxyNoiseDensity * np.sqrt(dt) * np.random.randn()
        self.noiseGpsVel[1] = self.gpsVxyNoiseDensity * np.sqrt(dt) * np.random.randn()
        self.noiseGpsVel[2] = self.gpsVzNoiseDensity * np.sqrt(dt) * np.random.randn()

        self.gpsBias[0] = self.gpsBias[0] + self.randomWalkGps[0] * dt - self.gpsBias[0] / self.gpsCorrelationTime
        self.gpsBias[1] = self.gpsBias[1] + self.randomWalkGps[1] * dt - self.gpsBias[1] / self.gpsCorrelationTime
        self.gpsBias[2] = self.gpsBias[2] + self.randomWalkGps[2] * dt - self.gpsBias[2] / self.gpsCorrelationTime

        posWithNoise = state.positionEnu + self.noiseGpsPos + self.gpsBias
        latitude, longitude = GeoMagUtils.reprojection(
            posWithNoise, np.radians(self.originLat), np.radians(self.originLon)
        )

        latitudeGt, longitudeGt = GeoMagUtils.reprojection(
            state.positionEnu, np.radians(self.originLat), np.radians(self.originLon)
        )

        velocity = state.linVelWorldEnu
        speed = np.linalg.norm(velocity[:2])

        ve = velocity[0]
        vn = velocity[1]
        cog = np.degrees(np.arctan2(ve, vn))
        if cog < 0.0:
            cog = cog + 360.0
        cog = cog * 100

        self.currentState = {
            "latitude": np.degrees(latitude),
            "longitude": np.degrees(longitude),
            "altitude": state.positionEnu[2] + self.originAlt - self.noiseGpsPos[2] + self.gpsBias[2],
            "eph": self.eph,
            "epv": self.epv,
            "speed": speed,
            "velocity_north": velocity[1],
            "velocity_east": velocity[0],
            "velocity_down": -velocity[2],
            "fix_type": self.fixType,
            "cog": cog,
            "sattelites_visible": self.sattelitesVisible,
            "latitude_gt": latitudeGt,
            "longitude_gt": longitudeGt,
            "altitude_gt": state.positionEnu[2] + self.originAlt,
        }
        return self.currentState