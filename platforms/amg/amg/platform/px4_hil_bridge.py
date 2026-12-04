"""PX4 MAVLink HIL bridge: synthesize sensors from the Isaac plant and drive a live PX4.

Unlike SIH, PX4 is run in MAVLink HIL mode (airframe ``gazebo-classic_hexa_tilt``): the Isaac
co-simulation feeds ``HIL_SENSOR`` + ``HIL_GPS`` at the physics rate, so PX4's EKF gets a valid
heading/position, ``arm`` succeeds and OFFBOARD can be entered. PX4 runs its normal estimator /
allocator; the ee-centric wrench setpoint is still delivered over DDS (see ``px4_alloc_bridge``)
and the allocator output read back from ``/fmu/out/actuator_motors``.

Timing is locked: PX4's clock advances by the ``HIL_SENSOR`` timestamp, i.e. the physics step.
PX4 is launched from inside this process (Pegasus style) so the TCP HIL server is up before PX4
tries to connect.

``pymavlink`` is only available in the Isaac/conda python, so it is imported lazily.
"""

import os
import signal
import subprocess

import numpy as np

from amg.platform.sensors import Barometer, GPS, IMU, Magnetometer, SensorState


class Px4HilBridge:
    FIELDS_ACCEL = 7
    FIELDS_GYRO = 56
    FIELDS_MAG = 448
    FIELDS_BARO = 6656

    PX4_MAIN_MODE_OFFBOARD = 6
    FORCE_ARM_MAGIC = 21196

    def __init__(
        self,
        px4BuildDir="/sandbox/ame/workspace/drone/playground/PX4-Autopilot/build/px4_sitl_default",
        airframe="gazebo-classic_hexa_tilt",
        instance=0,
        hilPort=4560,
        gcsPort=14550,
        originLat=0.0,
        originLon=0.0,
        originAlt=488.0,
        autolaunch=True,
        sensorConfig=None,
        logPath="/tmp/px4_hil.log",
        armDelay=3.0,
        active=True,
    ):
        self.px4BuildDir = px4BuildDir
        self.airframe = airframe
        self.instance = instance
        self.hilPort = hilPort + instance
        self.gcsPort = gcsPort
        self.autolaunch = autolaunch
        self.logPath = logPath
        self.armDelay = armDelay
        self.active = active

        sensorConfig = sensorConfig or {}
        self.imu = IMU(sensorConfig.get("imu", {}))
        self.baro = Barometer(sensorConfig.get("barometer", {}))
        self.mag = Magnetometer(sensorConfig.get("magnetometer", {}))
        self.gps = GPS(sensorConfig.get("gps", {}))
        for sensor in (self.imu, self.baro, self.mag, self.gps):
            sensor.initialize(originLat, originLon, originAlt)

        self.hil = None
        self.gcs = None
        self.mavutil = None
        self.px4Process = None
        self.logFile = None

        self.simTime = 0.0
        self.currentUtime = 0
        self.lastHeartbeatTime = -1.0
        self.receivedFirstHeartbeat = False
        self.targetSystem = 0
        self.targetComponent = 1

        self.lastImu = None
        self.lastBaro = None
        self.lastMag = None
        self.lastGps = None

        self.offboardRequested = False
        self.armed = False
        self.offboardActive = False
        self.lastArmAttempt = -1.0
        self.paramsSent = False
        self.actuatorCount = 0
        self.sensorCount = 0
        self.gpsCount = 0

    def start(self):
        self.mavutil = __import__("pymavlink.mavutil", fromlist=["mavutil"])
        self.hil = self.mavutil.mavlink_connection("tcpin:localhost:%d" % self.hilPort)
        self.gcs = self.mavutil.mavlink_connection("udpin:0.0.0.0:%d" % self.gcsPort)
        if self.autolaunch:
            self.launchPx4()

    def launchPx4(self):
        binary = os.path.join(self.px4BuildDir, "bin", "px4")
        env = {
            "HOME": os.environ.get("HOME", "/root"),
            "PATH": "/usr/bin:/bin",
            "PX4_SIM_MODEL": self.airframe,
        }
        self.logFile = open(self.logPath, "w")
        self.px4Process = subprocess.Popen(
            [binary, "-s", "etc/init.d-posix/rcS", "-i", str(self.instance)],
            cwd=self.px4BuildDir,
            env=env,
            stdin=subprocess.PIPE,
            stdout=self.logFile,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def sendHeartbeat(self):
        for conn in (self.hil, self.gcs):
            if conn is not None:
                conn.mav.heartbeat_send(
                    self.mavutil.mavlink.MAV_TYPE_GCS,
                    self.mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                    0,
                    0,
                    0,
                )

    def drain(self, conn):
        if conn is None:
            return
        while True:
            try:
                msg = conn.recv_match(blocking=False)
            except Exception:
                break
            if msg is None:
                break
            self.handleMessage(msg)

    def handleMessage(self, msg):
        kind = msg.get_type()
        if kind == "HEARTBEAT":
            self.receivedFirstHeartbeat = True
            self.armed = bool(msg.base_mode & self.mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            if self.gcs is not None and self.gcs.target_system == 0 and msg.get_srcComponent() == 1:
                self.gcs.target_system = msg.get_srcSystem()
                self.targetSystem = msg.get_srcSystem()
        elif kind == "HIL_ACTUATOR_CONTROLS":
            self.actuatorCount += 1

    def setParameter(self, name, value, paramType):
        self.gcs.mav.param_set_send(
            self.targetSystem or 1,
            self.targetComponent,
            name.encode(),
            float(value),
            paramType,
        )

    def configureForOffboard(self):
        self.setParameter("COM_RC_IN_MODE", 1, self.mavutil.mavlink.MAV_PARAM_TYPE_INT32)
        self.setParameter("COM_RCL_EXCEPT", 4, self.mavutil.mavlink.MAV_PARAM_TYPE_INT32)
        self.setParameter("NAV_RCL_ACT", 0, self.mavutil.mavlink.MAV_PARAM_TYPE_INT32)

    def setOffboardMode(self):
        self.gcs.mav.set_mode_send(
            self.targetSystem or 1,
            self.mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            self.PX4_MAIN_MODE_OFFBOARD << 16,
        )
        self.offboardRequested = True

    def arm(self):
        self.gcs.mav.command_long_send(
            self.targetSystem or 1,
            self.targetComponent,
            self.mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            0,
            1.0,
            self.FORCE_ARM_MAGIC,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )

    def update(self, uam, dt):
        if not self.active:
            return
        if self.hil is None:
            return

        pos, quat = uam.getBasePose()
        linWorld, _linBody, angBody = uam.getBaseVelocity()
        state = SensorState(pos, quat, linWorld, angBody)

        self.simTime += dt
        self.currentUtime += int(round(dt * 1e6))

        if self.simTime - self.lastHeartbeatTime > 1.0:
            self.sendHeartbeat()
            self.lastHeartbeatTime = self.simTime

        self.drain(self.hil)
        self.drain(self.gcs)

        imu = self.imu.update(state, dt)
        if imu is not None:
            self.lastImu = imu
        baro = self.baro.update(state, dt)
        if baro is not None:
            self.lastBaro = baro
        mag = self.mag.update(state, dt)
        if mag is not None:
            self.lastMag = mag
        gps = self.gps.update(state, dt)
        if gps is not None:
            self.lastGps = gps

        if self.lastImu is not None:
            self.sendHilSensor()
        if self.lastGps is not None:
            self.sendHilGps()

        self.scheduleArmSequence()

    def sendHilSensor(self):
        imu = self.lastImu
        baro = self.lastBaro or {"absolute_pressure": 0.0, "pressure_altitude": 0.0, "temperature": 0.0}
        mag = self.lastMag or {"magnetic_field": np.zeros(3)}
        fieldsUpdated = self.FIELDS_ACCEL | self.FIELDS_GYRO | self.FIELDS_MAG | self.FIELDS_BARO
        try:
            self.hil.mav.hil_sensor_send(
                self.currentUtime,
                float(imu["linear_acceleration"][0]),
                float(imu["linear_acceleration"][1]),
                float(imu["linear_acceleration"][2]),
                float(imu["angular_velocity"][0]),
                float(imu["angular_velocity"][1]),
                float(imu["angular_velocity"][2]),
                float(mag["magnetic_field"][0]),
                float(mag["magnetic_field"][1]),
                float(mag["magnetic_field"][2]),
                float(baro["absolute_pressure"]),
                0.0,
                float(baro["pressure_altitude"]),
                float(baro["temperature"]),
                fieldsUpdated,
            )
            self.sensorCount += 1
        except Exception:
            pass

    def sendHilGps(self):
        gps = self.lastGps
        try:
            self.hil.mav.hil_gps_send(
                self.currentUtime,
                int(gps["fix_type"]),
                int(gps["latitude"] * 1e7),
                int(gps["longitude"] * 1e7),
                int(gps["altitude"] * 1000),
                int(gps["eph"]),
                int(gps["epv"]),
                int(gps["speed"] * 100),
                int(gps["velocity_north"] * 100),
                int(gps["velocity_east"] * 100),
                int(gps["velocity_down"] * 100),
                int(gps["cog"]),
                int(gps["sattelites_visible"]),
            )
            self.gpsCount += 1
        except Exception:
            pass

    def scheduleArmSequence(self):
        if not self.receivedFirstHeartbeat:
            return
        if not self.paramsSent:
            self.configureForOffboard()
            self.paramsSent = True
        if self.simTime < self.armDelay:
            return
        self.offboardActive = True
        if not self.offboardRequested:
            self.setOffboardMode()
        if not self.armed and (self.simTime - self.lastArmAttempt) > 1.0:
            self.arm()
            self.lastArmAttempt = self.simTime

    def stop(self):
        for conn in (self.hil, self.gcs):
            try:
                if conn is not None:
                    conn.close()
            except Exception:
                pass
        if self.px4Process is not None:
            try:
                os.killpg(os.getpgid(self.px4Process.pid), signal.SIGKILL)
            except Exception:
                try:
                    self.px4Process.kill()
                except Exception:
                    pass
            self.px4Process = None
        if self.logFile is not None:
            self.logFile.close()
            self.logFile = None