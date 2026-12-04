"""L1-style adaptive disturbance compensation for the UAM.

UMI-on-Air only ships a disabled first-order disturbance observer; Flying Hand uses L1
adaptive control on two channels:

1. Drone channel: estimate an external wrench (arm reaction, model mismatch, wind) from
   the difference between the measured and the nominal body acceleration, low-pass filter
   it, and add it to the MPC wrench.
2. Arm channel: estimate a joint disturbance from the difference between the measured and
   the nominal joint rate (first-order servo model), low-pass it, and add it to the joint
   command.

Both channels are standard momentum-based disturbance observers followed by a low-pass
filter, which is the discrete realisation of the L1 estimate-and-compensate structure.
"""

import numpy as np


class FirstOrderLowPass:
    def __init__(self, cutoffFreq, dt):
        self.alpha = 1.0 - np.exp(-2.0 * np.pi * cutoffFreq * dt)
        self.value = None

    def reset(self):
        self.value = None

    def update(self, sample):
        sample = np.asarray(sample, dtype=np.float64)
        if self.value is None:
            self.value = sample.copy()
        else:
            self.value = self.value + self.alpha * (sample - self.value)
        return self.value.copy()


class DroneDisturbanceObserver:
    def __init__(self, mass, inertia, dt, cutoffFreq=0.5, accelLimit=3.0, torqueLimit=8.0, angAccelLimit=200.0):
        self.mass = float(mass)
        self.inertia = np.asarray(inertia, dtype=np.float64)
        self.dt = dt
        self.accelLimit = accelLimit
        self.torqueLimit = torqueLimit
        self.angAccelLimit = angAccelLimit
        self.lowPassForce = FirstOrderLowPass(cutoffFreq, dt)
        self.lowPassTorque = FirstOrderLowPass(cutoffFreq, dt)
        self.prevLinVel = None
        self.prevAngVel = None
        self.forceDist = np.zeros(3)
        self.torqueDist = np.zeros(3)

    def reset(self):
        self.lowPassForce.reset()
        self.lowPassTorque.reset()
        self.prevLinVel = None
        self.prevAngVel = None
        self.forceDist = np.zeros(3)
        self.torqueDist = np.zeros(3)

    def update(self, linVelWorld, angVelBody, appliedForceWorld, appliedTorqueBody, gravity):
        linVelWorld = np.asarray(linVelWorld, dtype=np.float64)
        angVelBody = np.asarray(angVelBody, dtype=np.float64)
        if self.prevLinVel is None:
            self.prevLinVel = linVelWorld.copy()
            self.prevAngVel = angVelBody.copy()
            return self.forceDist.copy(), self.torqueDist.copy()

        actualLinAcc = (linVelWorld - self.prevLinVel) / self.dt
        actualAngAcc = (angVelBody - self.prevAngVel) / self.dt
        nominalLinAcc = np.asarray(appliedForceWorld, dtype=np.float64) / self.mass + np.asarray(gravity)
        nominalAngAcc = np.asarray(appliedTorqueBody, dtype=np.float64) / self.inertia

        distAcc = np.clip(actualLinAcc - nominalLinAcc, -self.accelLimit, self.accelLimit)
        distAngAcc = np.clip(actualAngAcc - nominalAngAcc, -self.angAccelLimit, self.angAccelLimit)

        forced = self.lowPassForce.update(distAcc)
        torqued = self.lowPassTorque.update(distAngAcc)
        self.forceDist = np.clip(-self.mass * forced, -self.accelLimit * self.mass, self.accelLimit * self.mass)
        self.torqueDist = np.clip(-self.inertia * torqued, -self.torqueLimit, self.torqueLimit)

        self.prevLinVel = linVelWorld.copy()
        self.prevAngVel = angVelBody.copy()
        return self.forceDist.copy(), self.torqueDist.copy()


class ArmDisturbanceObserver:
    def __init__(self, numJoints, servoGain, dt, cutoffFreq=1.0, limit=0.3):
        self.numJoints = numJoints
        self.servoGain = servoGain
        self.dt = dt
        self.limit = limit
        self.lowPass = FirstOrderLowPass(cutoffFreq, dt)
        self.disturbance = np.zeros(numJoints)

    def reset(self):
        self.lowPass.reset()
        self.disturbance = np.zeros(self.numJoints)

    def update(self, jointPos, jointVel, appliedCmd):
        jointPos = np.asarray(jointPos, dtype=np.float64)
        jointVel = np.asarray(jointVel, dtype=np.float64)
        appliedCmd = np.asarray(appliedCmd, dtype=np.float64)
        nominalRate = (appliedCmd - jointPos) * self.servoGain
        distRate = np.clip(jointVel - nominalRate, -self.limit * self.servoGain, self.limit * self.servoGain)
        estimate = self.lowPass.update(distRate / self.servoGain)
        self.disturbance = np.clip(estimate, -self.limit, self.limit)
        return self.disturbance.copy()


class L1Adaptive:
    def __init__(self, mass, inertia, dt, numJoints=4, cfg=None):
        cfg = cfg if cfg is not None else L1Config()
        self.cfg = cfg
        self.mass = float(mass)
        self.gravity = np.asarray(cfg.gravity, dtype=np.float64)
        self.droneObserver = DroneDisturbanceObserver(
            mass, inertia, dt, cfg.droneCutoffFreq, cfg.accelLimit, cfg.torqueLimit, cfg.angAccelLimit
        )
        self.armObserver = ArmDisturbanceObserver(numJoints, cfg.servoGain, dt, cfg.armCutoffFreq, cfg.armLimit)
        self.appliedForceWorld = self.hoverForce()
        self.appliedTorqueBody = np.zeros(3)
        self.appliedArmCmd = None

    def hoverForce(self):
        return -self.mass * self.gravity

    def reset(self):
        self.droneObserver.reset()
        self.armObserver.reset()
        self.appliedForceWorld = self.hoverForce()
        self.appliedTorqueBody = np.zeros(3)
        self.appliedArmCmd = None

    def compensateDrone(self, forceMpcWorld, torqueMpcBody, linVelWorld, angVelBody):
        if not self.cfg.enableDrone:
            return np.asarray(forceMpcWorld, dtype=np.float64), np.asarray(torqueMpcBody, dtype=np.float64)
        forceDist, torqueDist = self.droneObserver.update(
            linVelWorld, angVelBody, self.appliedForceWorld, self.appliedTorqueBody, self.gravity
        )
        if not self.cfg.enableDroneForce:
            forceDist = np.zeros(3)
        if not self.cfg.enableDroneTorque:
            torqueDist = np.zeros(3)
        force = np.asarray(forceMpcWorld, dtype=np.float64) + forceDist
        torque = np.asarray(torqueMpcBody, dtype=np.float64) + torqueDist
        self.appliedForceWorld = force.copy()
        self.appliedTorqueBody = torque.copy()
        return force, torque

    def compensateArm(self, armCmdMpc, jointPos, jointVel):
        if not self.cfg.enableArm:
            self.appliedArmCmd = np.asarray(armCmdMpc, dtype=np.float64).copy()
            return np.asarray(armCmdMpc, dtype=np.float64)
        if self.appliedArmCmd is None:
            self.appliedArmCmd = np.asarray(armCmdMpc, dtype=np.float64).copy()
        disturbance = self.armObserver.update(jointPos, jointVel, self.appliedArmCmd)
        armCmd = np.asarray(armCmdMpc, dtype=np.float64) - disturbance
        self.appliedArmCmd = armCmd.copy()
        return armCmd


class L1Config:
    def __init__(self, **overrides):
        for key, value in overrides.items():
            setattr(self, key, value)

    enableDrone = True
    enableDroneForce = True
    enableDroneTorque = False
    enableArm = True
    gravity = [0.0, 0.0, -9.81]
    droneCutoffFreq = 0.5
    armCutoffFreq = 1.0
    accelLimit = 3.0
    torqueLimit = 8.0
    angAccelLimit = 200.0
    armLimit = 0.3
    servoGain = 12.0